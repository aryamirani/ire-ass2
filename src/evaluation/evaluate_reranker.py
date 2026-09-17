"""
Q2, Q3, Q5 all live here: trains the reranker variants needed for the
ablation, scores the val split, and reports the full metric suite with
slicing and bootstrap CIs.

variants compared:
  - bm25         : stage-1 lexical score used directly as the ranking score (the "before")
  - minimal      : GBDT trained on retrieval + article features only (ablation control,
                   i.e. a reranker that does NOT see click-history/session features)
  - full         : GBDT trained on retrieval + article + behavioural features (the "after" /
                   our principled improvement - this is what Q3 claims a gain for)
  - with_position: full + position_in_impression, which is NOT available at serving time
                   before you've ranked the list. included only to demonstrate the Q9
                   requirement ("report metrics with and without features unavailable at
                   serving time") - never used for the real submission.

usage: python -m src.evaluation.evaluate_reranker mind
       python -m src.evaluation.evaluate_reranker ebnerd
       python -m src.evaluation.evaluate_reranker ebnerd --features-dir data/features_large --out-dir data/features_large
"""

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import polars as pl

from src.evaluation.metrics import (
    bootstrap_confidence_intervals,
    catalog_coverage,
    category_diversity,
    evaluate_ranking,
    novelty_score,
    paired_bootstrap_ci,
)
from src.models.reranker import (
    ARTICLE_FEATURES,
    BEHAVIOURAL_FEATURES_EBNERD,
    BEHAVIOURAL_FEATURES_MIND,
    RETRIEVAL_FEATURES,
    UNSAFE_FEATURES,
    prepare_training_data,
    score_candidates,
    train_reranker,
)



def _per_impression_metrics(df: pl.DataFrame, score_col: str):
    """returns dict of metric name -> list of per-impression values, plus per-impression
    cold/warm and head/tail slice tags so callers can slice without recomputing.

    called 4x per dataset (once per model variant) on the full val split, so at
    ebnerd_large's scale (1.2M val rows) this used to be the actual wall-clock
    bottleneck of the whole script - same group_by() frame-slicing issue as the
    bm25 join (see retrieval_score.py), fixed the same way: extract columns once,
    walk contiguous index runs in plain python. df must be sorted/contiguous by
    impression_id, which candidate tables always are by construction."""
    metrics = {"AUC": [], "MRR": [], "nDCG@5": [], "nDCG@10": []}
    is_cold = []
    is_head = []
    impression_ids_out = []

    # over half the catalog has zero train-set clicks, so a straight median is 0 and
    # ">= median" is trivially true for everyone. use the 80th percentile of the DISTINCT
    # article popularity distribution instead - standard long-tail head/tail split.
    unique_pop = df.select(["article_id", "candidate_popularity"]).unique().get_column("candidate_popularity")
    head_threshold = unique_pop.quantile(0.8)

    unique_users = df.select(["impression_id", "click_count_history"]).unique().get_column("click_count_history")
    cold_threshold = unique_users.quantile(0.2)

    impression_ids = df.get_column("impression_id").to_list()
    labels = df.get_column("label").to_numpy()
    scores = df.get_column(score_col).to_numpy()
    click_counts = df.get_column("click_count_history").to_list()
    pops = df.get_column("candidate_popularity").to_list()

    n = len(impression_ids)
    i = 0
    while i < n:
        j = i + 1
        while j < n and impression_ids[j] == impression_ids[i]:
            j += 1

        y_true = labels[i:j]
        if (j - i) < 2 or y_true.sum() == 0:
            i = j
            continue
        y_score = scores[i:j]

        m = evaluate_ranking(y_true.astype(np.int32), y_score.astype(np.float64))
        for k, v in m.items():
            metrics[k].append(v)

        is_cold.append(click_counts[i] <= cold_threshold)

        clicked_pop_val = 0
        for idx in range(i, j):
            if labels[idx] == 1:
                clicked_pop_val = pops[idx]
                break
        is_head.append(clicked_pop_val >= head_threshold)

        impression_ids_out.append(impression_ids[i])
        i = j

    return metrics, is_cold, is_head, impression_ids_out


def _report_metrics_with_ci(name: str, metrics: dict):
    print(f"\n--- {name} ---")
    out = {}
    for metric_name, values in metrics.items():
        if not values:
            continue
        mean, lo, hi = bootstrap_confidence_intervals(values, num_samples=500)
        print(f"{metric_name:10s}: {mean:.4f}  [95% CI {lo:.4f}, {hi:.4f}]  (n={len(values)})")
        out[metric_name] = {"mean": mean, "ci_lower": lo, "ci_upper": hi, "n": len(values)}
    return out


def _slice_report(label: str, metrics: dict, mask: list):
    sliced = {k: [v for v, m in zip(vals, mask) if m] for k, vals in metrics.items()}
    return _report_metrics_with_ci(label, sliced)


def run(dataset: str, features_dir: Path = Path("data/features"), out_dir: Path = Path("data/features")):
    ds_dir = features_dir / dataset
    train_path = ds_dir / "train_candidates.parquet"
    val_path = ds_dir / "val_candidates.parquet"
    if not train_path.exists() or not val_path.exists():
        print(f"features not found for {dataset} in {ds_dir}, run `python -m src.features.build_features` first")
        return

    print(f"loading {dataset} candidate tables...", flush=True)
    train_df = pl.read_parquet(train_path)
    val_df = pl.read_parquet(val_path)

    behavioural_features = BEHAVIOURAL_FEATURES_MIND if dataset == "mind" else BEHAVIOURAL_FEATURES_EBNERD
    minimal_features = RETRIEVAL_FEATURES + ARTICLE_FEATURES
    full_features = minimal_features + behavioural_features
    unsafe_features = full_features + UNSAFE_FEATURES

    # prepare once (select+cast+group-count over the union of every variant's columns),
    # not once per variant - at ebnerd_large's scale (120M rows, train_df alone ~15GB)
    # doing this 3x separately is what actually blew a 31GB ada job's memory budget on
    # the training step, not the feature build (which succeeded). see reranker.py's
    # prepare_training_data docstring.
    print("preparing training arrays (once, shared across all variants)...", flush=True)
    training_data = prepare_training_data(train_df, unsafe_features)

    # grab what Q5's beyond-accuracy section needs before dropping train_df - it's a tiny
    # per-article dict, nowhere near train_df's own footprint
    train_popularity = dict(zip(train_df.get_column("article_id").to_list(), train_df.get_column("candidate_popularity").to_list()))
    total_catalog = train_df.get_column("article_id").n_unique()

    del train_df
    gc.collect()

    print("training 'minimal' reranker (retrieval + article features only)...", flush=True)
    model_minimal = train_reranker(training_data, minimal_features)
    print("training 'full' reranker (+ behavioural/session features)...", flush=True)
    model_full = train_reranker(training_data, full_features)
    print("training 'with_position' reranker (+ serving-unavailable position feature, for q9)...", flush=True)
    model_unsafe = train_reranker(training_data, unsafe_features)
    del training_data
    gc.collect()

    val_df = val_df.with_columns([
        pl.Series("score_bm25", val_df.get_column("bm25_score").to_numpy()),
        pl.Series("score_minimal", score_candidates(model_minimal, val_df, minimal_features)),
        pl.Series("score_full", score_candidates(model_full, val_df, full_features)),
        pl.Series("score_with_position", score_candidates(model_unsafe, val_df, unsafe_features)),
    ])

    results = {"dataset": dataset, "variants": {}}

    variant_metrics = {}
    for variant, col in [
        ("bm25_baseline", "score_bm25"),
        ("reranker_minimal", "score_minimal"),
        ("reranker_full", "score_full"),
        ("reranker_with_position_UNSAFE", "score_with_position"),
    ]:
        metrics, is_cold, is_head, impression_ids = _per_impression_metrics(val_df, col)
        variant_metrics[variant] = (metrics, is_cold, is_head, impression_ids)
        results["variants"][variant] = _report_metrics_with_ci(variant, metrics)

    # Q3: statistical significance of the claimed gain (full reranker vs bm25 baseline)
    print("\n=== Q3: paired bootstrap CI, reranker_full vs bm25_baseline ===")
    bm25_metrics = variant_metrics["bm25_baseline"][0]
    full_metrics = variant_metrics["reranker_full"][0]
    ci_report = {}
    for metric_name in ["AUC", "MRR", "nDCG@5", "nDCG@10"]:
        diff, lo, hi = paired_bootstrap_ci(bm25_metrics[metric_name], full_metrics[metric_name], num_samples=1000)
        excludes_zero = lo > 0 or hi < 0
        print(f"{metric_name:10s} gain: {diff:+.4f}  [95% CI {lo:+.4f}, {hi:+.4f}]  excludes zero: {excludes_zero}")
        ci_report[metric_name] = {"gain": diff, "ci_lower": lo, "ci_upper": hi, "excludes_zero": excludes_zero}
    results["gain_full_vs_bm25"] = ci_report

    # Q3 ablation: how much of that gain is actually from the behavioural features specifically
    print("\n=== Q3 ablation: paired bootstrap CI, reranker_full vs reranker_minimal ===")
    minimal_metrics = variant_metrics["reranker_minimal"][0]
    ablation_report = {}
    for metric_name in ["AUC", "MRR", "nDCG@5", "nDCG@10"]:
        diff, lo, hi = paired_bootstrap_ci(minimal_metrics[metric_name], full_metrics[metric_name], num_samples=1000)
        excludes_zero = lo > 0 or hi < 0
        print(f"{metric_name:10s} gain: {diff:+.4f}  [95% CI {lo:+.4f}, {hi:+.4f}]  excludes zero: {excludes_zero}")
        ablation_report[metric_name] = {"gain": diff, "ci_lower": lo, "ci_upper": hi, "excludes_zero": excludes_zero}
    results["gain_full_vs_minimal_behavioural_ablation"] = ablation_report

    # Q9: what happens if we'd accidentally trained on the serving-unavailable position feature
    print("\n=== Q9: reranker_with_position_UNSAFE vs reranker_full (position feature leakage check) ===")
    unsafe_metrics = variant_metrics["reranker_with_position_UNSAFE"][0]
    leak_report = {}
    for metric_name in ["AUC", "MRR", "nDCG@5", "nDCG@10"]:
        diff, lo, hi = paired_bootstrap_ci(full_metrics[metric_name], unsafe_metrics[metric_name], num_samples=1000)
        print(f"{metric_name:10s} inflation from position feature: {diff:+.4f}  [95% CI {lo:+.4f}, {hi:+.4f}]")
        leak_report[metric_name] = {"inflation": diff, "ci_lower": lo, "ci_upper": hi}
    results["position_feature_inflation"] = leak_report

    # Q5: slices on the full reranker
    print("\n=== Q5: slicing (reranker_full) ===")
    metrics, is_cold, is_head, _ = variant_metrics["reranker_full"]
    results["slices"] = {
        "cold_start": _slice_report("cold-start (bottom 20% history)", metrics, is_cold),
        "warm": _slice_report("warm (>3 clicks)", metrics, [not c for c in is_cold]),
        "head_articles": _slice_report("head articles (top 20% popularity)", metrics, is_head),
        "tail_articles": _slice_report("tail articles (bottom 80% popularity)", metrics, [not h for h in is_head]),
    }

    # Q5: beyond-accuracy metrics on top-5 lists from the full reranker
    print("\n=== Q5: beyond-accuracy metrics (top-5, reranker_full) ===")
    total_interactions = sum(train_popularity.values()) or 1
    
    cat_col = "category_str" if dataset == "ebnerd" else "category"
    articles_df = pl.read_parquet(features_dir.parent / "processed" / dataset / "articles.parquet")
    article_categories = dict(zip(articles_df.get_column("article_id").to_list(), articles_df.get_column(cat_col).to_list()))

    novelty_vals = []
    diversity_vals = []
    all_top5_ids = []
    for impression_id, group in val_df.sort("score_full", descending=True).group_by("impression_id", maintain_order=True):
        top5 = group.sort("score_full", descending=True).head(5).get_column("article_id").to_list()
        novelty_vals.append(novelty_score(top5, train_popularity, total_interactions, total_catalog))
        
        top5_cats = [article_categories.get(aid) for aid in top5]
        diversity_vals.append(category_diversity(top5_cats))
        
        all_top5_ids.extend(top5)

    novelty_mean, novelty_lo, novelty_hi = bootstrap_confidence_intervals(novelty_vals, num_samples=500)
    diversity_mean, diversity_lo, diversity_hi = bootstrap_confidence_intervals(diversity_vals, num_samples=500)
    coverage = catalog_coverage(all_top5_ids, total_catalog)
    
    print(f"novelty   : {novelty_mean:.4f}  [95% CI {novelty_lo:.4f}, {novelty_hi:.4f}]")
    print(f"diversity : {diversity_mean:.4f}  [95% CI {diversity_lo:.4f}, {diversity_hi:.4f}]")
    print(f"coverage  : {coverage:.4f}  ({len(set(all_top5_ids))} / {total_catalog} articles ever shown in top-5)")
    results["beyond_accuracy"] = {
        "novelty": {"mean": novelty_mean, "ci_lower": novelty_lo, "ci_upper": novelty_hi},
        "diversity": {"mean": diversity_mean, "ci_lower": diversity_lo, "ci_upper": diversity_hi},
        "coverage": coverage,
    }

    out_path = out_dir / f"{dataset}_reranker_report.json"
    out_path.write_text(json.dumps(results, indent=2, default=float))
    print(f"\nfull report written to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", nargs="?", default="mind", choices=["mind", "ebnerd"])
    parser.add_argument("--features-dir", default="data/features")
    parser.add_argument("--out-dir", default=None, help="defaults to --features-dir")
    args = parser.parse_args()

    features_dir = Path(args.features_dir)
    out_dir = Path(args.out_dir) if args.out_dir else features_dir
    run(args.dataset, features_dir=features_dir, out_dir=out_dir)
