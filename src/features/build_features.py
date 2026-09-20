"""
one-command feature build: reads a processed feature store (data/processed/ by
default - either the small local one symlinked from a1, or the large one on
ada), engineers the Q1 behavioural features + Q2's bm25 stage-1 score, and
writes a candidate-level table per split to <out>/<dataset>/<split>_candidates.parquet

usage:
  python -m src.features.build_features                                  # small, local
  python -m src.features.build_features --processed data/processed --out data/features_large   # large run on ada
  python -m src.features.build_features --datasets ebnerd --out data/features_large             # retry just one dataset

each split streams to out/<dataset>/<split>_parts/part-*.parquet in chunks
(bounded memory regardless of dataset size - see behavioural.py's docstring for
why this replaced an in-memory chunks-list + final concat), then those parts
get merged into a single <split>_candidates.parquet via polars' lazy
scan+sink (also streaming, not a second in-memory concat), and the parts
directory is removed.
"""

import argparse
import gc
import shutil
import time
from pathlib import Path

import polars as pl

from src.features.behavioural import (
    build_ebnerd_candidate_table,
    build_mind_candidate_table,
    compute_ebnerd_popularity,
    compute_mind_first_seen,
    compute_mind_popularity,
)
from src.features.retrieval_score import fit_ebnerd_bm25, fit_mind_bm25


def _merge_parts(parts_dir: Path, final_path: Path) -> int:
    pl.scan_parquet(parts_dir / "*.parquet").sink_parquet(final_path)
    row_count = pl.scan_parquet(final_path).select(pl.len()).collect().item()
    shutil.rmtree(parts_dir)
    return row_count


def build_mind(processed: Path, out: Path, splits: list[str]):
    ds = processed / "mind"
    if not (ds / "train_interactions.parquet").exists():
        print("mind processed data not found, skipping", flush=True)
        return

    articles_df = pl.read_parquet(ds / "articles.parquet")
    print("fitting mind bm25 index...", flush=True)
    bm25, article_dict = fit_mind_bm25(articles_df)

    print("loading mind train + computing train-only popularity/first-seen...", flush=True)
    train_df = pl.read_parquet(ds / "train_interactions.parquet")
    print(f"mind train: {train_df.height} impressions, {articles_df.height} articles", flush=True)
    popularity = compute_mind_popularity(train_df)
    first_seen = compute_mind_first_seen(train_df)

    if "train" not in splits:
        # train_df is only needed for the "train" iteration below - if it's not
        # requested, free it now instead of holding it in memory for the whole
        # function. matters for ebnerd (see build_ebnerd) more than mind, but
        # keep both consistent.
        del train_df
        train_df = None
        gc.collect()

    out_dir = out / "mind"
    out_dir.mkdir(parents=True, exist_ok=True)

    for name in splits:
        split_df = train_df if name == "train" else pl.read_parquet(ds / f"{name}_interactions.parquet")
        if name != "train":
            print(f"mind {name}: {split_df.height} impressions", flush=True)

        t0 = time.time()
        parts_dir = out_dir / f"{name}_parts"
        build_mind_candidate_table(split_df, articles_df, popularity, first_seen, bm25, article_dict, parts_dir)
        row_count = _merge_parts(parts_dir, out_dir / f"{name}_candidates.parquet")
        print(f"mind {name}: {row_count} candidate rows in {time.time() - t0:.1f}s", flush=True)

        del split_df
        gc.collect()


def build_ebnerd(processed: Path, out: Path, splits: list[str]):
    ds = processed / "ebnerd"
    if not (ds / "train_interactions.parquet").exists():
        print("ebnerd processed data not found, skipping", flush=True)
        return

    articles_df = pl.read_parquet(ds / "articles.parquet")
    history_df = pl.read_parquet(ds / "user_history.parquet")
    print("fitting ebnerd bm25 index...", flush=True)
    bm25, article_dict = fit_ebnerd_bm25(articles_df)

    print("loading ebnerd train + computing train-only popularity...", flush=True)
    train_df = pl.read_parquet(ds / "train_interactions.parquet")
    print(f"ebnerd train: {train_df.height} impressions, {articles_df.height} articles", flush=True)
    popularity = compute_ebnerd_popularity(train_df)

    if "train" not in splits:
        # train_df (10.86M rows, list-type columns) is only needed for the
        # "train" iteration below. a test-only rebuild (--splits test) was
        # keeping it alive the whole time on top of history_df/hist_map, which
        # is what pushed a run to 31.67GB against a 31GB cap and OOM-killed
        # mid-write, corrupting test_candidates.parquet (job 2701292).
        del train_df
        train_df = None
        gc.collect()

    out_dir = out / "ebnerd"
    out_dir.mkdir(parents=True, exist_ok=True)

    for i, name in enumerate(splits):
        split_df = train_df if name == "train" else pl.read_parquet(ds / f"{name}_interactions.parquet")
        if name != "train":
            print(f"ebnerd {name}: {split_df.height} impressions", flush=True)

        t0 = time.time()
        parts_dir = out_dir / f"{name}_parts"
        build_ebnerd_candidate_table(split_df, history_df, articles_df, popularity, bm25, article_dict, parts_dir)

        if i == len(splits) - 1:
            # nothing after the last split's chunk-building needs history_df/
            # hist_map/bm25/article_dict/articles_df - _merge_parts only reads
            # the already-written part files. freeing train_df alone (previous
            # fix) didn't move the peak RSS at all on a retry (still hit
            # ~31.5-31.7GB against the 31GB cap, job 2703015) - these are the
            # objects actually held throughout the merge step, on top of
            # whatever merging 629 part files itself needs.
            del history_df, articles_df, bm25, article_dict
            history_df = articles_df = bm25 = article_dict = None
            gc.collect()

        row_count = _merge_parts(parts_dir, out_dir / f"{name}_candidates.parquet")
        print(f"ebnerd {name}: {row_count} candidate rows in {time.time() - t0:.1f}s", flush=True)

        del split_df
        gc.collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed", default="data/processed", help="dir with mind/ and ebnerd/ processed parquets")
    parser.add_argument("--out", default="data/features", help="where to write the candidate tables")
    parser.add_argument("--datasets", default="mind,ebnerd", help="comma-separated subset to build, e.g. 'ebnerd' to retry just one")
    parser.add_argument("--splits", default="train,val,test", help="comma-separated splits to build")
    args = parser.parse_args()

    processed = Path(args.processed)
    out = Path(args.out)
    datasets = set(args.datasets.split(","))
    splits = args.splits.split(",")

    if "mind" in datasets:
        build_mind(processed, out, splits)
    if "ebnerd" in datasets:
        build_ebnerd(processed, out, splits)
