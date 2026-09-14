"""
one-command feature build: reads a processed feature store (data/processed/ by
default - either the small local one symlinked from a1, or the large one on
ada), engineers the Q1 behavioural features, and writes a candidate-level
table per split to <out>/<dataset>/<split>_candidates.parquet

usage:
  python -m src.features.build_features                                  # small, local
  python -m src.features.build_features --processed data/processed --out data/features_large   # large run on ada
  python -m src.features.build_features --datasets ebnerd --out data/features_large             # retry just one dataset
"""

import argparse
import gc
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
from src.features.retrieval_score import add_ebnerd_bm25_scores, add_mind_bm25_scores


def build_mind(processed: Path, out: Path):
    ds = processed / "mind"
    if not (ds / "train_interactions.parquet").exists():
        print("mind processed data not found, skipping", flush=True)
        return

    articles_df = pl.read_parquet(ds / "articles.parquet")

    print("loading mind train + computing train-only popularity/first-seen...", flush=True)
    train_df = pl.read_parquet(ds / "train_interactions.parquet")
    print(f"mind train: {train_df.height} impressions, {articles_df.height} articles", flush=True)
    popularity = compute_mind_popularity(train_df)
    first_seen = compute_mind_first_seen(train_df)

    out_dir = out / "mind"
    out_dir.mkdir(parents=True, exist_ok=True)

    # one split loaded at a time - only ever holding the split we're actively building,
    # not all three interaction tables simultaneously (see build_ebnerd's docstring note
    # for why this mattered in practice, not just in theory)
    for name in ["train", "val", "test"]:
        split_df = train_df if name == "train" else pl.read_parquet(ds / f"{name}_interactions.parquet")
        if name != "train":
            print(f"mind {name}: {split_df.height} impressions", flush=True)

        t0 = time.time()
        table = build_mind_candidate_table(split_df, articles_df, popularity, first_seen)
        table = add_mind_bm25_scores(table, split_df, articles_df)
        table.write_parquet(out_dir / f"{name}_candidates.parquet")
        print(f"mind {name}: {table.height} candidate rows in {time.time() - t0:.1f}s", flush=True)

        del split_df, table
        gc.collect()


def build_ebnerd(processed: Path, out: Path):
    ds = processed / "ebnerd"
    if not (ds / "train_interactions.parquet").exists():
        print("ebnerd processed data not found, skipping", flush=True)
        return

    articles_df = pl.read_parquet(ds / "articles.parquet")
    history_df = pl.read_parquet(ds / "user_history.parquet")

    # NOTE: this used to load train/val/test interactions all upfront before processing any
    # of them. ebnerd_large's test split alone is 12.57M impressions with list-type columns
    # (article_ids_inview/clicked) - holding all three simultaneously (~24.6M rows total) is
    # what actually OOM-killed the first large-scale attempt on ada, not the candidate-table
    # chunking (which was already fixed and working fine). now loads one split at a time.
    print("loading ebnerd train + computing train-only popularity...", flush=True)
    train_df = pl.read_parquet(ds / "train_interactions.parquet")
    print(f"ebnerd train: {train_df.height} impressions, {articles_df.height} articles", flush=True)
    popularity = compute_ebnerd_popularity(train_df)

    out_dir = out / "ebnerd"
    out_dir.mkdir(parents=True, exist_ok=True)

    for name in ["train", "val", "test"]:
        split_df = train_df if name == "train" else pl.read_parquet(ds / f"{name}_interactions.parquet")
        if name != "train":
            print(f"ebnerd {name}: {split_df.height} impressions", flush=True)

        t0 = time.time()
        table = build_ebnerd_candidate_table(split_df, history_df, articles_df, popularity)
        table = add_ebnerd_bm25_scores(table, history_df, articles_df)
        table.write_parquet(out_dir / f"{name}_candidates.parquet")
        print(f"ebnerd {name}: {table.height} candidate rows in {time.time() - t0:.1f}s", flush=True)

        del split_df, table
        gc.collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed", default="data/processed", help="dir with mind/ and ebnerd/ processed parquets")
    parser.add_argument("--out", default="data/features", help="where to write the candidate tables")
    parser.add_argument("--datasets", default="mind,ebnerd", help="comma-separated subset to build, e.g. 'ebnerd' to retry just one")
    args = parser.parse_args()

    processed = Path(args.processed)
    out = Path(args.out)
    datasets = set(args.datasets.split(","))

    if "mind" in datasets:
        build_mind(processed, out)
    if "ebnerd" in datasets:
        build_ebnerd(processed, out)
