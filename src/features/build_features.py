"""
one-command feature build: reads a processed feature store (data/processed/ by
default - either the small local one symlinked from a1, or the large one on
ada), engineers the Q1 behavioural features, and writes a candidate-level
table per split to <out>/<dataset>/<split>_candidates.parquet

usage:
  python -m src.features.build_features                                  # small, local
  python -m src.features.build_features --processed data/processed --out data/features_large   # large run on ada
"""

import argparse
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
        print("mind processed data not found, skipping")
        return

    print("loading mind splits...")
    train_df = pl.read_parquet(ds / "train_interactions.parquet")
    val_df = pl.read_parquet(ds / "val_interactions.parquet")
    test_df = pl.read_parquet(ds / "test_interactions.parquet")
    articles_df = pl.read_parquet(ds / "articles.parquet")
    print(f"mind scale: {train_df.height} train / {val_df.height} val / {test_df.height} test impressions, {articles_df.height} articles")

    print("computing train-only popularity + first-seen proxy...")
    popularity = compute_mind_popularity(train_df)
    first_seen = compute_mind_first_seen(train_df)

    out_dir = out / "mind"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        t0 = time.time()
        table = build_mind_candidate_table(split_df, articles_df, popularity, first_seen)
        table = add_mind_bm25_scores(table, split_df, articles_df)
        table.write_parquet(out_dir / f"{name}_candidates.parquet")
        print(f"mind {name}: {table.height} candidate rows in {time.time() - t0:.1f}s")


def build_ebnerd(processed: Path, out: Path):
    ds = processed / "ebnerd"
    if not (ds / "train_interactions.parquet").exists():
        print("ebnerd processed data not found, skipping")
        return

    print("loading ebnerd splits...")
    train_df = pl.read_parquet(ds / "train_interactions.parquet")
    val_df = pl.read_parquet(ds / "val_interactions.parquet")
    test_df = pl.read_parquet(ds / "test_interactions.parquet")
    articles_df = pl.read_parquet(ds / "articles.parquet")
    history_df = pl.read_parquet(ds / "user_history.parquet")
    print(f"ebnerd scale: {train_df.height} train / {val_df.height} val / {test_df.height} test impressions, {articles_df.height} articles")

    print("computing train-only popularity...")
    popularity = compute_ebnerd_popularity(train_df)

    out_dir = out / "ebnerd"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        t0 = time.time()
        table = build_ebnerd_candidate_table(split_df, history_df, articles_df, popularity)
        table = add_ebnerd_bm25_scores(table, history_df, articles_df)
        table.write_parquet(out_dir / f"{name}_candidates.parquet")
        print(f"ebnerd {name}: {table.height} candidate rows in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed", default="data/processed", help="dir with mind/ and ebnerd/ processed parquets")
    parser.add_argument("--out", default="data/features", help="where to write the candidate tables")
    args = parser.parse_args()

    processed = Path(args.processed)
    out = Path(args.out)
    build_mind(processed, out)
    build_ebnerd(processed, out)
