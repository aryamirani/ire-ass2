"""
one-command feature build: reads a1's processed feature store (symlinked into
data/processed/), engineers the Q1 behavioural features, and writes a
candidate-level table per split to data/features/<dataset>/<split>_candidates.parquet
"""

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

PROCESSED = Path("data/processed")
OUT = Path("data/features")


def build_mind():
    ds = PROCESSED / "mind"
    if not (ds / "train_interactions.parquet").exists():
        print("mind processed data not found, skipping")
        return

    print("loading mind splits...")
    train_df = pl.read_parquet(ds / "train_interactions.parquet")
    val_df = pl.read_parquet(ds / "val_interactions.parquet")
    test_df = pl.read_parquet(ds / "test_interactions.parquet")
    articles_df = pl.read_parquet(ds / "articles.parquet")

    print("computing train-only popularity + first-seen proxy...")
    popularity = compute_mind_popularity(train_df)
    first_seen = compute_mind_first_seen(train_df)

    out_dir = OUT / "mind"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        t0 = time.time()
        table = build_mind_candidate_table(split_df, articles_df, popularity, first_seen)
        table = add_mind_bm25_scores(table, split_df, articles_df)
        table.write_parquet(out_dir / f"{name}_candidates.parquet")
        print(f"mind {name}: {table.height} candidate rows in {time.time() - t0:.1f}s")


def build_ebnerd():
    ds = PROCESSED / "ebnerd"
    if not (ds / "train_interactions.parquet").exists():
        print("ebnerd processed data not found, skipping")
        return

    print("loading ebnerd splits...")
    train_df = pl.read_parquet(ds / "train_interactions.parquet")
    val_df = pl.read_parquet(ds / "val_interactions.parquet")
    test_df = pl.read_parquet(ds / "test_interactions.parquet")
    articles_df = pl.read_parquet(ds / "articles.parquet")
    history_df = pl.read_parquet(ds / "user_history.parquet")

    print("computing train-only popularity...")
    popularity = compute_ebnerd_popularity(train_df)

    out_dir = OUT / "ebnerd"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        t0 = time.time()
        table = build_ebnerd_candidate_table(split_df, history_df, articles_df, popularity)
        table = add_ebnerd_bm25_scores(table, history_df, articles_df)
        table.write_parquet(out_dir / f"{name}_candidates.parquet")
        print(f"ebnerd {name}: {table.height} candidate rows in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    build_mind()
    build_ebnerd()
