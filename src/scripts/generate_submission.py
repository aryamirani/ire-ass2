import argparse
import gc
import zipfile
from pathlib import Path

import polars as pl

from src.models.reranker import (
    ARTICLE_FEATURES,
    BEHAVIOURAL_FEATURES_EBNERD,
    BEHAVIOURAL_FEATURES_MIND,
    RETRIEVAL_FEATURES,
    prepare_training_data,
    score_candidates,
    train_reranker,
)


def run(dataset: str, features_dir: Path, out_dir: Path):
    ds_dir = features_dir / dataset
    train_path = ds_dir / "train_candidates.parquet"
    test_path = ds_dir / "test_candidates.parquet"

    if not train_path.exists() or not test_path.exists():
        print(f"Features not found for {dataset} in {ds_dir}. Ensure both train and test splits are built.")
        return

    print(f"Loading {dataset} train candidates...", flush=True)
    train_df = pl.read_parquet(train_path)

    behavioural_features = BEHAVIOURAL_FEATURES_MIND if dataset == "mind" else BEHAVIOURAL_FEATURES_EBNERD
    minimal_features = RETRIEVAL_FEATURES + ARTICLE_FEATURES
    full_features = minimal_features + behavioural_features

    print("Preparing training arrays...", flush=True)
    training_data = prepare_training_data(train_df, full_features)
    del train_df
    gc.collect()


if __name__ == '__main__':
    pass
