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

    print("Training 'full' reranker...", flush=True)
    model_full = train_reranker(training_data, full_features)
    del training_data
    gc.collect()

    print(f"Loading {dataset} test candidates...", flush=True)
    test_df = pl.read_parquet(test_path)
    
    print("Scoring test candidates...", flush=True)
    scores = score_candidates(model_full, test_df, full_features)
    test_df = test_df.with_columns(pl.Series("score_full", scores))

    print("Formatting predictions...", flush=True)
    
    out_dir.mkdir(parents=True, exist_ok=True)
    txt_path = out_dir / "predictions.txt"
    zip_path = out_dir / f"{dataset}_submission.zip"

    # Sort by impression_id and score_full descending to compute rank
    ranked = test_df.select(["impression_id", "position_in_impression", "score_full"]).sort(
        ["impression_id", "score_full"], descending=[False, True]
    )
    
    # Assign ordinal rank per impression_id
    ranked = ranked.with_columns(
        pl.col("score_full").rank("ordinal", descending=True).over("impression_id").alias("rank")
    )
    
    # Order back by original position_in_impression
    ranked = ranked.sort(["impression_id", "position_in_impression"])
    
    # Group by impression_id and collect the ordered ranks
    final = ranked.group_by("impression_id", maintain_order=True).agg(
        pl.col("rank")
    )
    
    print(f"Writing to {txt_path}...", flush=True)
    with open(txt_path, "w") as f:
        for imp_id, ranks in final.iter_rows():
            ranks_str = "[" + ",".join(map(str, ranks)) + "]"
            f.write(f"{imp_id} {ranks_str}\n")
            
    print(f"Zipping to {zip_path}...", flush=True)
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
        zipf.write(txt_path, arcname="predictions.txt")
        
    txt_path.unlink()
    
    print(f"Done! Submission saved at {zip_path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["mind", "ebnerd"])
    parser.add_argument("--features-dir", default="data/features")
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else Path(args.features_dir)
    run(args.dataset, Path(args.features_dir), out_dir)
