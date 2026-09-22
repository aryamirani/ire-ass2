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

    print(f"Scanning {dataset} test candidates for impression id batches...", flush=True)
    # bounded-memory batching: score/rank/write one batch of impressions at a
    # time instead of materializing the whole test table (plus several
    # full-size sort/rank/group_by copies of it) simultaneously. needed once
    # the real ebnerd_testset (206M candidate rows) OOM'd the previous
    # eager, single-shot version at the account's 32GB ceiling - the old
    # (mislabelled) ~150M-row test table was small enough to get away with
    # loading it all at once, this one isn't.
    needed_cols = list(dict.fromkeys(full_features + ["impression_id", "position_in_impression"]))
    all_impression_ids = (
        pl.scan_parquet(test_path).select("impression_id").unique().collect().get_column("impression_id").to_list()
    )
    all_impression_ids.sort()
    print(f"{len(all_impression_ids)} test impressions total", flush=True)

    BATCH_IMPRESSIONS = 500_000
    out_dir.mkdir(parents=True, exist_ok=True)
    txt_path = out_dir / "prediction.txt"
    zip_path = out_dir / f"{dataset}_submission.zip"

    print(f"Scoring and writing to {txt_path} in batches of {BATCH_IMPRESSIONS} impressions...", flush=True)
    with open(txt_path, "w") as f:
        for start in range(0, len(all_impression_ids), BATCH_IMPRESSIONS):
            batch_ids = all_impression_ids[start:start + BATCH_IMPRESSIONS]
            batch_df = (
                pl.scan_parquet(test_path)
                .filter(pl.col("impression_id").is_in(batch_ids))
                .select(needed_cols)
                .collect()
            )

            scores = score_candidates(model_full, batch_df, full_features)
            batch_df = batch_df.with_columns(pl.Series("score_full", scores))

            ranked = batch_df.select(["impression_id", "position_in_impression", "score_full"]).sort(
                ["impression_id", "score_full"], descending=[False, True]
            )
            ranked = ranked.with_columns(
                pl.col("score_full").rank("ordinal", descending=True).over("impression_id").alias("rank")
            )
            ranked = ranked.sort(["impression_id", "position_in_impression"])
            final = ranked.group_by("impression_id", maintain_order=True).agg(pl.col("rank"))

            for imp_id, ranks in final.iter_rows():
                ranks_str = "[" + ",".join(map(str, ranks)) + "]"
                f.write(f"{imp_id} {ranks_str}\n")

            del batch_df, ranked, final
            gc.collect()
            print(f"  scored {min(start + BATCH_IMPRESSIONS, len(all_impression_ids))}/{len(all_impression_ids)} impressions", flush=True)

    print(f"Zipping to {zip_path}...", flush=True)
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
        zipf.write(txt_path, arcname="prediction.txt")
        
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
