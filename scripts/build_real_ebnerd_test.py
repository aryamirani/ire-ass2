"""
Builds a genuine data/processed/ebnerd/test_interactions.parquet from the real,
official ebnerd_testset.zip - the actual blind RecSys 2024 Codabench test set
(13,536,710 impressions, matching A2.pdf's stated ~13.5M).

Why this exists: A1's build_pipeline.py never reads the real ebnerd_testset at
all - it uses ebnerd_large's own labelled validation split as "test". That's
labelled held-out data, not the blind competition test set, and won't validate
on Codabench. This script ingests the real raw file directly.

The real behaviors.parquet has no article_ids_clicked column at all (it's
genuinely blind - EB-NeRD hides the column entirely, unlike MIND which hides
just the label suffix). build_ebnerd_candidate_table() already handles this
gracefully (`set(clicked or [])` - an empty/missing clicked list just makes
every candidate label=0, which is fine since generate_submission.py never
reads the label column for scoring). So we just need to add a placeholder
empty-list column and select the columns our pipeline expects.

IMPORTANT - user history: this script also copies the real test's own
history.parquet over data/processed/ebnerd/user_history.parquet (backing up
the original first). The blind test's own users are a different population
from ebnerd_large's train/val users, so scoring them against train's history
table would silently return empty history for most of them. The real test's
own history.parquet is what actually covers these users. Restore the backup
after the test-only feature rebuild if you need to rebuild train/val again.

Usage (run from repo root, needs the raw ebnerd_testset dir unzipped):
    python scripts/build_real_ebnerd_test.py \
        --raw-dir /path/to/unzipped/ebnerd_testset \
        --out data/processed/ebnerd/test_interactions.parquet \
        --history-out data/processed/ebnerd/user_history.parquet \
        --history-backup data/processed/ebnerd/user_history.parquet.train_backup
"""
import argparse
import shutil
from pathlib import Path

import polars as pl


def build(raw_dir: Path, out_path: Path, history_out: Path, history_backup: Path):
    behaviors_path = raw_dir / "test" / "behaviors.parquet"
    history_path = raw_dir / "test" / "history.parquet"
    if not behaviors_path.exists():
        raise FileNotFoundError(f"{behaviors_path} not found - unzip ebnerd_testset.zip first")
    if not history_path.exists():
        raise FileNotFoundError(f"{history_path} not found - unzip ebnerd_testset.zip first")

    df = pl.read_parquet(behaviors_path)
    print(f"raw ebnerd_testset behaviors rows: {df.height}", flush=True)

    df = df.with_columns(pl.lit([], dtype=pl.List(pl.Int32)).alias("article_ids_clicked"))
    df = df.select(["impression_id", "user_id", "impression_time", "article_ids_inview", "article_ids_clicked", "session_id"])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out_path)
    print(f"wrote {df.height} rows to {out_path}", flush=True)

    if history_out.exists() and not history_backup.exists():
        shutil.copy2(history_out, history_backup)
        print(f"backed up existing {history_out} -> {history_backup}", flush=True)

    shutil.copy2(history_path, history_out)
    test_hist = pl.read_parquet(history_path)
    print(f"replaced {history_out} with the real test's own history ({test_hist.height} users)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", required=True, help="path to unzipped ebnerd_testset/ dir")
    parser.add_argument("--out", default="data/processed/ebnerd/test_interactions.parquet")
    parser.add_argument("--history-out", default="data/processed/ebnerd/user_history.parquet")
    parser.add_argument("--history-backup", default="data/processed/ebnerd/user_history.parquet.train_backup")
    args = parser.parse_args()
    build(Path(args.raw_dir), Path(args.out), Path(args.history_out), Path(args.history_backup))
