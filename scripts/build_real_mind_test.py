"""
Builds a genuine data/processed/mind/test_interactions.parquet from the real,
official MINDlarge_test.zip - the actual blind Codabench test set (2,370,727
impressions, confirmed by row count against A2.pdf's stated 2.37M).

Why this exists: A1's build_pipeline.py never reads MINDlarge_test/behaviors.tsv
at all - it does an 80/10/10 temporal split of MINDlarge_train alone and calls
the last 10% "test". That's labelled held-out data, not the blind competition
test set, and won't validate on Codabench. This script fixes that by ingesting
the real raw file directly.

The real file's "impressions" field has no -0/-1 label suffix (it's genuinely
blind - MIND only hides the true click labels, not the candidate lists or user
history). build_mind_candidate_table() in behavioural.py expects every
candidate token to have a "-label" suffix (aid, label = tok.rsplit("-", 1)) -
that's fine for train/val where labels are real, but would crash on genuine
blind data. Rather than touch that tested, stable Q1 code, this script appends
a placeholder "-0" to every candidate here. The label is never read for
submission scoring (generate_submission.py only uses feature columns), so the
placeholder value is inert - it exists purely to satisfy the existing parser's
format expectation.

Usage (run from repo root, needs the raw MINDlarge_test dir unzipped):
    python scripts/build_real_mind_test.py \
        --raw-dir /path/to/unzipped/MINDlarge_test \
        --out data/processed/mind/test_interactions.parquet
"""
import argparse
from pathlib import Path

import polars as pl


def build(raw_dir: Path, out_path: Path):
    behaviors_path = raw_dir / "behaviors.tsv"
    if not behaviors_path.exists():
        raise FileNotFoundError(f"{behaviors_path} not found - unzip MINDlarge_test.zip first")

    beh_cols = ["impression_id", "user_id", "time", "history", "impressions"]
    df = pl.read_csv(
        behaviors_path,
        separator="\t",
        has_header=False,
        new_columns=beh_cols,
        quote_char=None,
    )
    df = df.with_columns(
        pl.col("time").str.strptime(pl.Datetime, "%m/%d/%Y %I:%M:%S %p")
    )

    print(f"raw MINDlarge_test rows: {df.height}", flush=True)

    # append a placeholder "-0" to every candidate so it matches the
    # aid-label token format build_mind_candidate_table expects. the label
    # value is never used for submission scoring.
    def add_placeholder_labels(impressions: str) -> str:
        if not impressions:
            return impressions
        return " ".join(f"{tok}-0" for tok in impressions.split())

    df = df.with_columns(
        pl.col("impressions").map_elements(add_placeholder_labels, return_dtype=pl.String)
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out_path)
    print(f"wrote {df.height} rows to {out_path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", required=True, help="path to unzipped MINDlarge_test/ dir")
    parser.add_argument("--out", default="data/processed/mind/test_interactions.parquet")
    args = parser.parse_args()
    build(Path(args.raw_dir), Path(args.out))
