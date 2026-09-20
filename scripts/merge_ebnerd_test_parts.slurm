#!/bin/bash
#SBATCH --job-name=ire_a2_ebnerd_merge
#SBATCH --output=logs/ebnerd_merge_%j.out
#SBATCH --error=logs/ebnerd_merge_%j.err
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16000M
#SBATCH --partition=u22
# RECOVERY SCRIPT: retries only the final merge step (part-*.parquet ->
# test_candidates.parquet) against an already-complete data/features_large/
# ebnerd/test_parts/ directory, WITHOUT rebuilding any chunks from scratch.
# chunks are written as deterministic part-NNNNN.parquet files and are only
# deleted by _merge_parts() AFTER a successful sink_parquet+row-count check -
# both prior OOM failures (2701292, 2705069's predecessors) died at/after that
# point, meaning the chunks almost certainly survived on disk. use this
# instead of re-running run_large_ebnerd_test_only.slurm (which takes ~3.5-4h
# to rebuild all 629 chunks from scratch) if the merge itself fails again -
# this needs far less memory since it's not carrying history_df/bm25/etc.
#
# only run this if data/features_large/ebnerd/test_parts/ actually exists and
# has ~629 part files - check first with:
#   ls data/features_large/ebnerd/test_parts/ | wc -l

echo "running on node: $HOSTNAME, cpus: $SLURM_CPUS_PER_TASK"
date

mkdir -p logs
source venv/bin/activate
export PYTHONUNBUFFERED=1

echo "=== part files present ==="
ls data/features_large/ebnerd/test_parts/ | wc -l

echo "=== merging part files into test_candidates.parquet ==="
python -c "
import polars as pl
from pathlib import Path
parts_dir = Path('data/features_large/ebnerd/test_parts')
final_path = Path('data/features_large/ebnerd/test_candidates.parquet')
pl.scan_parquet(parts_dir / '*.parquet').sink_parquet(final_path)
row_count = pl.scan_parquet(final_path).select(pl.len()).collect().item()
print('merged row count:', row_count)
import shutil
shutil.rmtree(parts_dir)
print('cleaned up parts_dir')
"
date

echo "=== sanity check ==="
python -c "
import polars as pl
df = pl.scan_parquet('data/features_large/ebnerd/test_candidates.parquet')
print('rows:', df.select(pl.len()).collect().item())
print('columns:', df.collect_schema().names())
"

echo "pipeline finished"
date
