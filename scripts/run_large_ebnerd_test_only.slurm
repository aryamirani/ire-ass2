#!/bin/bash
#SBATCH --job-name=ire_a2_ebnerd_test
#SBATCH --output=logs/ebnerd_test_only_%j.out
#SBATCH --error=logs/ebnerd_test_only_%j.err
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=32000M
#SBATCH --partition=u22
# rebuilds ONLY ebnerd_large's test split (test_candidates.parquet), which got
# OOM-killed mid-write on a previous attempt and was deleted rather than left
# corrupted (see HANDOFF.md's "OOM saga"). train/val already exist and are good
# (data/features_large/ebnerd/{train,val}_candidates.parquet) - do not touch them.
#
# uses the --splits flag (added after the OOM saga, see build_features.py) to
# process test in isolation instead of via a full --datasets ebnerd rebuild,
# which would redo train+val too and, more importantly, would accumulate memory
# across all 3 splits in one process the way earlier attempts did.
#
# mem=31000M (not --cpus-per-task/--mem-per-cpu) deliberately matches
# run_large_ebnerd_retry.slurm / run_large_ebnerd_eval_only.slurm, not the
# generic run_large_pipeline.slurm - ebnerd alone needs to push close to the
# 32GB 'low' qos ceiling (train+val already peaked ~26.5GB during build and
# ~30.25GB during training per HANDOFF); a first attempt at this script used
# the generic pipeline's --cpus-per-task=4 --mem-per-cpu=6000 (only 24GB) and
# was already at 20.6GB RSS within 2 minutes, well before the heaviest part of
# the build - cancelled before it OOM'd again for the same reason as before.

echo "running on node: $HOSTNAME, cpus: $SLURM_CPUS_PER_TASK"
date

mkdir -p logs
source venv/bin/activate
export PYTHONUNBUFFERED=1

echo "=== q1: rebuilding ONLY ebnerd_large test_candidates.parquet ==="
date
python -m src.features.build_features --processed data/processed --out data/features_large --datasets ebnerd --splits test
date

echo "=== sanity check: row count + schema ==="
python -c "
import polars as pl
df = pl.scan_parquet('data/features_large/ebnerd/test_candidates.parquet')
print('rows:', df.select(pl.len()).collect().item())
print('columns:', df.collect_schema().names())
"

echo "pipeline finished"
date
