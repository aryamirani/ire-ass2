#!/bin/bash
#SBATCH --job-name=ire_a2_ebnerd_submit
#SBATCH --output=logs/ebnerd_submit_%j.out
#SBATCH --error=logs/ebnerd_submit_%j.err
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=32000M
#SBATCH --partition=u22
# generates the actual ebnerd Codabench submission zip. submitted with
# --dependency=afterok:<test-rebuild-job-id> so it only starts once
# test_candidates.parquet has been successfully rebuilt (see
# run_large_ebnerd_test_only.slurm) - do not run this standalone until that
# file exists.
#
# mem=31000M matches the ebnerd-specific allocation (not the generic
# pipeline's 24GB) - generate_submission.py calls the same
# prepare_training_data()/train_reranker() path that peaked at 30.25GB/31GB
# during evaluate_reranker's ebnerd training, so this needs the same headroom.

echo "running on node: $HOSTNAME, cpus: $SLURM_CPUS_PER_TASK"
date

mkdir -p logs
source venv/bin/activate
export PYTHONUNBUFFERED=1

echo "=== generating ebnerd codabench submission ==="
python -m src.scripts.generate_submission ebnerd --features-dir data/features_large --out-dir data/features_large
date

echo "=== resulting files ==="
ls -la data/features_large/ebnerd_submission.zip
unzip -l data/features_large/ebnerd_submission.zip

echo "pipeline finished"
date
