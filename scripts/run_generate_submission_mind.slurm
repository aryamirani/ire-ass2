#!/bin/bash
#SBATCH --job-name=ire_a2_mind_submit
#SBATCH --output=logs/mind_submit_%j.out
#SBATCH --error=logs/mind_submit_%j.err
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=6000
#SBATCH --partition=u22
# generates the actual MIND Codabench submission zip. mind's train/val/test
# candidates were all already built successfully (job 2696440) - this has just
# never been run before. mind is far smaller than ebnerd (926MB train candidates
# vs 2GB+) so the generic 24GB allocation is plenty - no OOM history for mind
# anywhere in this project.

echo "running on node: $HOSTNAME, cpus: $SLURM_CPUS_PER_TASK"
date

mkdir -p logs
source venv/bin/activate
export PYTHONUNBUFFERED=1

echo "=== generating mind codabench submission ==="
python -m src.scripts.generate_submission mind --features-dir data/features_large --out-dir data/features_large
date

echo "=== resulting files ==="
ls -la data/features_large/mind_submission.zip
unzip -l data/features_large/mind_submission.zip

echo "pipeline finished"
date
