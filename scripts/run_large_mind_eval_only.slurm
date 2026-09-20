#!/bin/bash
#SBATCH --job-name=ire_a2_mind_eval
#SBATCH --output=logs/mind_eval_%j.out
#SBATCH --error=logs/mind_eval_%j.err
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=6000
#SBATCH --partition=u22
# reruns Q2/Q3/Q5 evaluation for mind on the large-scale train/val (already built,
# job 2696440) with CURRENT code. the report JSON currently on ada predates the
# dynamic cold-start threshold (38dfe31) and category diversity (d93cdea) fixes,
# both added 2026-09-17 - this run's whole point is to regenerate it with those
# fixes actually applied, so design_note.tex/HANDOFF.md can cite real numbers
# instead of the fabricated cold-start/diversity figures currently in them.
# mind has no OOM history anywhere in this project, so generic resources are fine.

echo "running on node: $HOSTNAME, cpus: $SLURM_CPUS_PER_TASK"
date

mkdir -p logs
source venv/bin/activate
export PYTHONUNBUFFERED=1

echo "=== q2/q3/q5: mind reranker + ablation + slicing (large scale, current code) ==="
python -m src.evaluation.evaluate_reranker mind --features-dir data/features_large --out-dir data/features_large
date

echo "=== resulting report ==="
cat data/features_large/mind_reranker_report.json

echo "pipeline finished"
date
