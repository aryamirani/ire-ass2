#!/bin/bash
#SBATCH --job-name=ire_a2_ebnerd_eval
#SBATCH --output=logs/ebnerd_eval_%j.out
#SBATCH --error=logs/ebnerd_eval_%j.err
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=31000M
#SBATCH --partition=u22
# skips the feature build entirely - ebnerd_large's train (120.4M rows) and val
# (13.4M rows) candidate tables already built successfully and were verified intact
# on ada (see git log around commit 44f7b7d / f926b17). only the q2/q3 reranker
# training step needs retrying, after the fix in f926b17 (prepare training arrays
# once instead of 3x, which is what actually oom'd the previous attempt at 31.6gb).

echo "running on node: $HOSTNAME"
date

mkdir -p logs
source venv/bin/activate
export PYTHONUNBUFFERED=1

echo "=== q2/q3: ebnerd reranker + ablation (large scale, eval only) ==="
date
python -m src.evaluation.evaluate_reranker ebnerd --features-dir data/features_large --out-dir data/features_large
date

echo "pipeline finished"
date
