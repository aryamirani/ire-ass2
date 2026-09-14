#!/bin/bash
#SBATCH --job-name=ire_a2_ebnerd
#SBATCH --output=logs/ebnerd_retry_%j.out
#SBATCH --error=logs/ebnerd_retry_%j.err
#SBATCH --time=18:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=31000M
#SBATCH --partition=u22
# retry after the first attempt (job 2696440) got the build_features step oom-killed
# during ebnerd_large's build (mind_large succeeded fine at 24gb - see commit 122c016 for
# the actual root cause + fix: build_ebnerd() was loading all 3 interaction splits upfront).
# pushing closer to the 32gb 'low' qos ceiling this time now that the fix is in, and only
# rebuilding ebnerd (--datasets ebnerd) since mind already succeeded - no point re-running
# 40 minutes of already-good work.

echo "running on node: $HOSTNAME"
date

mkdir -p logs
source venv/bin/activate

echo "=== q1: rebuilding just ebnerd_large candidate tables (fixed version) ==="
date
python -m src.features.build_features --processed data/processed --out data/features_large --datasets ebnerd
date

echo "=== q2/q3: ebnerd reranker + ablation (large scale) ==="
date
python -m src.evaluation.evaluate_reranker ebnerd --features-dir data/features_large --out-dir data/features_large
date

echo "pipeline finished"
date
