#!/bin/bash
#SBATCH --job-name=ire_a2_large
#SBATCH --output=logs/large_pipeline_%j.out
#SBATCH --error=logs/large_pipeline_%j.err
#SBATCH --time=18:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=6000
#SBATCH --partition=u22
# my account is on ada's 'low' qos: hard cap of 10 cpus / 32gb total. a first attempt at
# --cpus-per-task=8 --mem-per-cpu=3750 (30gb) sat PENDING on QOSMaxCpuPerUserLimit even
# though 8<=10 - turns out this cluster ties mem-per-cpu to actual core allocation (node
# ratio is ~3.2gb/core), so requesting 3750mb/cpu silently needed ~10 cores to back it,
# right at/over the cap. --cpus-per-task=4 --mem-per-cpu=6000 (24gb) resolves to 8 real
# cores (24000/3200 rounded up) and got scheduled immediately - keep it phrased this way
# rather than bumping --cpus-per-task directly, or you'll hit the same pending issue

echo "running on node: $HOSTNAME, cpus: $SLURM_CPUS_PER_TASK"
date

mkdir -p logs

if [ ! -d "venv" ]; then
    echo "creating venv..."
    python3 -m venv venv
fi
source venv/bin/activate
pip install -q -r requirements.txt

echo "=== q1: building large-scale candidate tables (mind large + ebnerd large) ==="
echo "writing to data/features_large/ - kept separate from any small-scale dev output"
date
python -m src.features.build_features --processed data/processed --out data/features_large
date

echo "=== q9: anti-gaming tests ==="
python -m pytest tests/ -v

echo "=== q2/q3: mind reranker + ablation (large scale) ==="
date
python -m src.evaluation.evaluate_reranker mind --features-dir data/features_large --out-dir data/features_large
date

echo "=== q2/q3: ebnerd reranker + ablation (large scale) ==="
date
python -m src.evaluation.evaluate_reranker ebnerd --features-dir data/features_large --out-dir data/features_large
date

echo "pipeline finished"
date
