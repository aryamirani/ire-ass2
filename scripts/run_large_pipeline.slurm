#!/bin/bash
#SBATCH --job-name=ire_a2_large
#SBATCH --output=logs/large_pipeline_%j.out
#SBATCH --error=logs/large_pipeline_%j.err
#SBATCH --time=18:00:00
#SBATCH --cpus-per-task=24
#SBATCH --mem-per-cpu=3000
#SBATCH --partition=u22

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
