# Information Retrieval Assignment 2: Learning from Click-Logs

CS4.406: Information Retrieval & Extraction — News Recommendation Systems.

Builds on [Assignment 1](https://github.com/aryamirani/ire_ass1) (lexical + semantic candidate
retrieval on MIND and EB-NeRD) by adding behavioural signals from click-logs, a two-stage
retrieve-then-rank pipeline, a baseline reproduction + ablation, and a serving/scale analysis.

See **HANDOFF.md** for the full status writeup (what's done, real results, known gaps,
design decisions, Ada cluster notes). Short version below.

**New to this repo (especially an AI assistant picking this up)?** Read
**`AGENT_ONBOARDING.md`** first - it covers repo access, data setup, what's safe to build on
vs. what to leave alone, and git conventions already in place.

## Directory Structure
- `data/raw/`, `data/processed/`: symlinked to `../ass1/data/{raw,processed}` - we reuse a1's
  feature store rather than rebuilding it.
- `data/features/`: candidate-level tables (per impression x candidate) with the Q1
  behavioural features + stage-1 bm25 score, written by `src/features/build_features.py`.
- `src/features/`: Q1 feature engineering (`behavioural.py`, `retrieval_score.py`) + the build
  script.
- `src/models/`: `lexical_retrieval.py` / `semantic_retrieval.py` (from a1, unchanged),
  `fast_bm25.py`, `reranker.py` (Q2/Q3 GBDT reranker).
- `src/evaluation/`: `metrics.py` (metric primitives), `evaluate_reranker.py` (Q2/Q3/Q5 - trains
  the reranker variants, ablation, paired bootstrap CI, slicing).
- `tests/`: Q9 anti-gaming tests (behaviour-window boundary, serving-unsafe feature check).

## Quickstart (One-Command Reproduce)
```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python -m src.features.build_features
python -m src.evaluation.evaluate_reranker mind
python -m src.evaluation.evaluate_reranker ebnerd
python -m pytest tests/ -v
```
Note: use `python -m src.x.y`, not `python src/x/y.py` directly - the latter breaks on the
`from src...` imports.

## Status
Q1-Q3 + Q9 done and validated against real (small-scale) data. Q4, Q5 (polish), Q6, the
reranker-based Codabench submission, and the large-scale Ada run are still open - see
HANDOFF.md.

## Team
- Arya Mirani
- Samarth Singla
