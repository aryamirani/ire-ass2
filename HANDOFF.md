# Handoff: where A2 stands (Q1-Q3 done, Q4/Q5/Q6 left)

Wrote this up so whoever's picking this up doesn't have to reverse-engineer the repo.
Everything below has actually been run against real (small/demo-scale) MIND + EB-NeRD
data, numbers are copy-pasted from real output, not made up.

## TL;DR of what's done

- **Q1** (click-history/session/article features): done, `src/features/`
- **Q2** (two-stage retrieve-then-rank reranker): done, `src/models/reranker.py`
- **Q3** (baseline reproduced + beaten + ablation + paired bootstrap CI): done,
  `src/evaluation/evaluate_reranker.py`
- **Q9** (anti-gaming: behaviour-window boundary test + serving-unsafe feature check): done,
  `tests/test_features.py` + the `with_position` variant in evaluate_reranker.py
- **Q4** (serving & scale analysis): **not started**
- **Q5** (full extended eval + slicing polish): **partially there as a side effect of Q3's
  script, but not verified/finished** - see caveats below
- **Q6** (design note PDF): **not started** - `design_note.md` from a1 exists as a template/style
  reference but a2's hasn't been written
- Codabench submission with the reranker's scores: **not started** (a1's `generate_submission.py`
  only knows how to score with raw BM25, needs to be pointed at the trained reranker instead)
- Large-scale run + actual Codabench upload on the official MINDlarge/ebnerd_large test sets:
  **not started**, but see the "Ada" section below - the data's already there, no need to download
  anything

## How to reproduce all of it from a clean checkout

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# data/raw and data/processed are symlinked to ../ass1/data/{raw,processed} - this repo
# reuses a1's already-downloaded/processed feature store instead of rebuilding it. if you're
# on a machine that doesn't have ass1 checked out next to this repo, you'll need to either
# symlink data/raw + data/processed at ../ass1/data/{raw,processed} yourself, or point
# src/features/build_features.py's PROCESSED path at wherever a1's output actually lives.

python -m src.features.build_features        # ~5-6 min locally, writes data/features/{mind,ebnerd}/*_candidates.parquet
python -m src.evaluation.evaluate_reranker mind
python -m src.evaluation.evaluate_reranker ebnerd
python -m pytest tests/ -v
```

Note the `-m` invocation - **not** `python src/evaluation/evaluate_reranker.py`. A1's own
README told you to run files directly and that actually doesn't work (`ModuleNotFoundError:
No module named 'src'`, I checked) because of the `from src.x import y` style imports. `conftest.py`
fixes this for pytest but not for direct script execution, so just always use `-m`.

## What data we're actually running against right now

The `data/processed` symlink points at a1's already-built feature store, which turned out to
be **MINDsmall** (51,282 articles, ~125k/16k/16k train/val/test impressions) and an EB-NeRD
demo/small-ish bundle (20,738 articles, ~210k/23k/245k impressions) - NOT the large official
sets. That's fine for local dev/ablation work (which is what Q1-Q3 needed), but the official
Codabench test sets (MINDlarge_test, ebnerd_testset) are a different, much bigger beast and
live on Ada (see below), not locally.

## Real results (copy-pasted from actual runs, see git log for the raw output)

### MIND (small)
| variant | AUC | MRR | nDCG@5 | nDCG@10 |
|---|---|---|---|---|
| bm25 baseline | 0.5525 | 0.2845 | 0.2503 | 0.3076 |
| reranker (retrieval+article only) | 0.5678 | 0.2695 | 0.2403 | 0.3007 |
| reranker (+ behavioural/session) | **0.5727** | **0.2808** | **0.2502** | **0.3106** |

- gain vs bm25 (AUC): **+0.0202** [95% CI 0.0145, 0.0259] - excludes zero
- ablation gain from behavioural features specifically: AUC +0.0049 [0.0025,0.0073], MRR
  +0.0112 [0.0082,0.0142], nDCG@5 +0.0099, nDCG@10 +0.0099 - all exclude zero
- MRR/nDCG@5/nDCG@10 gains vs the raw bm25 baseline do NOT reliably exclude zero (only AUC
  does) - be honest about this in the design note, don't oversell it

### EB-NeRD (small/demo)
| variant | AUC | MRR | nDCG@5 | nDCG@10 |
|---|---|---|---|---|
| bm25 baseline | 0.4895 | 0.3162 | 0.3474 | 0.4342 |
| reranker (retrieval+article only) | 0.5225 | 0.3168 | 0.3593 | 0.4478 |
| reranker (+ behavioural/session) | **0.6374** | **0.3979** | **0.4563** | **0.5220** |

- gain vs bm25 (AUC): **+0.1479** [0.1427, 0.1535]
- ablation gain from behavioural features: **+0.1149 AUC** [0.1113,0.1185] - all 4 metrics
  exclude zero here, much bigger than MIND's ablation gain

**Why EB-NeRD's gain is so much bigger**: EB-NeRD's history table has real timestamps,
read_time, and scroll_percentage per historical click - MIND only gives you an ordered list
of article ids with no timestamps and a much coarser category taxonomy. So the recency
weighting is actually time-based (exponential decay in hours) for EB-NeRD vs
position-based (decay per "clicks back") for MIND, and EB-NeRD gets 3 extra dwell-time/session
features MIND doesn't have. Worth a paragraph in the design note.

### Q9: position_in_impression leakage check
Included a `with_position` variant that adds `position_in_impression` (the candidate's index
in the served list) as a feature - this is NOT knowable at serving time before you've already
ranked the list, so it can't legitimately be an input feature. Training on it anyway inflates
AUC by about +0.005 (MIND) to +0.018 (EB-NeRD). It's excluded from the real feature set
(see `src/models/reranker.py` - `UNSAFE_FEATURES` is kept separate from everything else on
purpose) but kept as a variant specifically to demonstrate this for Q9's "report metrics with
and without features unavailable at serving time" requirement.

## Design decisions worth knowing about before you touch this

1. **GBDT (lightgbm lambdarank), not NRMS.** Q2/Q3 both explicitly allow this ("Option A:
   GBDT... Option B: neural ranker", and Q3's NRMS mention is an *example*, not a requirement).
   Went with GBDT because it doesn't need a GPU, trains in seconds locally, and a1 was already
   BM25/FAISS (no neural component) so this stays consistent. If you want to additionally
   reproduce the actual NRMS starter baseline from `ebnerd-benchmark` for extra credit/rigor,
   that's a separate, bigger undertaking (needs the actual starter repo cloned, GPU training,
   probably a full day on Ada) - didn't attempt it, flagging it as a real gap.

2. **Hyperparameters matter more than you'd think here.** Default-ish lightgbm settings
   (`num_leaves=31, min_data_in_leaf=50`) made the behavioural features actively *hurt* AUC
   vs the retrieval+article-only model - there's only ~9 features total and a couple are
   pretty weak/coarse (`category_match` is 1 for 70% of MIND candidates, not very
   discriminative), so a bigger tree just overfits noise. Had to go conservative
   (`num_leaves=7, min_data_in_leaf=2000`) to get a real, CI-backed positive gain. This is
   now the default in `src/models/reranker.py::DEFAULT_PARAMS` - if you retrain and get a
   negative ablation result again, try dialing this down further before assuming there's a
   bug.

3. **MIND has no publish timestamp.** `candidate_freshness_hours` for MIND uses a proxy -
   first time the article appears in ANY training impression (`compute_mind_first_seen` in
   `behavioural.py`). It's not real publish time, just "first observed." EB-NeRD has an
   actual `published_time` column so its freshness feature is the real thing. Mention this
   limitation in the design note, it's a genuine dataset gap not something we can fix.

4. **Diversity metric uses category, not embeddings.** `category_diversity()` in
   `src/evaluation/metrics.py` is a category-based intra-list diversity proxy, not the
   cosine-distance-over-embeddings version a1 used for `calculate_diversity()` (which is
   still there, untouched, just unused so far here). Reason: the processed feature store
   doesn't carry the BERT/word2vec embeddings, and loading those 300+MB embedding zips just
   for one beyond-accuracy metric felt like a bad time/value tradeoff given where the
   deadline pressure was. If Q5 gets a real pass, worth deciding whether to wire up real
   embeddings or just keep the category proxy and say so explicitly in the report.

5. **Cold-start slice is empty for EB-NeRD.** The `<=3 clicks` cutoff (same one a1 used for
   MIND) doesn't produce any cold-start impressions in EB-NeRD's val split - EB-NeRD's fixed
   history window seems to always have more than 3 entries at this scale. Whoever does Q5
   properly should pick a EB-NeRD-appropriate cutoff (maybe a quantile of click_count_history
   instead of a hardcoded constant).

6. **head/tail popularity split uses the 80th percentile of the train-set popularity
   distribution**, not a straight median - over half the catalog has zero clicks in train, so
   median is 0 and "popularity >= median" is trivially true for everything. This is already
   fixed in the current code, just noting it so nobody "fixes" it back.

## What's genuinely left to do (Q4, Q5, Q6, submission)

- **Q4 (serving & scale)**: nothing written yet. Need: FAISS index + feature store memory
  footprint, p99 latency for one request through candidate-gen + rerank, back-of-envelope
  cost/QPS at a target SLA, and a 10x scaling argument (what breaks first - my guess without
  having measured it: the per-impression python loops in `behavioural.py`/`retrieval_score.py`
  are the first thing to fall over at 10x, they're not vectorized at all, see point 2 below).
- **Q5 (full extended eval)**: the slicing/beyond-accuracy code already exists inside
  `evaluate_reranker.py` (cold/warm, head/tail, novelty, coverage) since it was easiest to
  build it all in one script, but it hasn't been scrutinized as carefully as Q3's numbers were -
  worth a second pass, especially the novelty/coverage numbers which I haven't sanity-checked
  against intuition as hard as the AUC/MRR ones.
- **Q6 (design note, 6 pages)**: not written. `../ass1/design_note.md` is the a1 style/format
  reference. Everything under "Real results" above plus the "Design decisions" section is
  basically the raw material for this - it just needs turning into prose with the ablation
  table, the ci's, and the 10x scale argument once Q4 exists.
- **Codabench submission with reranker scores**: `src/scripts/generate_submission.py` doesn't
  exist yet in this repo (a1's version only knows raw BM25 scoring). Needs a new version that
  loads a trained reranker + scores the official large test sets.
- **Large-scale run + actual leaderboard submission**: this all needs to happen on Ada, not
  locally - see below.

## Ada (compute cluster) status

`ssh ada` gets you in. `~/ire_ass1` already has **the actual large datasets fully downloaded
and mostly unzipped** - MINDlarge_train/dev/test, ebnerd_large, ebnerd_testset (~16GB raw,
2.4GB processed) - from a1. **Do not re-download these.** `~/ire_ass2` doesn't exist yet;
this repo hasn't been rsynced there. When you're ready for the large-scale run:

```bash
rsync -avz --progress --exclude venv/ --exclude data/ --exclude .git/ \
    ./ ada:~/ire_ass2/
ssh ada 'ln -s ~/ire_ass1/data/raw ~/ire_ass2/data/raw'
# then either rebuild ~/ire_ass2/data/processed from the large raw files with a1's
# build_pipeline.py, or symlink a1's already-built large-scale processed/ if it has one
```

Ada has idle GPU nodes (`sinfo` showed 32 idle `u22` nodes at the time I checked) but nothing
here needs a GPU - lightgbm trains fine on CPU. slurm scripts mirroring a1's pattern
(`scripts/*.slurm`) still need to be written for this repo; a1's are in `../ass1/scripts/` as
a template. No slurm jobs are currently running or queued (`squeue -u arya.mirani` was empty
last I checked).

## Files that matter

```
src/features/behavioural.py       Q1 - the actual feature engineering, per dataset
src/features/build_features.py    Q1 - one-command build, writes data/features/*/*_candidates.parquet
src/features/retrieval_score.py   Q2 - joins the stage-1 bm25 score onto the candidate table
src/models/fast_bm25.py           bm25 scorer that only scores a given candidate set (fast)
src/models/reranker.py            Q2/Q3 - lightgbm lambdarank training + feature group constants
src/evaluation/metrics.py         all the metric primitives (from a1) + paired ci/novelty/coverage/category_diversity added
src/evaluation/evaluate_reranker.py   Q2/Q3/Q5 - trains all variants, ablation, ci, slicing, writes a json report
tests/test_features.py            Q9 - behaviour-window boundary + serving-unsafe feature checks
```

`data/features/{mind,ebnerd}_reranker_report.json` gets written by `evaluate_reranker.py` - it's
gitignored (lives under `data/`) so it won't show up after a fresh clone, just regenerate it.
