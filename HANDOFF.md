# Handoff: where A2 stands (Q1-Q3 done, Q4/Q5/Q6 left)

Wrote this up so whoever's picking this up doesn't have to reverse-engineer the repo.
Everything below has actually been run against real (small/demo-scale) MIND + EB-NeRD
data, numbers are copy-pasted from real output, not made up. That said, read the
"Known deviations from the literal spec" section below before assuming Q1-Q3 are 100%
what the PDF describes - they're a defensible interpretation, tested and working, but
there are a couple of real gaps worth knowing about, not just polish items.

## Large-scale run on Ada (in progress as of this writing) + no merge conflicts expected

**Live status update**: MIND's large-scale run (job 2696440) **completed successfully end to
end** - feature build, Q9 tests, Q2/Q3 reranker training/ablation, all of it. Real numbers are
in the "Real results" section below (MIND LARGE table) - they're stronger than the small-scale
run's, with all 4 metrics now excluding zero on the main claimed gain, not just AUC.

EB-NeRD's build **got OOM-killed** on that same job (ebnerd_large's test split alone is
12.57M impressions with list-type columns - `build_ebnerd()` was loading train+val+test
interactions all upfront, which is what actually blew the 24GB budget, not the candidate-table
chunking). Root cause found and fixed (commit `122c016`: load one split at a time instead).
Retried as a dedicated job (2696566, ebnerd-only, 10 cpu/31GB - pushed closer to my 32GB QOS
ceiling since the actual bug is fixed now, not just papering over it with more memory) - status
of that retry: check this section again, or `squeue -u arya.mirani` if you have access to my
Ada session (you don't, by default - see the merge-conflict section for what that means for
you specifically).

After the small-scale local numbers below were validated, we moved to running the actual
**Q1-Q3 pipeline on the real large datasets** (MINDlarge + ebnerd_large - not the small/demo
ones) on the Ada cluster, since that's genuinely what the assignment wants for anything beyond
local dev/debugging. Status and what you need to know:

- **Where**: Ada, `~/ire_ass2` (rsynced from this repo, not a separate clone - same git history).
  `data/raw` and `data/processed` there are symlinked to `~/ire_ass1/data/{raw,processed}`,
  which already had the full MINDlarge (1.79M train impressions, 130K articles) and
  ebnerd_large (10.86M train impressions, 125K articles) datasets fully downloaded/processed
  from A1's own work - nothing was re-downloaded.
- **Job**: slurm job running `scripts/run_large_pipeline.slurm`, writing to
  `~/ire_ass2/data/features_large/` on Ada - **deliberately a different directory from
  `data/features/`** so it never touches/overwrites the small-scale local run's output. This
  satisfies "keep them in a different folder" literally, just on the cluster rather than
  locally (there was never a reason to also store 24M+ candidate rows on a laptop).
- **Code parity**: the code on Ada is a plain `rsync` of this exact repo at commit `6499a7b`
  (everything in `src/`, `tests/`, `scripts/` - not a fork or a separately-maintained copy).
  We double-checked with `rsync --dry-run --itemize-changes` and the only prior mismatch was
  one slurm resource setting I'd hand-edited directly on Ada to get past a quota rejection
  (see below) - that's now synced back into git too, so there is no drift between what's
  committed and what's actually running.
- **Real scaling bugs found and fixed before this could even run**: the per-impression BM25
  join was using a slow polars pattern that profiled out to ~7-8 hours on ebnerd_large's scale
  alone; the candidate-table builder was accumulating one giant unbounded python list that
  would plausibly have needed 60-100+ GB of memory and crashed. Both fixed (see commit history:
  `70dd459`, `db5877c`, `b7637bd`) and re-verified against the local small-scale run afterward -
  identical row counts and near-identical AUC numbers (float32 vs float64 rounding only), so
  these were pure performance/memory fixes, not behavior changes.
- **Ada account constraint**: this job is running under MY Ada account (arya.mirani), on the
  `low` QOS - hard cap of 10 CPUs / 32GB total. The job is currently running at ~24GB RSS
  against that cap, which is closer to the ceiling than I'd like - there's a real chance it
  gets OOM-killed before finishing, in which case the fix is a lower `CHUNK_IMPRESSIONS` in
  `src/features/behavioural.py` (currently 50,000). You don't have (and don't need) access to
  my Ada session for this - I'll report the actual numbers once the run finishes or fails, and
  either way the results/logs get pulled back into this repo or the handoff doc, not left
  stranded on the cluster under my account. If *you* later want to run something large-scale
  yourself (e.g. for Q4's serving benchmark), you'd do that under your own Ada account - but
  same rule as local dev applies: run **my** A1 pipeline (`ire_ass1/src/data/build_pipeline.py`)
  against your own downloaded raw MIND/EB-NeRD files to get a compatible `data/processed/`,
  not your own A1 code. Same `scripts/run_large_pipeline.slurm` pattern otherwise, just
  adjust the symlink targets and check your own QOS limits first (`sacctmgr show assoc
  user=<your-ada-username> format=qos`) since they might differ from mine.
- **Why this shouldn't cause you merge conflicts**: Q1-Q3 (`src/features/`, `src/models/`,
  `src/evaluation/evaluate_reranker.py`, `src/evaluation/metrics.py`, `tests/`) are considered
  **done and stable** - no further edits are planned there unless the Ada run surfaces an actual
  bug, in which case that'll be a separate, clearly-flagged commit before you start. Q4, Q5's
  remaining polish, Q6, the reranker-based submission generator, and the ada slurm/serving
  scripts are all **new work in new files** (a `src/serving/` module, a real `design_note.md`,
  maybe more of `src/scripts/`) - there's nothing for you to build on top of an existing file
  that's still actively changing. If you do want to extend `evaluate_reranker.py` further for a
  more thorough Q5 pass (it already has some slicing/beyond-accuracy code from Q3's work, just
  not as rigorously checked - see the "Testing & verification" section below), that's the one
  file where a genuine conflict *could* happen if we both touch it at once - just give me a
  heads up first, or we'll sort it out in a two-minute merge, it's not a big deal either way.
- Once the Ada run finishes, the real numbers will replace/supplement the small-scale ones
  below and this section will get updated with a link to the actual output
  (`data/features_large/{mind,ebnerd}_reranker_report.json` on Ada, plus the full slurm log).

## TL;DR of what's done

- **Q1** (click-history/session/article features): done for both datasets, with one real
  dataset-imposed gap - MIND has **no session features** at all (see below), `src/features/`
- **Q2** (two-stage retrieve-then-rank reranker): done, `src/models/reranker.py` - but "stage 1"
  reranks the dataset's own served candidate list rather than a fresh top-100-200 retrieval
  against the full catalog (see below for why, this is standard practice on these datasets,
  not a shortcut)
- **Q3** (baseline reproduced + beaten + ablation + paired bootstrap CI): done,
  `src/evaluation/evaluate_reranker.py` - baseline is BM25 (from a1), not the official NRMS
  starter baseline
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

## Known deviations from the literal spec (read this before writing the design note)

1. **Candidate set is the dataset's own served impressions, not a fresh top-100-200 retrieval.**
   Q2 literally says "use assignment 1's candidate generator to retrieve top-K candidates
   (K ~ 100-200)". What's actually implemented: for each impression, we take whatever
   candidate list MIND/EB-NeRD itself served the user (the `impressions`/`article_ids_inview`
   field) and BM25-score *those*, we don't run `BM25CandidateGenerator.retrieve()` against the
   full ~20-50k article catalog to build a fresh top-K list. Measured average candidate count:
   **MIND ~42/impression (max 294), EB-NeRD ~11/impression (max 72)** - nowhere near 100-200.
   This is deliberate, not an oversight: MIND/EB-NeRD only give you click labels for the
   candidates they actually served (1 positive + a handful of sampled negatives per
   impression) - there is no ground truth for "did the user click article X" for any article
   outside that served list, so you *can't* compute AUC/MRR/nDCG against a freshly-retrieved
   top-200 pool even if you wanted to. This is standard practice for reranking work on these
   specific datasets. If you want the literal "retrieve top-200 from the full catalog" step to
   exist somewhere, it'd have to be a separate recall@K-style evaluation (like a1 already did),
   not part of the AUC/MRR/nDCG re-ranking pipeline. Worth a paragraph in the design note either
   way so it doesn't look like an oversight.

2. **MIND has zero session features - not a bug, the dataset doesn't have the columns.**
   Checked directly: `data/processed/mind/train_interactions.parquet` has columns
   `['impression_id', 'user_id', 'time', 'history', 'impressions']` - no `session_id`, no dwell
   time, no scroll data. So `avg_history_read_time`, `avg_history_scroll_pct`, and
   `session_prior_impressions` only exist for EB-NeRD (see `BEHAVIOURAL_FEATURES_MIND` vs
   `BEHAVIOURAL_FEATURES_EBNERD` in `src/models/reranker.py`). `position_in_impression` (the
   position-bias feature) is the only "session-ish" thing MIND gets, and it's deliberately
   excluded from training anyway (see Q9). State this plainly in the design note - it's a real
   dataset limitation, don't try to fake session features for MIND.

3. **click-history features use category only, not titles/embeddings.** Q1 lists "titles,
   categories, embeddings" as example click-history signals. Only category-match
   (`category_match`, `recency_weighted_category_match`) is implemented; there's no
   title-text-similarity or embedding-cosine-similarity-to-history feature. A1's FAISS
   embeddings exist and could be wired in as a `semantic_similarity_to_history` feature but
   this hasn't been done. Worth adding if there's time before the deadline, otherwise
   mention it as a limitation.

4. **Q3's baseline is BM25 (a1's), not NRMS.** The assignment says "reproduce the
   official/starter baseline (e.g., NRMS from the ebnerd-benchmark repo, or the MIND
   baseline)" - the "e.g." makes this ambiguous. Went with BM25 since it's what a1 already
   built, needs no GPU/starter-repo integration, and Q2 explicitly allows GBDT (not just
   neural) as the reranker itself. If your grader/rubric expects an actual NRMS
   reproduction specifically, that's a real, unstarted gap - flagging it clearly rather
   than letting it look done.

## How to reproduce all of it from a clean checkout

**Important for whoever's picking this up on a different machine**: `data/` is entirely
gitignored (per Q8's policy) and the `data/raw`/`data/processed` symlinks are gitignored too -
they only exist on my machine, they are NOT in the git history. A fresh `git clone` gives you
`src/`, `tests/`, and no data at all.

**CORRECTION (this used to say "use your own separate A1 checkout" - that was wrong, ignore
any earlier version of this doc that said that):** A1 was individual work, so Samarth has his
own separate A1 submission too - **do not use it for A2.** All of this repo's Q1-Q3 code was
built and tested against the specific schema, temporal-split boundaries, and column choices
made in **my (Arya's) A1 pipeline**, not the generic MIND/EB-NeRD format. Two independently
written A1 pipelines parsing the exact same public dataset will still make different choices
(split cutoffs, column names/types, how history windows get built) - running this repo's
feature engineering against a differently-shaped processed store risks silent, hard-to-spot
bugs at best and a completely different assignment at worst. Samarth's been added as a
collaborator on `https://github.com/aryamirani/ire_ass1` specifically so he can pull my
pipeline code and run it himself:

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# get MY a1 pipeline code (not your own a1), then run it against your own downloaded
# raw MIND/EB-NeRD files (same public datasets, doesn't matter who downloads them) to get
# a data/processed/ that actually matches what this repo's code expects
git clone https://github.com/aryamirani/ire_ass1.git /path/to/somewhere/ire_ass1_arya
cd /path/to/somewhere/ire_ass1_arya
# download data/raw/{mind,ebnerd} per its own README.md / setup_data.sh, then:
python -m venv venv && source venv/bin/activate && pip install -r requirements.txt
python src/data/build_pipeline.py

# back in ire-ass2:
ln -s /path/to/somewhere/ire_ass1_arya/data/raw data/raw
ln -s /path/to/somewhere/ire_ass1_arya/data/processed data/processed
```

`build_features.py` expects this exact schema in `data/processed/<dataset>/`, produced by
**my** `src/data/build_pipeline.py` - if what you end up with doesn't look like this, you
probably ran the wrong pipeline (double check it's my repo, not your own):
- `mind/{train,val,test}_interactions.parquet`: columns `impression_id, user_id, time, history, impressions`
- `mind/articles.parquet`: needs `article_id, category, title, abstract`
- `ebnerd/{train,val,test}_interactions.parquet`: needs `impression_id, user_id, impression_time, article_ids_inview, article_ids_clicked, session_id`
- `ebnerd/user_history.parquet`: needs `user_id, impression_time_fixed, article_id_fixed, read_time_fixed, scroll_percentage_fixed`
- `ebnerd/articles.parquet`: needs `article_id, title, abstract` (or `subtitle`), `category_str`, `published_time`

Then, same for everyone:
```bash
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

## Testing & verification - what actually gives confidence this works, and what doesn't

Being precise about this rather than just asserting "it's tested":

**Unit tests** (`tests/test_features.py`, `tests/test_metrics.py`, 11 tests, all passing,
run with `python -m pytest tests/ -v`):
- behaviour-window boundary: a synthetic user with one click before an impression and one
  click *after* it (in the future) - asserts the future click is invisible to
  `click_count_history`. This is the actual Q9 leakage-prevention check.
- MIND's native `history` field is consumed as-is and produces the right candidate rows.
- `position_in_impression` is asserted to never be in the reranker's "safe" feature lists.
- ranking metrics (AUC/MRR/nDCG) against hand-constructed perfect/inverted score arrays with
  known correct answers.
- `paired_bootstrap_ci`: one case with a constant +0.1 synthetic gain (asserts the CI centers
  on 0.1 and excludes zero), one with identical arrays (asserts the gain is exactly 0). This
  specifically closes a gap that existed until just now - the CI function every Q3 claim
  depends on had no direct test.
- novelty/coverage/category-diversity: small hand-computable cases (e.g. 3 distinct categories
  -> diversity 1.0, all-same -> 0.0).

These are all synthetic/small-input tests - they check the *logic* is correct (the boundary
condition, the formula), not that the numbers on real data are "good."

**What was checked against real data, but by inspection, not an automated assertion:**
- Ran the feature builders on real 200-5000-row samples of the actual local MIND/EB-NeRD data
  during development and eyeballed the output (shapes, label sums matching expected click
  counts, popularity/freshness ranges looking sane, no nulls where there shouldn't be any)
  before trusting the full run.
- Ran the full feature build over the **entire** local train/val/test splits (not samples) -
  4.58M MIND candidate rows, 2.3M EB-NeRD - completed without errors, row counts consistent
  with impression counts x candidates/impression.
- Ran the reranker training + evaluation end-to-end on the real, full local val splits
  (15,696 MIND impressions, 23,289 EB-NeRD impressions) - not toy data.
- Sanity check against a1's own numbers: a1's `design_note.md` reported MIND BM25 AUC 0.5439
  and EB-NeRD BM25 AUC 0.4878 on their own sampling; this repo's from-scratch BM25 baseline
  came out to 0.5525 (MIND) and 0.4895 (EB-NeRD) - close enough (different candidate sampling/
  eval methodology, not the identical computation) to be a real signal the pipeline isn't
  fundamentally broken, not a rigorous cross-validation.

**What was NOT done, be aware of this:**
- No evaluation against a held-out test split - only train (to fit) -> val (to evaluate) was
  run. The test split exists in the feature tables but nothing has scored it yet.
- No independent/second-implementation cross-check of the metrics math beyond the unit tests
  above (i.e., nobody re-derived AUC/nDCG by hand on the real data to confirm sklearn's
  `roc_auc_score`/`ndcg_score` are being fed the right shapes - the unit tests cover this on
  small synthetic arrays, which is the standard way to trust a metrics function, but flagging
  the boundary of what "tested" means here).
- Diversity/novelty/coverage numbers on real data were read once and judged "plausible" (e.g.
  coverage 6% for MIND top-5, 30% for EB-NeRD) but not independently verified against a
  hand-computed expectation the way the AUC numbers were cross-checked against a1.
- No code review by a second person (obviously - your read of this repo is effectively that
  first review).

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

### MIND (LARGE - real MINDlarge, 1.79M train / 223,275 val impressions, 130K articles)
Ran on Ada (job 2696440), completed cleanly. This is the real result, not a small-scale
stand-in - use this one for the design note, not the small-scale table above.

| variant | AUC | MRR | nDCG@5 | nDCG@10 |
|---|---|---|---|---|
| bm25 baseline | 0.5545 | 0.2882 | 0.2541 | 0.3117 |
| reranker (retrieval+article only) | 0.5785 | 0.2874 | 0.2578 | 0.3166 |
| reranker (+ behavioural/session) | **0.5999** | **0.3081** | **0.2801** | **0.3388** |

- gain vs bm25 (AUC): **+0.0454** [95% CI 0.0440, 0.0468]
- gain vs bm25, all 4 metrics: MRR +0.0199 [0.0188,0.0211], nDCG@5 +0.0261 [0.0250,0.0271],
  nDCG@10 +0.0272 [0.0262,0.0282] - **unlike the small-scale run, every metric excludes zero
  here**, not just AUC. More val data (223K vs 15.7K impressions) gives much tighter CIs.
- ablation gain from behavioural features: AUC +0.0214 [0.0206,0.0223], MRR +0.0207
  [0.0198,0.0216], nDCG@5 +0.0223, nDCG@10 +0.0222 - all exclude zero
- Q9 position-feature inflation is much smaller at this scale: AUC +0.0024, MRR -0.0003
  (not even positive!), nDCG@5 +0.0001, nDCG@10 +0.0002 - worth noting in the design note
  that the leakage effect that was clearly visible at small scale (~+0.005 AUC) mostly
  washes out with more data, interesting finding either way
- Q5 slicing: cold-start (n=20,709) AUC 0.5574 vs warm (n=202,566) AUC 0.6043 - same
  direction as small-scale. Head articles (top 20% popularity, n=72,596) AUC 0.6900 vs tail
  (n=150,679) AUC 0.5565 - same story, popularity bias is real and large at this scale too
- Beyond-accuracy: novelty 15.487 [15.473,15.501], coverage 0.1003 (2,321/23,142 articles
  ever shown in a top-5 across all val impressions)
- Full JSON: `data/features_large/mind_reranker_report.json` on Ada (also saved locally at
  the time of this run - ask Arya if you can't find it)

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
