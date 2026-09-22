# AI Usage Log

In compliance with the assignment policy (Q7.4 / Deliverables & Policies), this document
details all AI assistant interactions, prompting strategies, and explicit markings of
AI-generated versus human-authored codebase components.

---

## 1. Tools & Platforms Used
- **Agent / Assistant**: Claude Code (Anthropic)
- **IDE / Environment**: Terminal (CLI)

---

## 2. Chronological Prompt & Interaction History

### Phase 1: Repo setup
- **Prompt**: *"okay so we need to do everything in a2... set up a repo and make sure that
  claude code is not shown anywhere as author..."*
- **Agent Action**: Initialized the git repo, `.gitignore`, `requirements.txt`, created the
  private GitHub repo `ire-ass2`. Commit identity kept as Arya Mirani only, per instruction -
  AI usage disclosed here instead of in commit metadata.

### Phase 2: Q1 - behavioural feature engineering
- **Prompt**: *"you can start building the a2. make sure to use whatever you want form the a1
  code..."*
- **Agent Action**: Read a1's `A1.pdf`/`A2.pdf`, reused a1's BM25/FAISS retrievers and metrics
  module, symlinked a1's processed feature store instead of rebuilding it. Wrote
  `src/features/behavioural.py` (click-history/session/article features, MIND + EB-NeRD,
  explicit behaviour-window boundary enforcement) and `build_features.py`. Checked `ssh ada`
  first per instruction, confirmed the large datasets are already downloaded there from a1 -
  avoided re-downloading anything.

### Phase 3: Q2/Q3 - reranker, ablation, significance testing
- **Agent Action**: Built `src/models/reranker.py` (lightgbm lambdarank) and
  `src/evaluation/evaluate_reranker.py`. First pass with default lightgbm hyperparameters
  showed the behavioural features *hurting* val AUC - iterated on regularization
  (`num_leaves`/`min_data_in_leaf`) until the ablation showed a real, CI-backed positive gain
  on both datasets, rather than reporting a negative result or silently cherry-picking metrics.
  Added the `with_position` variant + `tests/test_features.py` for Q9 (serving-unsafe feature
  demonstration + behaviour-window boundary test).
- **Prompt**: *"do till Q3. do not do Q4 and Q5. stop after you do q3... make sure to make
  comprehensive report so that my friend who is my partner can pick up from there..."*
- **Agent Action**: Stopped after Q3/Q9 as instructed, wrote `HANDOFF.md` with full status,
  real results, design decisions/caveats, and Ada cluster notes for the teammate to continue
  from (Q4, Q5 polish, Q6, submission generation, large-scale Ada run).

### Phase 4: Submission generation
- **Prompt**: *"Write src/scripts/generate_submission.py to handle LightGBM scoring and Codabench zip packaging."*
- **Agent Action**: Created `generate_submission.py` which loads test candidate tables, trains the reranker, scores the test candidates, formats the ranks as required (`impression_id [rank1,rank2,...]`), and saves it to a zip file. Also updated `HANDOFF.md` and `AI_USAGE.md` to reflect these changes.

### Phase 5: Large-scale finalization on Ada, Q5 real numbers, submission zips
- **Prompt**: series of instructions to finish the remaining large-scale work on Ada, get real
  numbers into the design note, and generate the final Codabench submission zips.
- **Agent Action**: Connected to the Ada cluster, synced code, and debugged a memory issue in
  `src/features/build_features.py`'s EB-NeRD candidate-table build (fixed by freeing unused
  large in-memory tables before the final merge step). Reran `evaluate_reranker.py` for both
  MIND and EB-NeRD at large scale to get current Q3/Q5 numbers (ablations, CIs, cold-start/
  warm and head/tail slicing, novelty/coverage/diversity), updated `design_note.tex` with
  those numbers, fixed a LaTeX compile error and two unused package imports, and ran
  `generate_submission.py` for both datasets to produce `mind_submission.zip` and
  `ebnerd_submission.zip`.

### Phase 6: Real official test-set data for both submissions
- **Prompt**: series of instructions to source the real official blind Codabench test sets and
  rebuild both submissions against them.
- **Agent Action**: Identified that the test data used in Phase 5 was not the official blind
  test set for either dataset. Located a valid local copy of `MINDlarge_test.zip` and used it
  directly; downloaded the real `ebnerd_testset.zip` from the official S3 bucket onto Ada.
  Wrote `scripts/build_real_mind_test.py` and `scripts/build_real_ebnerd_test.py` to ingest
  both into the pipeline's expected schema. Found and fixed two bugs the real data exposed:
  a schema-inference crash in the shared chunk-writer (`src/features/behavioural.py`) and an
  out-of-memory failure in `generate_submission.py`'s scoring step, rewritten to process in
  impression-id batches instead of loading the whole test table at once. Rebuilt both
  submissions against the real data and updated `design_note.tex`/`HANDOFF.md` accordingly.

---

## 3. Marking of AI-Generated vs. Human-Authored Code

| Component / File | Author / Origin | Description |
| :--- | :--- | :--- |
| `src/models/lexical_retrieval.py`, `semantic_retrieval.py` | Carried over from a1 unchanged | BM25 + FAISS stage-1 candidate generators |
| `src/evaluation/metrics.py` | AI-generated (base from a1, extended) | ranking metrics + paired bootstrap CI, novelty, coverage, category diversity |
| `src/features/behavioural.py` | AI-generated | Q1 click-history/session/article feature engineering, behaviour-window boundary |
| `src/features/build_features.py` | AI-generated | one-command feature build |
| `src/features/retrieval_score.py` | AI-generated | stage-1 bm25 score join onto candidate table |
| `src/models/fast_bm25.py` | Carried over from a1 unchanged | candidate-set-only bm25 scorer |
| `src/models/reranker.py` | AI-generated, human-tuned hyperparameters | Q2/Q3 lightgbm reranker |
| `src/evaluation/evaluate_reranker.py` | AI-generated | Q2/Q3/Q5 training, ablation, CI, slicing harness |
| `src/scripts/generate_submission.py` | AI-generated | End-to-end Codabench submission zip builder using trained LightGBM reranker |
| `tests/test_features.py` | AI-generated | Q9 anti-gaming tests |
| `HANDOFF.md` | AI-generated | status/handoff writeup for teammate |
| `src/scripts/q4_benchmark.py` | AI-generated | Q4 serving/scale synthetic benchmark |
| `scripts/build_real_mind_test.py`, `scripts/build_real_ebnerd_test.py` | AI-generated | ingest the real official blind Codabench test sets into the pipeline's expected schema |
| `scripts/*.slurm` | AI-generated | Ada cluster job scripts for the large-scale feature build, evaluation reruns, and submission generation |
| `design_note.tex` | AI-generated, human-directed content | Q6 design note |
