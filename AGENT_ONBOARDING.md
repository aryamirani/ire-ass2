# Start here (for whichever AI assistant picks this up next)

This is a briefing for an AI assistant helping Arya's teammate continue CS4.406
Assignment 2. Read this file first, in full, before touching anything. It tells you
where things are, what's safe to build on, what's off-limits, and how to avoid
stepping on work that's already done and verified.

## 1. What this repo is

- **Repo**: `https://github.com/aryamirani/ire-ass2` (private). Your user (the teammate)
  already has **write access** - confirmed collaborator with push permission, not just
  read. Clone it normally:
  ```bash
  git clone https://github.com/aryamirani/ire-ass2.git
  cd ire-ass2
  ```
- **Assignment**: `A2.pdf` in the repo root is the actual assignment spec - read it before
  doing anything else. It's a 2-person team assignment building on Assignment 1 (lexical +
  semantic retrieval), adding behavioural re-ranking, an ablation, serving/scale analysis,
  and Codabench submissions for MIND + EB-NeRD.
- **Status**: Q1, Q2, Q3, and Q9 are done, tested against real data, and considered stable.
  Q4 (serving/scale), Q5 (extended eval polish), Q6 (design note), the reranker-based
  Codabench submission generator, and a large-scale run of the whole thing are what's left.
  **Full details, real results, and honest caveats are in `HANDOFF.md` - read that next,
  it's the actual source of truth, not this file.** This file is just the "how do I get
  set up and not break anything" briefing.

## 2. Get the code and data working locally

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

**Data - IMPORTANT, read this carefully:** `data/` is entirely gitignored (per the
assignment's own git policy), so a fresh clone has none, and you have to build it yourself.
Assignment 1 was individual work, so your user *also* has their own separate A1 submission -
**do not use it for this repo.** All of A2's Q1-Q3 code was built and validated against the
schema/temporal-split/column-naming choices made in **Arya's specific A1 pipeline**
(`https://github.com/aryamirani/ire_ass1` - your user has been added as a collaborator there
specifically so you can get this). Two individually-written A1 pipelines will have made
different, incompatible choices even parsing the exact same public dataset (different split
boundaries, different column names/types, maybe different history-window handling) - if you
build the feature store with your user's own A1 code instead of Arya's, you will effectively
be doing a different assignment that happens to share a filename, and nothing in `src/`
here is guaranteed to work against it, even if it doesn't immediately error.

MIND and EB-NeRD themselves are the same public datasets either way (download them yourself
from the URLs in `A2.pdf` section "Part 0: Datasets & Setup", or once you've cloned
`ire_ass1` below, its own `README.md`/`setup_data.sh` - no need to get the raw files from
Arya directly, they're public),
but the **code that turns raw files into `data/processed/`** must be Arya's
`ire_ass1/src/data/build_pipeline.py`, run by you, on your own downloaded raw files:

```bash
git clone https://github.com/aryamirani/ire_ass1.git ../ire_ass1_arya   # or wherever
cd ../ire_ass1_arya
# download MIND-small/demo + EB-NeRD demo/small into data/raw/ (see its own README/setup_data.sh)
python -m venv venv && source venv/bin/activate && pip install -r requirements.txt
python src/data/build_pipeline.py     # produces data/processed/{mind,ebnerd}/*.parquet

cd ../ire_ass2   # back in this repo
ln -s ../ire_ass1_arya/data/raw data/raw          # optional, not directly read by this repo's code
ln -s ../ire_ass1_arya/data/processed data/processed
```

If for some reason you can't get Arya's A1 pipeline running, `HANDOFF.md`'s "How to
reproduce" section lists the exact schema `src/features/build_features.py` expects, so you
could in principle reshape your own A1 output to match it - but that's a fallback, not the
first thing to try. Talk to Arya before going that route.

Once `data/processed/` is in place (from Arya's pipeline), verify the whole thing actually
works before changing anything:

```bash
python -m src.features.build_features        # ~5 min on small/demo-scale data, writes data/features/
python -m src.evaluation.evaluate_reranker mind
python -m src.evaluation.evaluate_reranker ebnerd
python -m pytest tests/ -v                    # should be 11 passed
```

If `evaluate_reranker mind` doesn't print something close to `AUC: 0.57` for
`reranker_full`, something's wrong with your data setup before you go any further - don't
build on top of a broken baseline. Note the `-m` invocation style everywhere -
`python src/x/y.py` directly will fail on the `from src...` imports.

## 3. A large-scale run may already be sitting in the repo by the time you read this

Arya has been running (or has already finished, or may have had it fail and retry) the same
Q1-Q3 pipeline against the **actual large** MINDlarge + ebnerd_large datasets on the Ada
cluster, under their own Ada account - not yours, you don't need Ada access for this
specifically. Check `HANDOFF.md`'s "Large-scale run on Ada" section for the live status and,
once it's done, the real numbers and any `data/features_large/*_reranker_report.json`-derived
results pasted into that doc. If that section says the run is still in progress or failed,
ask Arya directly rather than assuming - don't re-run it yourself on your own Ada account
unless asked to; duplicate multi-hour cluster jobs waste everyone's compute budget.

## 4. What NOT to touch (this is the merge-conflict avoidance part)

These are done, tested against real data, and not expected to change further unless the
large-scale Ada run surfaces an actual bug (in which case that'll be a clearly-flagged commit
you'll see in `git log` before you start):

```
src/features/behavioural.py
src/features/build_features.py
src/features/retrieval_score.py
src/models/lexical_retrieval.py
src/models/semantic_retrieval.py
src/models/fast_bm25.py
src/models/reranker.py
src/evaluation/metrics.py
tests/test_features.py
tests/test_metrics.py
```

**One exception**: `src/evaluation/evaluate_reranker.py` already has some early Q5 work in
it (slicing, novelty/coverage) that was built alongside Q3 but not as rigorously verified -
see `HANDOFF.md`'s "Testing & verification" section for exactly what was and wasn't checked.
If your Q5 work means extending or rewriting this file, that's fine and expected, just
`git pull` immediately before starting so you're not diffing against something stale, and
mention it to Arya/in your commit message so there's no confusion about who changed what.

**Everything else is fair game and should be new files, not edits to the above**:
- `src/serving/` (currently empty) - Q4's serving/scale analysis goes here
- A real `design_note.md` for Q6 (a1's `../ass1/design_note.md` is a style/format reference,
  not something to copy from - a2's needs its own content)
- Something in `src/scripts/` for the reranker-based Codabench submission generator (a1's
  version only knows how to score with raw BM25)
- More `scripts/*.slurm` if you need your own large-scale runs on your own Ada account

## 5. Git conventions already in place - please match them

- **Commits are authored as the human team member, not the AI assistant.** Check `git log`:
  every commit so far is plain `Arya Mirani <email>`, no `Co-Authored-By` trailer, no mention
  of Claude/AI anywhere in commit metadata. This was an explicit instruction from Arya (AI use
  is disclosed instead through `AI_USAGE.md`, which is where the assignment's own policy
  actually asks for it - Q7.4 "AI usage log"). If your user wants the same for their own
  commits, don't add an AI attribution trailer/co-author line. This is your user's call to
  make for their own commits, not something to assume blindly - just flagging that it's the
  established pattern in this repo so you're not surprised by it or accidentally break
  consistency.
- **Commit messages read like a person wrote them** - lowercase, terse, occasionally a typo,
  explain *why* not just *what*. Look at recent `git log` output for the actual tone/style
  before writing your own.
- **`AI_USAGE.md` is shared** between both team members - it's one file logging both of your
  AI interactions. Add your own entries (chronological, following the existing format), don't
  overwrite or remove Arya's.
- Standard stuff: commit frequently with meaningful messages, never commit `data/`, `venv/`,
  `*.zip`, `*.pt`, `*.ckpt`, or `__pycache__/` (all already gitignored, but double-check
  `git status` before a broad `git add`), no force-pushes.

## 6. Before you start writing code

Read, in this order:
1. `A2.pdf` - what's actually required
2. `HANDOFF.md` - what's done, real results, every known gap/caveat/design decision, the
   Ada status
3. `README.md` - quickstart commands
4. Whatever part of `src/` is relevant to what you're building

Then pick up Q4, Q5, or Q6 (whichever your user wants to start with) as genuinely new work.
