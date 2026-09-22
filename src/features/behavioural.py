"""
Q1: click-history & session feature engineering for the re-ranker.

Builds a per-(impression, candidate) feature table with:
  - click-history features (count, recency-weighted category match)
  - article features (popularity, freshness, category match)
  - session features (prior impressions in same session)
  - the stage-1 bm25 retrieval score (Q2) - computed inline per impression,
    reusing the same bm25 index fit once per dataset (see retrieval_score.py)
  - a `position_in_impression` field that is explicitly flagged as NOT
    available at serving time before ranking happens (see Q9 ablation)

Behaviour-window boundary: every feature here is computed only from data that
strictly precedes the impression being scored. For EB-NeRD we filter the
user's fixed history array on `impression_time_fixed < impression_time` per
row (the history table isn't naturally causal there, so this has to be done
explicitly). For MIND, the `history` column that ships with each impression
row is already causal by construction (it comes from the raw dataset
itself), so no extra filtering is needed. Popularity is always computed from
the train split only, and applied unchanged to val/test.

Streaming to disk: both builders write directly to `out_dir/part-NNNNN.parquet`
in chunks rather than returning one big in-memory table. An earlier version
accumulated chunks in a python list and did `pl.concat()` at the end - that
still needed enough memory to hold the ENTIRE final table at once (peak
memory scaled with total rows processed, chunk size only bounded the
per-chunk dict->DataFrame conversion). Confirmed on Ada: ebnerd_large's train
split alone climbed to 28GB/31GB before finishing. Writing straight to disk
per chunk bounds memory to one chunk regardless of dataset size - the caller
merges the parts afterward with `pl.scan_parquet(out_dir/"*.parquet").sink_parquet(...)`,
which streams too.
"""

import gc
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict

import numpy as np
import polars as pl

MIND_HALF_LIFE_POSITIONS = 10.0   # decay half-life in "clicks back" (no timestamps in MIND history)
EBNERD_HALF_LIFE_HOURS = 24.0     # decay half-life in hours (EB-NeRD history has real timestamps)

CHUNK_IMPRESSIONS = 20_000  # smaller than before so malloc_trim() runs more often too


def _decay_weight(distance: float, half_life: float) -> float:
    if distance < 0:
        return 0.0
    return 0.5 ** (distance / half_life)


def _malloc_trim():
    """
    force glibc to actually hand freed memory back to the OS. without this, RSS climbs
    more or less monotonically for the whole run even though _ChunkWriter never holds
    more than one chunk's worth of live python objects - confirmed on ada (climbed from
    10.7GB to 26.5GB in 11 minutes while only 5.5% through ebnerd_large's train split,
    with parts files confirming chunks WERE being flushed/cleared correctly the whole
    time). this is glibc malloc arena fragmentation from freeing tens of millions of
    small dicts in a tight loop - glibc doesn't return freed memory to the OS by
    default under that allocation pattern, python's own gc has no control over that
    (gc reclaims cyclic garbage, it doesn't tell malloc to munmap arenas). macOS's
    allocator doesn't exhibit this anywhere near as badly, which is why this was
    invisible in all the local testing - only showed up at ebnerd_large's actual scale
    on linux. no-op on non-linux (import guarded).
    """
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


class _ChunkWriter:
    """accumulates row-dicts and flushes to out_dir/part-NNNNN.parquet every
    CHUNK_IMPRESSIONS impressions - never holds more than one chunk at a time."""

    def __init__(self, out_dir: Path):
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.rows = []
        self.impressions_in_chunk = 0
        self.chunk_idx = 0
        self.total_rows = 0

    def add_impression_rows(self, rows):
        self.rows.extend(rows)
        self.impressions_in_chunk += 1
        if self.impressions_in_chunk >= CHUNK_IMPRESSIONS:
            self.flush()

    def flush(self):
        if not self.rows:
            return
        # infer_schema_length=None scans every row in the chunk before picking
        # column types. the default (partial) sample can guess a column as
        # Null if its first rows happen to all be None (e.g.
        # candidate_freshness_hours for candidates absent from first_seen),
        # then crash on a later real float - this only surfaced against the
        # real MINDlarge_test data, which has many more candidates absent
        # from train's first_seen than any previously-used split did.
        chunk_df = pl.DataFrame(self.rows, infer_schema_length=None)
        chunk_df.write_parquet(self.out_dir / f"part-{self.chunk_idx:05d}.parquet")
        self.total_rows += chunk_df.height
        self.chunk_idx += 1
        self.rows = []
        self.impressions_in_chunk = 0
        del chunk_df
        gc.collect()
        _malloc_trim()


# ---------------------------------------------------------------------------
# MIND
# ---------------------------------------------------------------------------

def compute_mind_popularity(train_df: pl.DataFrame) -> Dict[str, int]:
    """click counts per article_id, train split only."""
    counts: Dict[str, int] = defaultdict(int)
    for imps in train_df.get_column("impressions").to_list():
        if not imps:
            continue
        for tok in imps.split():
            aid, label = tok.rsplit("-", 1)
            if label == "1":
                counts[aid] += 1
    return dict(counts)


def compute_mind_first_seen(train_df: pl.DataFrame):
    """proxy publish time - MIND doesn't ship one, so we use first appearance in train logs."""
    first_seen = {}
    for t, imps in train_df.select(["time", "impressions"]).iter_rows():
        if not imps:
            continue
        for tok in imps.split():
            aid, _ = tok.rsplit("-", 1)
            prev = first_seen.get(aid)
            if prev is None or t < prev:
                first_seen[aid] = t
    return first_seen


def build_mind_candidate_table(
    df: pl.DataFrame,
    articles_df: pl.DataFrame,
    popularity: Dict[str, int],
    first_seen: Dict,
    bm25,
    article_dict: Dict,
    out_dir: Path,
) -> int:
    """streams the feature-engineered, bm25-scored candidate table to
    out_dir/part-*.parquet. returns total candidate row count written."""
    cat_map = dict(zip(articles_df.get_column("article_id").to_list(), articles_df.get_column("category").to_list()))
    writer = _ChunkWriter(out_dir)

    for impression_id, user_id, imp_time, history, impressions in df.select(
        ["impression_id", "user_id", "time", "history", "impressions"]
    ).iter_rows():
        if not impressions:
            continue

        hist_ids = history.split() if history else []
        n_hist = len(hist_ids)
        # hist_ids is chronological oldest->newest per MIND's own format
        hist_categories = [cat_map.get(h) for h in hist_ids]

        cand_tokens = impressions.split()
        cand_ids = [tok.rsplit("-", 1)[0] for tok in cand_tokens]

        query_tokens = []
        for hid in hist_ids[-10:]:
            if hid in article_dict:
                query_tokens.extend(article_dict[hid])
        bm25_scores = bm25.score_candidates(query_tokens, cand_ids)

        impression_rows = []
        for pos, tok in enumerate(cand_tokens):
            aid, label = tok.rsplit("-", 1)
            label = int(label)
            cand_cat = cat_map.get(aid)

            recency_weighted_cat_match = 0.0
            for i, h_cat in enumerate(hist_categories):
                if h_cat is not None and h_cat == cand_cat:
                    distance = n_hist - i  # 1 = most recent click
                    recency_weighted_cat_match += _decay_weight(distance, MIND_HALF_LIFE_POSITIONS)

            pub_proxy = first_seen.get(aid)
            freshness_hours = (imp_time - pub_proxy).total_seconds() / 3600.0 if pub_proxy is not None else None
            pop = popularity.get(aid, 0)

            impression_rows.append({
                "impression_id": impression_id,
                "user_id": user_id,
                "article_id": aid,
                "impression_time": imp_time,
                "label": label,
                "click_count_history": n_hist,
                "category_match": 1 if (cand_cat is not None and cand_cat in hist_categories) else 0,
                "recency_weighted_category_match": recency_weighted_cat_match,
                "candidate_popularity": pop,
                "candidate_popularity_log": math.log1p(pop),
                "candidate_freshness_hours": freshness_hours,
                "bm25_score": bm25_scores[pos],
                "position_in_impression": pos,
            })

        writer.add_impression_rows(impression_rows)

    writer.flush()
    return writer.total_rows


# ---------------------------------------------------------------------------
# EB-NeRD
# ---------------------------------------------------------------------------

def compute_ebnerd_popularity(train_df: pl.DataFrame) -> Dict[int, int]:
    counts: Dict[int, int] = defaultdict(int)
    for clicked in train_df.get_column("article_ids_clicked").to_list():
        if not clicked:
            continue
        for aid in clicked:
            counts[aid] += 1
    return dict(counts)


def build_ebnerd_candidate_table(
    df: pl.DataFrame,
    history_df: pl.DataFrame,
    articles_df: pl.DataFrame,
    popularity: Dict[int, int],
    bm25,
    article_dict: Dict,
    out_dir: Path,
) -> int:
    """streams the feature-engineered, bm25-scored candidate table to
    out_dir/part-*.parquet. returns total candidate row count written."""
    cat_map = dict(zip(articles_df.get_column("article_id").to_list(), articles_df.get_column("category_str").to_list()))
    pub_map = dict(zip(articles_df.get_column("article_id").to_list(), articles_df.get_column("published_time").to_list()))

    hist_map = {}
    for user_id, times, aids, read_times, scrolls in history_df.select(
        ["user_id", "impression_time_fixed", "article_id_fixed", "read_time_fixed", "scroll_percentage_fixed"]
    ).iter_rows():
        hist_map[user_id] = (times or [], aids or [], read_times or [], scrolls or [])

    # session ordering: how many prior impressions this session has already served, computed
    # purely from timestamps within this split (no cross-split leakage possible since splits
    # are already temporally disjoint)
    df = df.sort("impression_time")
    session_seen: Dict[int, int] = defaultdict(int)

    writer = _ChunkWriter(out_dir)

    for impression_id, user_id, imp_time, inview, clicked, session_id in df.select(
        ["impression_id", "user_id", "impression_time", "article_ids_inview", "article_ids_clicked", "session_id"]
    ).iter_rows():
        if not inview:
            continue
        clicked_set = set(clicked or [])

        times, aids, read_times, scrolls = hist_map.get(user_id, ([], [], [], []))
        # STRICT BEHAVIOUR-WINDOW BOUNDARY: drop any history entry not strictly before this impression
        valid_idx = [i for i, t in enumerate(times) if t is not None and t < imp_time]
        valid_idx.sort(key=lambda i: times[i])  # oldest -> newest

        n_hist = len(valid_idx)
        hist_categories = [cat_map.get(aids[i]) for i in valid_idx]
        hist_read_times = [read_times[i] for i in valid_idx if read_times[i] is not None]
        hist_scrolls = [scrolls[i] for i in valid_idx if scrolls[i] is not None]
        avg_hist_read_time = float(np.mean(hist_read_times)) if hist_read_times else 0.0
        avg_hist_scroll_pct = float(np.mean(hist_scrolls)) if hist_scrolls else 0.0

        session_prior_count = session_seen[session_id]
        session_seen[session_id] += 1

        # bm25 query from the same causal, time-ordered history used for the category
        # features above - no separate re-derivation needed (the old add_ebnerd_bm25_scores
        # rebuilt this from scratch in a second pass, which was redundant work on top of
        # being a separate OOM risk)
        hist_ids_ordered = [aids[i] for i in valid_idx]
        query_tokens = []
        for hid in hist_ids_ordered[-10:]:
            if hid in article_dict:
                query_tokens.extend(article_dict[hid])
        cand_ids = list(inview)
        bm25_scores = bm25.score_candidates(query_tokens, cand_ids)

        impression_rows = []
        for pos, aid in enumerate(inview):
            label = 1 if aid in clicked_set else 0
            cand_cat = cat_map.get(aid)

            recency_weighted_cat_match = 0.0
            for i, h_cat in zip(valid_idx, hist_categories):
                if h_cat is not None and h_cat == cand_cat:
                    elapsed_hours = (imp_time - times[i]).total_seconds() / 3600.0
                    recency_weighted_cat_match += _decay_weight(elapsed_hours, EBNERD_HALF_LIFE_HOURS)

            pub_time = pub_map.get(aid)
            freshness_hours = (imp_time - pub_time).total_seconds() / 3600.0 if pub_time is not None else None
            pop = popularity.get(aid, 0)

            impression_rows.append({
                "impression_id": impression_id,
                "user_id": user_id,
                "article_id": aid,
                "impression_time": imp_time,
                "label": label,
                "click_count_history": n_hist,
                "category_match": 1 if (cand_cat is not None and cand_cat in hist_categories) else 0,
                "recency_weighted_category_match": recency_weighted_cat_match,
                "candidate_popularity": pop,
                "candidate_popularity_log": math.log1p(pop),
                "candidate_freshness_hours": freshness_hours,
                "avg_history_read_time": avg_hist_read_time,
                "avg_history_scroll_pct": avg_hist_scroll_pct,
                "session_prior_impressions": session_prior_count,
                "bm25_score": bm25_scores[pos],
                "position_in_impression": pos,
            })

        writer.add_impression_rows(impression_rows)

    writer.flush()
    return writer.total_rows
