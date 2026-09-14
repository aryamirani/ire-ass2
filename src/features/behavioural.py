"""
Q1: click-history & session feature engineering for the re-ranker.

Builds a per-(impression, candidate) feature table with:
  - click-history features (count, recency-weighted category match)
  - article features (popularity, freshness, category match)
  - session features (prior impressions in same session)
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
"""

import math
from collections import defaultdict
from typing import Dict, Iterable, List, Tuple

import numpy as np
import polars as pl

MIND_HALF_LIFE_POSITIONS = 10.0   # decay half-life in "clicks back" (no timestamps in MIND history)
EBNERD_HALF_LIFE_HOURS = 24.0     # decay half-life in hours (EB-NeRD history has real timestamps)

# how many impressions' worth of python dicts to accumulate before flushing into a
# compact polars DataFrame and starting a fresh list. without this, a single giant
# python list of row-dicts for something like ebnerd_large's 10.8M-impression train
# split (~120M candidate rows) would plausibly need 60-100+ GB of transient memory
# just holding dict objects, before conversion even starts - this bounds that to one
# chunk at a time. the final table is unaffected, this is purely a memory fix.
CHUNK_IMPRESSIONS = 50_000


def _decay_weight(distance: float, half_life: float) -> float:
    if distance < 0:
        return 0.0
    return 0.5 ** (distance / half_life)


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
) -> pl.DataFrame:
    cat_map = dict(zip(articles_df.get_column("article_id").to_list(), articles_df.get_column("category").to_list()))

    chunks = []
    rows = []
    impressions_in_chunk = 0
    for impression_id, user_id, imp_time, history, impressions in df.select(
        ["impression_id", "user_id", "time", "history", "impressions"]
    ).iter_rows():
        if not impressions:
            continue

        hist_ids = history.split() if history else []
        n_hist = len(hist_ids)
        # hist_ids is chronological oldest->newest per MIND's own format
        hist_categories = [cat_map.get(h) for h in hist_ids]

        for pos, tok in enumerate(impressions.split()):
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

            rows.append({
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
                "position_in_impression": pos,
            })

        impressions_in_chunk += 1
        if impressions_in_chunk >= CHUNK_IMPRESSIONS:
            chunks.append(pl.DataFrame(rows))
            rows = []
            impressions_in_chunk = 0

    if rows or not chunks:
        chunks.append(pl.DataFrame(rows))
    return pl.concat(chunks)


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
) -> pl.DataFrame:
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

    chunks = []
    rows = []
    impressions_in_chunk = 0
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

            rows.append({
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
                "position_in_impression": pos,
            })

        impressions_in_chunk += 1
        if impressions_in_chunk >= CHUNK_IMPRESSIONS:
            chunks.append(pl.DataFrame(rows))
            rows = []
            impressions_in_chunk = 0

    if rows or not chunks:
        chunks.append(pl.DataFrame(rows))
    return pl.concat(chunks)
