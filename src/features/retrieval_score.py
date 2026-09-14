"""
adds the stage-1 bm25 retrieval score as a feature column on the candidate
tables - this is what makes it an actual two-stage retrieve-then-rank setup,
the reranker gets to see the lexical score alongside the behavioural ones
"""

import polars as pl

from src.models.fast_bm25 import FastBM25


def _build_article_dict(articles_df: pl.DataFrame, id_col: str, title_col: str, abstract_col: str):
    article_dict = {}
    for aid, title, abstract in articles_df.select([id_col, title_col, abstract_col]).iter_rows():
        text = f"{title or ''} {abstract or ''}"
        article_dict[aid] = text.lower().split()
    return article_dict


def _group_boundaries(keys: list) -> list:
    """
    candidate_df is always built impression-by-impression (see behavioural.py), so
    rows for the same impression are already contiguous - we don't need polars
    group_by at all, just plain python index runs. group_by()'s per-group frame
    slicing (gather_with_series / _select_rows_by_index) turned out to be the
    actual bottleneck here (profiled: ~1400 impressions/sec, which is ~2+ hours on
    ebnerd_large's 10.8M-row train split) - this avoids it entirely.
    """
    boundaries = []
    n = len(keys)
    i = 0
    while i < n:
        j = i + 1
        while j < n and keys[j] == keys[i]:
            j += 1
        boundaries.append((i, j))
        i = j
    return boundaries


def add_mind_bm25_scores(candidate_df: pl.DataFrame, interactions_df: pl.DataFrame, articles_df: pl.DataFrame) -> pl.DataFrame:
    article_dict = _build_article_dict(articles_df, "article_id", "title", "abstract")
    bm25 = FastBM25()
    bm25.fit(article_dict)

    history_by_impression = dict(zip(interactions_df.get_column("impression_id").to_list(), interactions_df.get_column("history").to_list()))

    impression_ids = candidate_df.get_column("impression_id").to_list()
    article_ids = candidate_df.get_column("article_id").to_list()
    scores = [0.0] * len(impression_ids)

    for start, end in _group_boundaries(impression_ids):
        history = history_by_impression.get(impression_ids[start])
        hist_ids = history.split() if history else []
        query_tokens = []
        for hid in hist_ids[-10:]:
            if hid in article_dict:
                query_tokens.extend(article_dict[hid])

        cand_ids = article_ids[start:end]
        scores[start:end] = bm25.score_candidates(query_tokens, cand_ids)

    return candidate_df.with_columns(pl.Series("bm25_score", scores, dtype=pl.Float64))


def add_ebnerd_bm25_scores(candidate_df: pl.DataFrame, history_df: pl.DataFrame, articles_df: pl.DataFrame) -> pl.DataFrame:
    sub_col = "abstract" if "abstract" in articles_df.columns else "subtitle"
    article_dict = _build_article_dict(articles_df, "article_id", "title", sub_col)
    bm25 = FastBM25()
    bm25.fit(article_dict)

    hist_by_user = {}
    for user_id, times, aids in history_df.select(["user_id", "impression_time_fixed", "article_id_fixed"]).iter_rows():
        hist_by_user[user_id] = (times or [], aids or [])

    impression_ids = candidate_df.get_column("impression_id").to_list()
    user_ids = candidate_df.get_column("user_id").to_list()
    impression_times = candidate_df.get_column("impression_time").to_list()
    article_ids = candidate_df.get_column("article_id").to_list()
    scores = [0.0] * len(impression_ids)

    for start, end in _group_boundaries(impression_ids):
        user_id = user_ids[start]
        imp_time = impression_times[start]
        times, aids = hist_by_user.get(user_id, ([], []))
        # same behaviour-window boundary as behavioural.py - only clicks strictly before this impression
        valid = sorted((t, a) for t, a in zip(times, aids) if t is not None and t < imp_time)
        hist_ids = [a for _, a in valid]

        query_tokens = []
        for hid in hist_ids[-10:]:
            if hid in article_dict:
                query_tokens.extend(article_dict[hid])

        cand_ids = article_ids[start:end]
        scores[start:end] = bm25.score_candidates(query_tokens, cand_ids)

    return candidate_df.with_columns(pl.Series("bm25_score", scores, dtype=pl.Float64))
