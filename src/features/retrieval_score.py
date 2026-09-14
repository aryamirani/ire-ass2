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


def add_mind_bm25_scores(candidate_df: pl.DataFrame, interactions_df: pl.DataFrame, articles_df: pl.DataFrame) -> pl.DataFrame:
    article_dict = _build_article_dict(articles_df, "article_id", "title", "abstract")
    bm25 = FastBM25()
    bm25.fit(article_dict)

    history_by_impression = dict(zip(interactions_df.get_column("impression_id").to_list(), interactions_df.get_column("history").to_list()))

    scores = []
    for impression_id, group in candidate_df.group_by("impression_id", maintain_order=True):
        impression_id = impression_id[0] if isinstance(impression_id, tuple) else impression_id
        history = history_by_impression.get(impression_id)
        hist_ids = history.split() if history else []
        query_tokens = []
        for hid in hist_ids[-10:]:
            if hid in article_dict:
                query_tokens.extend(article_dict[hid])

        cand_ids = group.get_column("article_id").to_list()
        scores.extend(bm25.score_candidates(query_tokens, cand_ids))

    return candidate_df.with_columns(pl.Series("bm25_score", scores, dtype=pl.Float64))


def add_ebnerd_bm25_scores(candidate_df: pl.DataFrame, history_df: pl.DataFrame, articles_df: pl.DataFrame) -> pl.DataFrame:
    sub_col = "abstract" if "abstract" in articles_df.columns else "subtitle"
    article_dict = _build_article_dict(articles_df, "article_id", "title", sub_col)
    bm25 = FastBM25()
    bm25.fit(article_dict)

    hist_by_user = {}
    for user_id, times, aids in history_df.select(["user_id", "impression_time_fixed", "article_id_fixed"]).iter_rows():
        hist_by_user[user_id] = (times or [], aids or [])

    scores = []
    for (impression_id, user_id), group in candidate_df.group_by(["impression_id", "user_id"], maintain_order=True):
        imp_time = group.get_column("impression_time")[0]
        times, aids = hist_by_user.get(user_id, ([], []))
        # same behaviour-window boundary as behavioural.py - only clicks strictly before this impression
        valid = sorted((t, a) for t, a in zip(times, aids) if t is not None and t < imp_time)
        hist_ids = [a for _, a in valid]

        query_tokens = []
        for hid in hist_ids[-10:]:
            if hid in article_dict:
                query_tokens.extend(article_dict[hid])

        cand_ids = group.get_column("article_id").to_list()
        scores.extend(bm25.score_candidates(query_tokens, cand_ids))

    return candidate_df.with_columns(pl.Series("bm25_score", scores, dtype=pl.Float64))
