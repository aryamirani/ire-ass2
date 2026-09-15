"""
fits the stage-1 bm25 scorer once per dataset - behavioural.py calls straight
into FastBM25.score_candidates() per-impression while it's already building
the candidate rows, instead of this module doing a second full pass over the
candidate table afterward. this is what makes it an actual two-stage
retrieve-then-rank setup, the reranker gets to see the lexical score
alongside the behavioural ones.
"""

import polars as pl

from src.models.fast_bm25 import FastBM25


def _build_article_dict(articles_df: pl.DataFrame, id_col: str, title_col: str, abstract_col: str):
    article_dict = {}
    for aid, title, abstract in articles_df.select([id_col, title_col, abstract_col]).iter_rows():
        text = f"{title or ''} {abstract or ''}"
        article_dict[aid] = text.lower().split()
    return article_dict


def fit_mind_bm25(articles_df: pl.DataFrame):
    article_dict = _build_article_dict(articles_df, "article_id", "title", "abstract")
    bm25 = FastBM25()
    bm25.fit(article_dict)
    return bm25, article_dict


def fit_ebnerd_bm25(articles_df: pl.DataFrame):
    sub_col = "abstract" if "abstract" in articles_df.columns else "subtitle"
    article_dict = _build_article_dict(articles_df, "article_id", "title", sub_col)
    bm25 = FastBM25()
    bm25.fit(article_dict)
    return bm25, article_dict
