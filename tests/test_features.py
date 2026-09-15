import tempfile
from datetime import datetime
from pathlib import Path

import polars as pl
import pytest

from src.features.behavioural import build_ebnerd_candidate_table, build_mind_candidate_table
from src.features.retrieval_score import fit_ebnerd_bm25, fit_mind_bm25


def test_ebnerd_no_future_click_leakage():
    """
    Q9 anti-gaming: for every candidate row, the recency-weighted history match must
    only have used history entries strictly before that impression's own time. we
    can't check this from the output alone (the weight is a scalar), so this rebuilds
    a small synthetic case where a "future" history entry exists and asserts it's
    excluded from n_hist / the recency weighting - which is the actual leakage vector
    since ebnerd's history table isn't naturally causal per-impression.
    """
    articles_df = pl.DataFrame({
        "article_id": [1, 2, 3],
        "title": ["a", "b", "c"],
        "abstract": ["", "", ""],
        "category_str": ["sport", "sport", "news"],
        "published_time": [None, None, None],
    })

    # user has one click BEFORE the impression and one click AFTER it (in the future)
    history_df = pl.DataFrame({
        "user_id": [10],
        "impression_time_fixed": [[datetime(2023, 1, 1), datetime(2023, 6, 1)]],
        "article_id_fixed": [[1, 2]],
        "read_time_fixed": [[20.0, 20.0]],
        "scroll_percentage_fixed": [[80.0, 80.0]],
    })

    interactions_df = pl.DataFrame({
        "impression_id": [100],
        "user_id": [10],
        "impression_time": [datetime(2023, 3, 1)],  # between the two history clicks
        "article_ids_inview": [[3]],
        "article_ids_clicked": [[3]],
        "session_id": [1],
    })

    popularity = {3: 1}
    bm25, article_dict = fit_ebnerd_bm25(articles_df)

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp) / "parts"
        build_ebnerd_candidate_table(interactions_df, history_df, articles_df, popularity, bm25, article_dict, out_dir)
        table = pl.read_parquet(out_dir / "*.parquet")

    # only the january click (article 1) happened before the impression - the june
    # click (article 2) is in the future relative to impression_time and must be
    # invisible to the feature builder
    assert table["click_count_history"][0] == 1


def test_mind_history_is_used_as_is():
    """
    mind's `history` column is already causal by construction (it ships with each
    impression row from the raw dataset), so click_count_history should just equal
    the number of space-separated ids in it - no extra filtering needed/possible here.
    """
    articles_df = pl.DataFrame({
        "article_id": ["N1", "N2"],
        "category": ["sport", "news"],
        "title": ["headline one", "headline two"],
        "abstract": ["", ""],
    })
    df = pl.DataFrame({
        "impression_id": [1],
        "user_id": ["U1"],
        "time": [datetime(2019, 1, 1)],
        "history": ["N1 N2"],
        "impressions": ["N1-0 N2-1"],
    })
    bm25, article_dict = fit_mind_bm25(articles_df)

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp) / "parts"
        build_mind_candidate_table(df, articles_df, popularity={}, first_seen={}, bm25=bm25, article_dict=article_dict, out_dir=out_dir)
        table = pl.read_parquet(out_dir / "*.parquet")

    assert table["click_count_history"][0] == 2
    assert set(table["article_id"].to_list()) == {"N1", "N2"}


def test_position_in_impression_is_flagged_serving_unsafe():
    """
    Q9: position_in_impression must never be treated as a legitimate serving-time
    feature - it's only knowable after the candidate list has already been ordered.
    this just guards against someone quietly moving it into the "safe" feature lists
    in src/models/reranker.py.
    """
    from src.models.reranker import ARTICLE_FEATURES, BEHAVIOURAL_FEATURES_EBNERD, BEHAVIOURAL_FEATURES_MIND, RETRIEVAL_FEATURES

    safe_features = set(RETRIEVAL_FEATURES + ARTICLE_FEATURES + BEHAVIOURAL_FEATURES_MIND + BEHAVIOURAL_FEATURES_EBNERD)
    assert "position_in_impression" not in safe_features


if __name__ == "__main__":
    pytest.main(["-v", __file__])
