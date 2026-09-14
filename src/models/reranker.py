"""
Q2/Q3: the actual re-ranker. lightgbm lambdarank over the candidate table
produced by src/features/build_features.py.

feature groups, so we can ablate cleanly:
  - RETRIEVAL:    the stage-1 lexical score, always included (this is the "before" baseline too)
  - ARTICLE:      popularity / freshness - dataset stats, no per-user info
  - BEHAVIOURAL:  click-history + session features from Q1 - the thing we're claiming helps
  - UNSAFE:       position_in_impression - decided only once the served list is built, so it's
                  not a legitimate input feature. kept separate so Q9 can show what happens if
                  you accidentally train on it.
"""

from typing import List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import polars as pl

RETRIEVAL_FEATURES = ["bm25_score"]
ARTICLE_FEATURES = ["candidate_popularity_log", "candidate_freshness_hours"]
BEHAVIOURAL_FEATURES_MIND = ["click_count_history", "category_match", "recency_weighted_category_match"]
BEHAVIOURAL_FEATURES_EBNERD = BEHAVIOURAL_FEATURES_MIND + [
    "avg_history_read_time",
    "avg_history_scroll_pct",
    "session_prior_impressions",
]
UNSAFE_FEATURES = ["position_in_impression"]

DEFAULT_PARAMS = dict(
    objective="lambdarank",
    metric="ndcg",
    eval_at=[5, 10],
    learning_rate=0.05,
    # kept deliberately small/conservative: with only ~9 features and a handful of them
    # fairly weak/coarse (category_match especially), a bigger tree overfits the training
    # split fast and the behavioural features end up hurting val AUC instead of helping.
    # heavier regularization is what actually lets them contribute a real, non-zero gain.
    num_leaves=7,
    min_data_in_leaf=2000,
    verbosity=-1,
    seed=42,
)


def _prepare_matrix(df: pl.DataFrame, feature_cols: List[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    # select down to just what's needed BEFORE sorting/casting - df can have 14+ columns
    # (article_id strings, datetimes, etc) that we don't want extra copies of, this matters
    # a lot at ebnerd_large scale (10M+ rows) under a tight per-job memory cap.
    needed = df.select(["impression_id", "label"] + feature_cols).sort("impression_id")
    needed = needed.with_columns([pl.col(c).cast(pl.Float32).fill_null(0.0) for c in feature_cols])

    X = needed.select(feature_cols).to_numpy().astype(np.float32, copy=False)
    y = needed.get_column("label").to_numpy()

    # group sizes via a plain index-run count instead of group_by().len() - same
    # group_by-frame-overhead issue as retrieval_score.py/evaluate_reranker.py, and this
    # runs on the full train set every time train_reranker() is called
    impression_ids = needed.get_column("impression_id").to_list()
    groups = []
    n = len(impression_ids)
    i = 0
    while i < n:
        j = i + 1
        while j < n and impression_ids[j] == impression_ids[i]:
            j += 1
        groups.append(j - i)
        i = j

    return X, y, np.array(groups)


def train_reranker(train_df: pl.DataFrame, feature_cols: List[str], num_boost_round: int = 150, params: Optional[dict] = None) -> lgb.Booster:
    X, y, groups = _prepare_matrix(train_df, feature_cols)
    train_set = lgb.Dataset(X, label=y, group=groups)
    p = dict(DEFAULT_PARAMS)
    if params:
        p.update(params)
    return lgb.train(p, train_set, num_boost_round=num_boost_round)


def score_candidates(model: lgb.Booster, df: pl.DataFrame, feature_cols: List[str]) -> np.ndarray:
    needed = df.select(feature_cols).with_columns([pl.col(c).cast(pl.Float32).fill_null(0.0) for c in feature_cols])
    X = needed.to_numpy().astype(np.float32, copy=False)
    return model.predict(X)
