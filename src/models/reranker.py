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

from dataclasses import dataclass
from typing import Dict, List, Optional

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


@dataclass
class TrainingData:
    feature_arrays: Dict[str, np.ndarray]
    y: np.ndarray
    groups: np.ndarray


def prepare_training_data(train_df: pl.DataFrame, all_feature_cols: List[str]) -> TrainingData:
    """
    does the select+cast+group-count ONCE for every feature column any variant will
    ever need, instead of once PER VARIANT (the old design called this 3x - minimal/
    full/with_position - each doing its own full select+sort+cast over the whole train
    table). at ebnerd_large's scale (120M rows, train_df itself already ~15GB in
    memory) that 3x repetition of a full-column-subset materialization was almost
    certainly what pushed a 31GB job over the edge during training, not the earlier
    steps. now it's built once here and train_reranker() just slices the columns it
    needs out of already-prepared, already-float32 arrays - cheap numpy indexing, no
    new polars select/sort/cast.

    assumes train_df is already contiguous by impression_id (true by construction -
    the streaming builder in behavioural.py writes rows impression-by-impression, and
    the parts-merge in build_features.py preserves that order) rather than re-sorting,
    which was another full-table copy for no reason since it's never actually out of
    order.
    """
    needed = train_df.select(["impression_id", "label"] + all_feature_cols)
    needed = needed.with_columns([pl.col(c).cast(pl.Float32).fill_null(0.0) for c in all_feature_cols])

    y = needed.get_column("label").to_numpy()
    impression_ids = needed.get_column("impression_id").to_list()
    feature_arrays = {c: needed.get_column(c).to_numpy() for c in all_feature_cols}
    del needed

    groups = []
    n = len(impression_ids)
    i = 0
    while i < n:
        j = i + 1
        while j < n and impression_ids[j] == impression_ids[i]:
            j += 1
        groups.append(j - i)
        i = j

    return TrainingData(feature_arrays=feature_arrays, y=y, groups=np.array(groups))


def train_reranker(data: TrainingData, feature_cols: List[str], num_boost_round: int = 150, params: Optional[dict] = None) -> lgb.Booster:
    X = np.column_stack([data.feature_arrays[c] for c in feature_cols])
    train_set = lgb.Dataset(X, label=data.y, group=data.groups)
    p = dict(DEFAULT_PARAMS)
    if params:
        p.update(params)
    return lgb.train(p, train_set, num_boost_round=num_boost_round)


def score_candidates(model: lgb.Booster, df: pl.DataFrame, feature_cols: List[str]) -> np.ndarray:
    needed = df.select(feature_cols).with_columns([pl.col(c).cast(pl.Float32).fill_null(0.0) for c in feature_cols])
    X = needed.to_numpy().astype(np.float32, copy=False)
    return model.predict(X)
