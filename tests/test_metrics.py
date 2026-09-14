import numpy as np
import pytest

from src.evaluation.metrics import (
    bootstrap_confidence_intervals,
    calculate_diversity,
    category_diversity,
    catalog_coverage,
    evaluate_ranking,
    mrr_score,
    novelty_score,
    paired_bootstrap_ci,
)


def test_ranking_metrics():
    y_true = np.array([1, 0, 0, 1, 0])
    y_score_perfect = np.array([0.9, 0.2, 0.1, 0.8, 0.05])
    metrics = evaluate_ranking(y_true, y_score_perfect)
    assert metrics["AUC"] == 1.0
    assert metrics["MRR"] == 1.0
    assert metrics["nDCG@5"] == 1.0
    assert metrics["nDCG@10"] == 1.0

    y_score_worst = np.array([0.1, 0.9, 0.8, 0.2, 0.7])
    worst_mrr = mrr_score(y_true, y_score_worst)
    assert worst_mrr == 0.25  # first relevant item lands at rank 4


def test_diversity_metric():
    vec1 = np.array([1.0, 0.0])
    vec2 = np.array([0.0, 1.0])
    assert np.isclose(calculate_diversity([vec1, vec2]), 1.0)
    assert np.isclose(calculate_diversity([vec1, vec1]), 0.0)


def test_category_diversity():
    # all different categories -> every pair counts as diverse
    assert category_diversity(["sport", "news", "finance"]) == 1.0
    # all the same category -> no diversity
    assert category_diversity(["sport", "sport", "sport"]) == 0.0
    # 2 out of 3 pairs differ: (sport,sport) same, (sport,news) diff, (sport,news) diff
    assert np.isclose(category_diversity(["sport", "sport", "news"]), 2 / 3)
    assert category_diversity([]) == 0.0
    assert category_diversity(["sport"]) == 0.0


def test_bootstrap_confidence_intervals():
    values = [0.5, 0.6, 0.7, 0.8, 0.9]
    mean, lower, upper = bootstrap_confidence_intervals(values, num_samples=200, ci=95)
    assert lower <= mean <= upper
    assert np.isclose(mean, np.mean(values))


def test_paired_bootstrap_ci_detects_a_real_gain():
    """b is always exactly 0.1 higher than a on every impression - the paired CI on
    (b - a) should land tightly around +0.1 and clearly exclude zero."""
    rng = np.random.default_rng(42)
    a = rng.uniform(0.3, 0.7, size=200).tolist()
    b = [x + 0.1 for x in a]
    diff, lo, hi = paired_bootstrap_ci(a, b, num_samples=500)
    assert np.isclose(diff, 0.1, atol=1e-9)
    assert lo > 0  # excludes zero


def test_paired_bootstrap_ci_no_difference():
    """identical arrays -> the gain must be exactly zero, CI collapses to a point at 0."""
    values = [0.4, 0.5, 0.6, 0.55, 0.45]
    diff, lo, hi = paired_bootstrap_ci(values, values, num_samples=200)
    assert diff == 0.0
    assert lo == 0.0 and hi == 0.0


def test_novelty_score_prefers_unpopular_items():
    popularity = {"A": 1000, "B": 1}
    total = 1001
    novelty_popular = novelty_score(["A"], popularity, total)
    novelty_rare = novelty_score(["B"], popularity, total)
    assert novelty_rare > novelty_popular  # rarer item = more novel = higher score


def test_catalog_coverage():
    assert catalog_coverage(["A", "B", "A"], total_catalog_size=10) == 0.2
    assert catalog_coverage([], total_catalog_size=10) == 0.0


if __name__ == "__main__":
    pytest.main(["-v", __file__])
