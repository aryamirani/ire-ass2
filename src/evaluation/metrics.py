import numpy as np
from sklearn.metrics import roc_auc_score, ndcg_score
from typing import List, Dict, Tuple

def mrr_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """
    Calculate Mean Reciprocal Rank (MRR).
    y_true: binary array of clicks (1 if clicked, 0 otherwise)
    y_score: predicted scores/probabilities
    """
    order = np.argsort(y_score)[::-1]
    y_true_sorted = y_true[order]
    
    # Find the rank of the first relevant item
    for i, rel in enumerate(y_true_sorted):
        if rel == 1:
            return 1.0 / (i + 1)
    return 0.0

def evaluate_ranking(y_true: np.ndarray, y_score: np.ndarray) -> Dict[str, float]:
    """
    Computes standard ranking metrics for a single impression/user.
    """
    # If all 0 or all 1, AUC is not defined
    if len(np.unique(y_true)) > 1:
        auc = roc_auc_score(y_true, y_score)
    else:
        auc = 0.5
        
    mrr = mrr_score(y_true, y_score)
    
    # ndcg requires 2D array
    y_true_2d = np.asarray([y_true])
    y_score_2d = np.asarray([y_score])
    
    ndcg_5 = ndcg_score(y_true_2d, y_score_2d, k=5)
    ndcg_10 = ndcg_score(y_true_2d, y_score_2d, k=10)
    
    return {
        "AUC": auc,
        "MRR": mrr,
        "nDCG@5": ndcg_5,
        "nDCG@10": ndcg_10
    }

def calculate_diversity(recommended_embeddings: List[np.ndarray]) -> float:
    """
    Intra-list diversity based on pairwise cosine distance of embeddings.
    """
    if len(recommended_embeddings) < 2:
        return 0.0
        
    vecs = np.vstack(recommended_embeddings)
    # Cosine similarity matrix
    sim_matrix = np.dot(vecs, vecs.T)
    # Convert similarity to distance (1 - sim)
    dist_matrix = 1.0 - sim_matrix
    
    # Upper triangle excluding diagonal
    iu = np.triu_indices(len(vecs), k=1)
    avg_diversity = np.mean(dist_matrix[iu])
    return avg_diversity

def bootstrap_confidence_intervals(metric_values: List[float], num_samples=1000, ci=95) -> Tuple[float, float, float]:
    """
    Calculates the mean and the bootstrap confidence interval.
    Returns (mean, lower_bound, upper_bound)
    """
    values = np.array(metric_values)
    means = []

    for _ in range(num_samples):
        # Sample with replacement
        sample = np.random.choice(values, size=len(values), replace=True)
        means.append(np.mean(sample))

    p_lower = (100 - ci) / 2.0
    p_upper = 100 - p_lower

    lower_bound = np.percentile(means, p_lower)
    upper_bound = np.percentile(means, p_upper)

    return np.mean(values), lower_bound, upper_bound


def paired_bootstrap_ci(values_a: List[float], values_b: List[float], num_samples=1000, ci=95) -> Tuple[float, float, float]:
    """
    Paired bootstrap CI for (b - a), i.e. improved vs baseline on the same impressions.
    Resamples impression indices (not the two arrays independently) so the pairing survives.
    Returns (mean_diff, lower_bound, upper_bound). A gain is significant if lower_bound > 0.
    """
    a = np.array(values_a)
    b = np.array(values_b)
    assert len(a) == len(b), "paired arrays must be same length / same impressions"

    n = len(a)
    diffs = b - a
    resampled_means = []
    for _ in range(num_samples):
        idx = np.random.choice(n, size=n, replace=True)
        resampled_means.append(np.mean(diffs[idx]))

    p_lower = (100 - ci) / 2.0
    p_upper = 100 - p_lower
    lower_bound = np.percentile(resampled_means, p_lower)
    upper_bound = np.percentile(resampled_means, p_upper)

    return np.mean(diffs), lower_bound, upper_bound


def novelty_score(recommended_ids: List[str], popularity: Dict[str, int], total_interactions: int, catalog_size: int = 1) -> float:
    """
    Self-information novelty: -log2(p(item)), averaged over the recommended list.
    Higher = recommending less popular (more novel) items. popularity is a raw click/impression count map.
    """
    if not recommended_ids or total_interactions <= 0:
        return 0.0

    scores = []
    for aid in recommended_ids:
        count = popularity.get(aid, 0)
        p = (count + 1) / (total_interactions + catalog_size)  # laplace smoothing for unseen articles
        scores.append(-np.log2(p))

    return float(np.mean(scores))


def category_diversity(categories: List[str]) -> float:
    """
    Intra-list diversity proxy using article category instead of dense embeddings
    (we don't keep BERT/word2vec vectors in the processed feature store for a2,
    so this trades some resolution for not having to reload multi-hundred-MB
    embedding artifacts just for one beyond-accuracy metric). Fraction of
    pairs in the list with differing categories.
    """
    cats = [c for c in categories if c is not None]
    if len(cats) < 2:
        return 0.0
    n = len(cats)
    diff_pairs = 0
    total_pairs = 0
    for i in range(n):
        for j in range(i + 1, n):
            total_pairs += 1
            if cats[i] != cats[j]:
                diff_pairs += 1
    return diff_pairs / total_pairs if total_pairs else 0.0


def catalog_coverage(all_recommended_ids: List[str], total_catalog_size: int) -> float:
    """
    Fraction of the article catalog that shows up at least once across all served recommendations.
    """
    if total_catalog_size <= 0:
        return 0.0
    return len(set(all_recommended_ids)) / total_catalog_size
