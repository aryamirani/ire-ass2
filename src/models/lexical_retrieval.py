import polars as pl
from rank_bm25 import BM25Okapi
import numpy as np
from typing import List, Dict

class BM25CandidateGenerator:
    """carried over from a1, unchanged - this is our stage-1 candidate generator"""
    def __init__(self):
        self.bm25 = None
        self.article_ids = []

    def fit(self, articles_df: pl.DataFrame):
        print("Building BM25 index...")
        text_series = (
            articles_df.get_column("title").fill_null("") + " " +
            articles_df.get_column("abstract").fill_null("")
        )

        if "body" in articles_df.columns:
            text_series = text_series + " " + articles_df.get_column("body").fill_null("")

        texts = text_series.to_list()
        self.article_ids = articles_df.get_column("article_id").to_list()

        tokenized_corpus = [doc.lower().split() for doc in texts]
        self.bm25 = BM25Okapi(tokenized_corpus)
        print("BM25 index built.")

    def construct_query(self, click_history_titles: List[str]) -> List[str]:
        query = " ".join(click_history_titles)
        return query.lower().split()

    def retrieve(self, query_tokens: List[str], top_k: int = 100) -> List[str]:
        if not query_tokens:
            return []

        scores = self.bm25.get_scores(query_tokens)
        top_k_indices = np.argsort(scores)[::-1][:top_k]
        return [self.article_ids[i] for i in top_k_indices]

    def evaluate_recall(self, retrieved_ids: List[str], ground_truth_ids: List[str], k_values=[50, 100, 200]) -> Dict[int, float]:
        results = {}
        for k in k_values:
            retrieved_at_k = set(retrieved_ids[:k])
            ground_truth_set = set(ground_truth_ids)

            if not ground_truth_set:
                results[k] = 0.0
                continue

            hits = len(retrieved_at_k.intersection(ground_truth_set))
            results[k] = hits / len(ground_truth_set)

        return results
