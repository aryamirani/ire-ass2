"""lightweight bm25 scorer that only scores a given candidate set instead of
the whole corpus - lifted from a1's submission generator since its cheap
enough to call per-impression at reranker feature time"""

import math
from collections import Counter


class FastBM25:
    def __init__(self, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self.doc_freqs = Counter()
        self.doc_lens = {}
        self.doc_term_freqs = {}
        self.idf = {}
        self.avgdl = 0.0
        self.N = 0

    def fit(self, article_dict):
        self.N = len(article_dict)
        total_len = 0
        for aid, tokens in article_dict.items():
            dlen = len(tokens)
            self.doc_lens[aid] = dlen
            total_len += dlen
            tf = Counter(tokens)
            self.doc_term_freqs[aid] = tf
            for t in tf:
                self.doc_freqs[t] += 1

        self.avgdl = total_len / self.N if self.N > 0 else 1.0

        for t, df in self.doc_freqs.items():
            self.idf[t] = math.log((self.N - df + 0.5) / (df + 0.5) + 1.0)

    def score_candidates(self, query_tokens, candidate_ids):
        if not query_tokens:
            return [0.0] * len(candidate_ids)

        q_tf = Counter(query_tokens)
        scores = []
        k1 = self.k1
        b = self.b
        avgdl = self.avgdl

        for cid in candidate_ids:
            if cid not in self.doc_term_freqs:
                scores.append(0.0)
                continue

            tf_dict = self.doc_term_freqs[cid]
            dlen = self.doc_lens[cid]
            len_norm = k1 * (1.0 - b + b * (dlen / avgdl))

            score = 0.0
            for t, q_count in q_tf.items():
                if t in tf_dict:
                    f = tf_dict[t]
                    idf_val = self.idf.get(t, 0.0)
                    score += idf_val * ((f * (k1 + 1.0)) / (f + len_norm))
            scores.append(score)

        return scores
