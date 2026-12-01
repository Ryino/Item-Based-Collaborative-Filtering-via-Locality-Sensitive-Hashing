"""Item-based CF predictor and top-N ranker.

Prediction (Sarwar et al., 2001): from the k items in the user's history most similar to
item i, keep those with positive similarity N_k^+(i;u):
    r_hat(u,i)  = sum_j sim(i,j) r_uj / sum_j sim(i,j)        (normalised weighted average)
    score_sum   = sum_j sim(i,j)                               (Deshpande & Karypis, 2004)

Top-N ranking rules:
    ranking="rating"          rank unrated items by r_hat (the original rule). It ignores how
                              much evidence supports r_hat, so an item with ONE positive
                              neighbour rated 5 is predicted 5.0 and tops the list.
    ranking="similarity_sum"  rank by score_sum, which grows with the number and strength of
                              supporting neighbours.
"""
from typing import List, Tuple

import numpy as np
from scipy.sparse import issparse


class ItemBasedCFRecommender:
    def __init__(self, k_neighbors: int = 20, ranking: str = "rating"):
        if ranking not in ("rating", "similarity_sum"):
            raise ValueError("ranking must be 'rating' or 'similarity_sum'")
        self.k_neighbors = k_neighbors
        self.ranking = ranking
        self.S = None

    def fit(self, similarity_matrix):
        """Sets the item-item similarity matrix (dense ndarray or scipy sparse)."""
        S = similarity_matrix.toarray() if issparse(similarity_matrix) else np.asarray(similarity_matrix)
        self.S = S.astype(np.float32, copy=True)
        return self

    # ------------------------------------------------------------ vectorised core
    def score_items(self, user_ratings: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """For ALL items at once: (predicted rating, summed similarity); 0 where item has no
        positive neighbour among the user's top-k rated items. Cost O(|I| * |R_u|)."""
        n = self.S.shape[0]
        rated = np.flatnonzero(user_ratings > 0)
        if rated.size == 0:
            return np.zeros(n), np.zeros(n)
        sims = self.S[:, rated].astype(np.float64)
        sims[sims < 0] = 0.0
        ratings = user_ratings[rated].astype(np.float64)
        k = self.k_neighbors
        if rated.size > k:
            # top-k by similarity, then positives only == the min(k, #pos) largest positives
            idx = np.argpartition(sims, -k, axis=1)[:, -k:]
            top = np.take_along_axis(sims, idx, axis=1)
            num = (top * ratings[idx]).sum(axis=1)
            den = top.sum(axis=1)
        else:
            num = sims @ ratings
            den = sims.sum(axis=1)
        pred = np.divide(num, den, out=np.zeros(n), where=den > 0)
        return pred, den

    def predict_rating(self, user_ratings: np.ndarray, item_idx: int) -> float:
        """Predicted rating of one item (0.0 when no positive neighbour)."""
        rated = np.flatnonzero(user_ratings > 0)
        if rated.size == 0:
            return 0.0
        sims = self.S[item_idx, rated].astype(np.float64)
        if rated.size > self.k_neighbors:
            top = np.argpartition(sims, -self.k_neighbors)[-self.k_neighbors:]
        else:
            top = np.arange(rated.size)
        s, r = sims[top], user_ratings[rated[top]]
        pos = s > 0
        if not pos.any():
            return 0.0
        return float((s[pos] * r[pos]).sum() / s[pos].sum())

    @staticmethod
    def rank(scores: np.ndarray, user_ratings: np.ndarray, top_n: int) -> np.ndarray:
        """Unrated items with score > 0, by score desc, ties by item id."""
        cand = np.flatnonzero((user_ratings == 0) & (scores > 0))
        order = np.lexsort((cand, -scores[cand]))
        return cand[order][:top_n]

    def recommend_top_n(self, R_user: np.ndarray, top_n: int = 10) -> List[Tuple[int, float]]:
        pred, ssum = self.score_items(R_user)
        scores = pred if self.ranking == "rating" else ssum
        top = self.rank(scores, R_user, top_n)
        return [(int(i), float(scores[i])) for i in top]
