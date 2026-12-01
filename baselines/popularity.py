import numpy as np


class PopularityBaseline:
    """Non-personalised top-N baseline: the most-rated items the user has not rated yet.
    Cremonesi et al. (2010) show it is a strong top-N baseline on MovieLens."""

    def fit(self, R_train_dense: np.ndarray):
        self.counts = (R_train_dense > 0).sum(axis=0).astype(np.float64)
        return self

    def recommend(self, R_user: np.ndarray, top_n: int = 10) -> np.ndarray:
        cand = np.flatnonzero(R_user == 0)
        order = np.lexsort((cand, -self.counts[cand]))
        return cand[order][:top_n]
