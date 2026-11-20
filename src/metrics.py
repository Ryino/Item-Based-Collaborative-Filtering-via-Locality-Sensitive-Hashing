import numpy as np
from scipy.sparse import csr_matrix
from typing import List, Set, Dict

class Evaluator:
    """Evaluation metrics for Recommendation Engines: MAE, RMSE, Precision@K, Recall@K, MAP@K."""
    
    @staticmethod
    def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        mask = y_true > 0
        if not np.any(mask):
            return 0.0
        return float(np.mean(np.abs(y_true[mask] - y_pred[mask])))

    @staticmethod
    def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        mask = y_true > 0
        if not np.any(mask):
            return 0.0
        return float(np.sqrt(np.mean((y_true[mask] - y_pred[mask]) ** 2)))

    @staticmethod
    def precision_at_k(recommended: List[int], actual: Set[int], k: int) -> float:
        if len(recommended) == 0:
            return 0.0
        rec_k = recommended[:k]
        hits = len(set(rec_k).intersection(actual))
        return hits / float(k)

    @staticmethod
    def recall_at_k(recommended: List[int], actual: Set[int], k: int) -> float:
        if len(actual) == 0:
            return 0.0
        rec_k = recommended[:k]
        hits = len(set(rec_k).intersection(actual))
        return hits / float(len(actual))

    @staticmethod
    def average_precision_at_k(recommended: List[int], actual: Set[int], k: int) -> float:
        if len(actual) == 0 or len(recommended) == 0:
            return 0.0
        rec_k = recommended[:k]
        score = 0.0
        num_hits = 0.0
        for i, p in enumerate(rec_k):
            if p in actual:
                num_hits += 1.0
                score += num_hits / (i + 1.0)
        return score / min(len(actual), k)
