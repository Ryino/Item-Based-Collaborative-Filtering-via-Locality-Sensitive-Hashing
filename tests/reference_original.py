"""Unmodified first version of src/lsh.py and src/recommender.py, kept only as a reference
for tests/test_core.py (equivalence of the vectorised implementation)."""
import numpy as np
from scipy.sparse import csr_matrix
from collections import defaultdict
from typing import Set, Tuple, Dict, List

class OriginalMinHashLSHIndexer:
    """MinHashing & Locality-Sensitive Hashing (LSH) for Item Similarity Search."""
    
    def __init__(self, num_hashes: int = 128, num_bands: int = 16, seed: int = 42):
        self.num_hashes = num_hashes
        self.num_bands = num_bands
        assert num_hashes % num_bands == 0, "num_hashes must be divisible by num_bands"
        self.rows_per_band = num_hashes // num_bands
        self.seed = seed
        
    def generate_minhash_signatures(self, R: csr_matrix) -> np.ndarray:
        """Generates MinHash signature matrix for items (num_hashes x num_items)."""
        R_item = R.tocsc()
        num_users, num_items = R.shape
        
        np.random.seed(self.seed)
        PRIME = 1000000007
        a = np.random.randint(1, PRIME, size=(self.num_hashes, 1), dtype=np.int64)
        b = np.random.randint(0, PRIME, size=(self.num_hashes, 1), dtype=np.int64)
        
        signature_matrix = np.full((self.num_hashes, num_items), fill_value=np.inf, dtype=np.float64)
        
        for item_idx in range(num_items):
            user_indices = R_item.getcol(item_idx).indices
            if len(user_indices) > 0:
                hashes = (a * user_indices + b) % PRIME
                min_hashes = np.min(hashes, axis=1)
                signature_matrix[:, item_idx] = min_hashes
                
        return signature_matrix

    def get_candidate_pairs(self, signature_matrix: np.ndarray) -> Set[Tuple[int, int]]:
        """Hashes signature matrix bands into buckets to identify candidate item pairs."""
        num_hashes, num_items = signature_matrix.shape
        candidate_pairs = set()
        
        for b in range(self.num_bands):
            start_row = b * self.rows_per_band
            end_row = start_row + self.rows_per_band
            buckets = defaultdict(list)
            
            for item_idx in range(num_items):
                band_portion = tuple(signature_matrix[start_row:end_row, item_idx])
                buckets[band_portion].append(item_idx)
                
            for items_in_bucket in buckets.values():
                if len(items_in_bucket) > 1:
                    for i in range(len(items_in_bucket)):
                        for j in range(i + 1, len(items_in_bucket)):
                            item1, item2 = items_in_bucket[i], items_in_bucket[j]
                            candidate_pairs.add((min(item1, item2), max(item1, item2)))
                            
        return candidate_pairs

    def filter_similarity_matrix(self, S_exact: np.ndarray, candidate_pairs: Set[Tuple[int, int]]) -> np.ndarray:
        """Sparsifies full similarity matrix S_exact by keeping only LSH candidate pairs."""
        S_lsh = np.zeros_like(S_exact)
        for i, j in candidate_pairs:
            val = S_exact[i, j]
            S_lsh[i, j] = val
            S_lsh[j, i] = val
        return S_lsh



class OriginalItemBasedCFRecommender:
    """Item-Based Collaborative Filtering Recommender Engine."""
    
    def __init__(self, k_neighbors: int = 20):
        self.k_neighbors = k_neighbors
        self.S = None  # Similarity matrix (n_items x n_items)
        
    def fit(self, similarity_matrix: np.ndarray):
        """Sets precomputed item similarity matrix."""
        self.S = similarity_matrix.copy()

    def predict_rating(self, user_ratings: np.ndarray, item_idx: int) -> float:
        """Predicts rating for a single user on item_idx using top-k rated item neighbors."""
        rated_items = np.where(user_ratings > 0)[0]
        if len(rated_items) == 0:
            return 0.0
            
        similarities = self.S[item_idx, rated_items]
        if np.all(similarities <= 0):
            return 0.0
            
        # Select top-k most similar items
        if len(similarities) > self.k_neighbors:
            top_k_indices = np.argpartition(similarities, -self.k_neighbors)[-self.k_neighbors:]
        else:
            top_k_indices = np.arange(len(similarities))
            
        top_sims = similarities[top_k_indices]
        top_ratings = user_ratings[rated_items[top_k_indices]]
        
        pos_mask = top_sims > 0
        if not np.any(pos_mask):
            return 0.0
            
        sim_sum = np.sum(np.abs(top_sims[pos_mask]))
        if sim_sum == 0:
            return 0.0
            
        predicted = np.sum(top_sims[pos_mask] * top_ratings[pos_mask]) / sim_sum
        return float(predicted)

    def recommend_top_n(self, R_user: np.ndarray, top_n: int = 10) -> List[Tuple[int, float]]:
        """Generates top-N recommended item IDs and scores for a single user."""
        n_items = self.S.shape[0]
        unrated_items = np.where(R_user == 0)[0]
        
        predictions = []
        for item_idx in unrated_items:
            score = self.predict_rating(R_user, item_idx)
            if score > 0:
                predictions.append((item_idx, score))
                
        predictions.sort(key=lambda x: x[1], reverse=True)
        return predictions[:top_n]
