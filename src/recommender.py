import numpy as np
from scipy.sparse import csr_matrix
from typing import List, Tuple

class ItemBasedCFRecommender:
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
