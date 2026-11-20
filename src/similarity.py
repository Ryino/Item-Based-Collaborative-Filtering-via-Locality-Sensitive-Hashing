import numpy as np
from scipy.sparse import csr_matrix

class CustomItemSimilarity:
    """Computes exact pairwise item-item similarity matrices using vectorized operations."""
    
    @staticmethod
    def cosine_similarity(R: csr_matrix) -> np.ndarray:
        """Item-Item Cosine Similarity: S = (R^T * R) / (||R_i|| * ||R_j||)"""
        R_item = R.tocsc()
        dot_product = (R_item.T @ R_item).toarray()
        item_norms = np.sqrt(R_item.power(2).sum(axis=0)).A1
        item_norms[item_norms == 0] = 1.0
        
        norm_matrix = np.outer(item_norms, item_norms)
        similarity = dot_product / norm_matrix
        np.fill_diagonal(similarity, 0.0)
        return similarity

    @staticmethod
    def adjusted_cosine_similarity(R: csr_matrix) -> np.ndarray:
        """Item-Item Adjusted Cosine Similarity (subtracts user mean ratings)."""
        R_dense = R.toarray().copy()
        mask = (R_dense != 0)
        
        # Compute mean per user across rated items
        non_zero_counts = mask.sum(axis=1)
        non_zero_counts[non_zero_counts == 0] = 1
        user_means = R_dense.sum(axis=1) / non_zero_counts
        
        # Broadcast user means over matrix cleanly without shape indexing errors
        R_centered = np.where(mask, R_dense - user_means[:, None], 0.0).astype(np.float32)
        
        dot_product = R_centered.T @ R_centered
        item_norms = np.sqrt(np.sum(R_centered**2, axis=0))
        item_norms[item_norms == 0] = 1.0
        
        norm_matrix = np.outer(item_norms, item_norms)
        similarity = dot_product / norm_matrix
        np.fill_diagonal(similarity, 0.0)
        return similarity

    @staticmethod
    def pearson_similarity(R: csr_matrix) -> np.ndarray:
        """Item-Item Pearson Correlation Coefficient."""
        R_dense = R.toarray().copy()
        mask = (R_dense != 0)
        
        non_zero_counts = mask.sum(axis=0)
        non_zero_counts[non_zero_counts == 0] = 1
        item_means = R_dense.sum(axis=0) / non_zero_counts
        
        # Broadcast item means cleanly
        R_centered = np.where(mask, R_dense - item_means[None, :], 0.0).astype(np.float32)
        
        dot_product = R_centered.T @ R_centered
        item_norms = np.sqrt(np.sum(R_centered**2, axis=0))
        item_norms[item_norms == 0] = 1.0
        
        norm_matrix = np.outer(item_norms, item_norms)
        similarity = dot_product / norm_matrix
        np.fill_diagonal(similarity, 0.0)
        return similarity

if __name__ == "__main__":
    from data_loader import MovieLensDataLoader
    loader = MovieLensDataLoader()
    R_train, _, _, _ = loader.load_user_item_matrix()
    
    print("Computing Exact Adjusted Cosine Similarity Matrix...")
    S_adj = CustomItemSimilarity.adjusted_cosine_similarity(R_train)
    print(f"Similarity Matrix Shape: {S_adj.shape}")
    print(f"Sample similarity range: min={S_adj.min():.4f}, max={S_adj.max():.4f}")