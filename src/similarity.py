import numpy as np
from scipy.sparse import csr_matrix, csc_matrix


def center_ratings(R: csr_matrix, mode: str) -> csr_matrix:
    """Returns a sparse copy of R with observed ratings centred.

    mode = "adjusted_cosine": subtract each USER's mean rating (Sarwar et al., 2001)
    mode = "pearson":         subtract each ITEM's mean rating
    mode = "cosine":          no centring (raw ratings)
    Unobserved entries stay 0, exactly as in the dense engines below.
    """
    R = csr_matrix(R, dtype=np.float64, copy=True)
    if mode == "cosine":
        return R
    if mode == "adjusted_cosine":
        counts = np.diff(R.indptr)
        sums = np.asarray(R.sum(axis=1)).ravel()
        means = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
        R.data -= np.repeat(means, counts)
        return R
    if mode == "pearson":
        C = csc_matrix(R)
        counts = np.diff(C.indptr)
        sums = np.asarray(C.sum(axis=0)).ravel()
        means = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
        C.data -= np.repeat(means, counts)
        return csr_matrix(C)
    raise ValueError(f"Unknown similarity metric: {mode}")


class CustomItemSimilarity:
    """Exact pairwise item-item similarity (all |I|^2 pairs) using vectorised operations.

    The dense engines cost O(|U| |I|^2) time and Theta(|I|^2) memory. The sparse engine
    multiplies only co-rated entries, O(sum_u d_u^2), but still materialises |I|^2 values.
    """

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

        non_zero_counts = mask.sum(axis=1)
        non_zero_counts[non_zero_counts == 0] = 1
        user_means = R_dense.sum(axis=1) / non_zero_counts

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
        """Item-Item Pearson Correlation Coefficient (item-mean centred)."""
        R_dense = R.toarray().copy()
        mask = (R_dense != 0)

        non_zero_counts = mask.sum(axis=0)
        non_zero_counts[non_zero_counts == 0] = 1
        item_means = R_dense.sum(axis=0) / non_zero_counts

        R_centered = np.where(mask, R_dense - item_means[None, :], 0.0).astype(np.float32)

        dot_product = R_centered.T @ R_centered
        item_norms = np.sqrt(np.sum(R_centered**2, axis=0))
        item_norms[item_norms == 0] = 1.0

        norm_matrix = np.outer(item_norms, item_norms)
        similarity = dot_product / norm_matrix
        np.fill_diagonal(similarity, 0.0)
        return similarity

    @staticmethod
    def sparse_similarity(R: csr_matrix, metric: str = "adjusted_cosine", dtype=np.float32) -> np.ndarray:
        """Exact similarity through ONE sparse product: O(sum_u d_u^2) multiply-adds plus a
        dense |I| x |I| output. Same values as the dense engines (to float rounding)."""
        Rc = center_ratings(R, metric).astype(dtype).tocsc()
        G = (Rc.T @ Rc).toarray()
        norms = np.sqrt(np.diag(G)).copy()
        norms[norms == 0] = 1.0
        G /= norms[:, None]
        G /= norms[None, :]
        np.fill_diagonal(G, 0.0)
        return G

    @staticmethod
    def by_name(R: csr_matrix, metric: str) -> np.ndarray:
        return {"cosine": CustomItemSimilarity.cosine_similarity,
                "adjusted_cosine": CustomItemSimilarity.adjusted_cosine_similarity,
                "pearson": CustomItemSimilarity.pearson_similarity}[metric](R)


if __name__ == "__main__":
    from data_loader import MovieLensDataLoader
    loader = MovieLensDataLoader()
    R_train, _, _, _ = loader.load_user_item_matrix()

    print("Computing Exact Adjusted Cosine Similarity Matrix...")
    S_adj = CustomItemSimilarity.adjusted_cosine_similarity(R_train)
    print(f"Similarity Matrix Shape: {S_adj.shape}")
    print(f"Sample similarity range: min={S_adj.min():.4f}, max={S_adj.max():.4f}")
