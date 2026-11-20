import numpy as np
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors

class ExactKNNBaseline:
    """Exact Nearest Neighbors baseline using scikit-learn."""
    
    def __init__(self, k_neighbors: int = 20, metric: str = 'cosine'):
        self.k_neighbors = k_neighbors
        self.metric = metric
        self.model = NearestNeighbors(n_neighbors=k_neighbors + 1, metric=metric, algorithm='brute')
        
    def fit(self, R: csr_matrix):
        """Fits k-NN model on item vectors (R.T)."""
        R_item = R.T.tocsr()
        self.model.fit(R_item)
        distances, indices = self.model.kneighbors(R_item)
        
        # Convert distances to similarities (1 - distance for cosine)
        similarities = 1.0 - distances
        n_items = R_item.shape[0]
        S_exact = np.zeros((n_items, n_items), dtype=np.float32)
        
        for i in range(n_items):
            for idx_in_neighbors, neighbor_idx in enumerate(indices[i]):
                if neighbor_idx != i:
                    S_exact[i, neighbor_idx] = similarities[i, idx_in_neighbors]
                    
        return S_exact
