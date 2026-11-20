import numpy as np
from scipy.sparse import csr_matrix
from collections import defaultdict
from typing import Set, Tuple, Dict, List

class MinHashLSHIndexer:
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

if __name__ == "__main__":
    from data_loader import MovieLensDataLoader
    loader = MovieLensDataLoader()
    R_train, _, _, n_items = loader.load_user_item_matrix()
    
    lsh = MinHashLSHIndexer(num_hashes=128, num_bands=16)
    sig_matrix = lsh.generate_minhash_signatures(R_train)
    candidates = lsh.get_candidate_pairs(sig_matrix)
    
    total_possible_pairs = n_items * (n_items - 1) // 2
    print(f"LSH Candidate Extraction Complete:")
    print(f"  Total possible item pairs: {total_possible_pairs}")
    print(f"  LSH Candidate pairs found: {len(candidates)}")
    print(f"  Search Space Reduction: {100 * (1 - len(candidates) / total_possible_pairs):.2f}%")
