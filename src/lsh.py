"""MinHash signatures + LSH banding for item-item candidate generation.

Pipeline (never forms the |I| x |I| exact matrix):
    sig, nonempty = idx.generate_minhash_signatures(R)          # Theta(h * nnz)
    pairs         = idx.get_candidate_pairs(sig)                # O(h |I| log |I| + output)
    S             = idx.candidate_similarity(R, pairs, metric)  # O(|C| * mean item degree)
or simply  S, pairs = idx.build_similarity(R, metric).

Fixes relative to the first version of this module:
  * Items with no training ratings are excluded from banding. Previously they kept an
    all-infinity signature and collided with each other in every band, adding
    C(n_empty, 2) spurious candidate pairs (496 of 1,221 on the seed-42 ML-100K split).
  * Similarities are computed for candidate pairs only. The old filter_similarity_matrix
    masked a precomputed exact matrix, which paid the full quadratic cost; it is kept only
    for experiments that need the exact-masked matrix explicitly.
  * Signatures and banding are vectorised (same hash family and seeds -> identical
    signatures for every item that has ratings).
"""
from typing import Iterable, Optional, Tuple

import numpy as np
from scipy.sparse import coo_matrix, csc_matrix, csr_matrix

from src.similarity import center_ratings

PRIME = 1_000_000_007
EMPTY = np.iinfo(np.int64).max


class MinHashLSHIndexer:
    def __init__(self, num_hashes: int = 128, num_bands: int = 32, seed: int = 42):
        if num_hashes % num_bands != 0:
            raise ValueError("num_hashes must be divisible by num_bands")
        self.num_hashes = num_hashes
        self.num_bands = num_bands
        self.rows_per_band = num_hashes // num_bands
        self.seed = seed
        # Universal hash family h(x) = (a x + b) mod p; same RNG calls as the original version.
        np.random.seed(seed)
        self.a = np.random.randint(1, PRIME, size=(num_hashes, 1), dtype=np.int64)
        self.b = np.random.randint(0, PRIME, size=(num_hashes, 1), dtype=np.int64)
        self.nonempty_: Optional[np.ndarray] = None

    # ------------------------------------------------------------------ theory
    @property
    def threshold(self) -> float:
        """Approximate Jaccard threshold of the S-curve, t = (1/b)^(1/r)."""
        return (1.0 / self.num_bands) ** (1.0 / self.rows_per_band)

    def candidate_probability(self, s):
        """P(pair with Jaccard s becomes a candidate) = 1 - (1 - s^r)^b."""
        return 1.0 - (1.0 - np.power(s, self.rows_per_band)) ** self.num_bands

    # ------------------------------------------------------------------ MinHash
    def generate_minhash_signatures(self, R: csr_matrix, max_block: int = 250_000) -> np.ndarray:
        """Signature matrix (h x |I|, int64). Row l of item i = min over raters u of h_l(u).
        Items without ratings get EMPTY and are flagged in self.nonempty_.
        Hash rows are processed in blocks so peak memory stays near max_block int64s."""
        C = csc_matrix(R)
        C.sort_indices()
        n_users, n_items = C.shape
        counts = np.diff(C.indptr)
        nonempty = counts > 0
        self.nonempty_ = nonempty
        sig = np.full((self.num_hashes, n_items), EMPTY, dtype=np.int64)
        if not nonempty.any():
            return sig
        starts = C.indptr[:-1][nonempty]
        rows_hashed = C.indices.astype(np.int64)[None, :]
        block = max(1, min(self.num_hashes, max_block // max(C.nnz, 1)))
        for s in range(0, self.num_hashes, block):
            e = min(s + block, self.num_hashes)
            H = (self.a[s:e] * rows_hashed + self.b[s:e]) % PRIME      # hash of each rating's user
            sig[s:e, nonempty] = np.minimum.reduceat(H, starts, axis=1)
        return sig

    # ------------------------------------------------------------------ banding
    def get_candidate_pairs(self, signatures: np.ndarray, nonempty: Optional[np.ndarray] = None) -> np.ndarray:
        """Items agreeing on all r rows of at least one band. Returns an (m, 2) int64 array of
        unique pairs (i < j). Items flagged empty are never bucketed."""
        h, n = signatures.shape
        if nonempty is None:
            nonempty = self.nonempty_ if self.nonempty_ is not None and len(self.nonempty_) == n \
                else ~(signatures == EMPTY).all(axis=0)
        items = np.flatnonzero(nonempty)
        r = self.rows_per_band
        codes = []
        for band in range(self.num_bands):
            block = signatures[band * r:(band + 1) * r, items].T
            _, bucket = np.unique(block, axis=0, return_inverse=True)
            bucket = bucket.ravel()
            order = np.argsort(bucket, kind="stable")
            sb = bucket[order]
            bounds = np.flatnonzero(np.diff(sb)) + 1
            for g in np.split(items[order], bounds):
                if len(g) > 1:
                    iu, ju = np.triu_indices(len(g), k=1)
                    lo = np.minimum(g[iu], g[ju])
                    hi = np.maximum(g[iu], g[ju])
                    codes.append(lo * n + hi)
        if not codes:
            return np.empty((0, 2), dtype=np.int64)
        u = np.unique(np.concatenate(codes))
        return np.stack([u // n, u % n], axis=1)

    # ------------------------------------------------------------------ similarity
    @staticmethod
    def candidate_similarity(R: csr_matrix, pairs: np.ndarray, metric: str = "adjusted_cosine") -> csr_matrix:
        """Similarity computed only for candidate pairs, as a symmetric sparse matrix.
        Values equal the exact engines' values for those pairs."""
        n = R.shape[1]
        if len(pairs) == 0:
            return csr_matrix((n, n), dtype=np.float32)
        items = center_ratings(R, metric).astype(np.float32).T.tocsr()   # items x users
        norms = np.sqrt(np.asarray(items.multiply(items).sum(axis=1)).ravel())
        norms[norms == 0] = 1.0
        i, j = pairs[:, 0], pairs[:, 1]
        s = np.empty(len(pairs))
        step = 4_000                       # pairs per block: bounds the row-slice temporaries
        for k in range(0, len(pairs), step):
            ii, jj = i[k:k + step], j[k:k + step]
            dots = np.asarray(items[ii].multiply(items[jj]).sum(axis=1)).ravel()
            s[k:k + step] = dots / (norms[ii] * norms[jj])
        S = coo_matrix((np.r_[s, s].astype(np.float32), (np.r_[i, j], np.r_[j, i])), shape=(n, n))
        return S.tocsr()

    def build_similarity(self, R: csr_matrix, metric: str = "adjusted_cosine") -> Tuple[csr_matrix, np.ndarray]:
        sig = self.generate_minhash_signatures(R)
        pairs = self.get_candidate_pairs(sig)
        return self.candidate_similarity(R, pairs, metric), pairs

    # ------------------------------------------------------------------ legacy helper
    @staticmethod
    def filter_similarity_matrix(S_exact: np.ndarray, candidate_pairs: Iterable) -> np.ndarray:
        """Keeps exact similarities of candidate pairs only (accuracy studies; NOT a fast path,
        because S_exact must already exist)."""
        pairs = np.asarray(list(candidate_pairs) if not isinstance(candidate_pairs, np.ndarray)
                           else candidate_pairs, dtype=np.int64).reshape(-1, 2)
        S = np.zeros_like(S_exact)
        if len(pairs):
            S[pairs[:, 0], pairs[:, 1]] = S_exact[pairs[:, 0], pairs[:, 1]]
            S[pairs[:, 1], pairs[:, 0]] = S_exact[pairs[:, 1], pairs[:, 0]]
        return S
