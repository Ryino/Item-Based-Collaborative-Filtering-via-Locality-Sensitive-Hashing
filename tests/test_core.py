"""Correctness checks for the core modules.  Run:  python -m tests.test_core

1. MinHash signatures are bit-identical to the original loop implementation.
2. Candidate pairs equal the original dictionary banding, minus the spurious pairs between
   items with no ratings (the bug that was fixed).
3. Candidate-only similarities equal the exact engines' values (cosine, adjusted cosine, Pearson).
4. The sparse exact engine equals the dense engines.
5. The vectorised scorer reproduces the original per-item predictor and top-N ranker.
6. Measured candidate rates follow the S-curve 1 - (1 - s^r)^b.
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from src.data_loader import MovieLensDataLoader            # noqa: E402
from src.similarity import CustomItemSimilarity             # noqa: E402
from src.lsh import MinHashLSHIndexer                       # noqa: E402
from src.recommender import ItemBasedCFRecommender          # noqa: E402
from tests.reference_original import OriginalMinHashLSHIndexer, OriginalItemBasedCFRecommender  # noqa: E402


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
    return bool(ok)


def main():
    R, T, _, n = MovieLensDataLoader().load_user_item_matrix(0.2, 42, "100k")
    ok = True
    empty = set(np.flatnonzero(np.asarray((R > 0).sum(axis=0)).ravel() == 0).tolist())
    S = {m: CustomItemSimilarity.by_name(R, m) for m in ("cosine", "adjusted_cosine", "pearson")}
    for h, b in [(32, 8), (128, 16), (256, 32), (256, 64)]:
        old, new = OriginalMinHashLSHIndexer(h, b, 42), MinHashLSHIndexer(h, b, 42)
        so, sn = old.generate_minhash_signatures(R), new.generate_minhash_signatures(R)
        ne = new.nonempty_
        ok &= check(f"signatures ({h},{b})", np.array_equal(so[:, ne].astype(np.int64), sn[:, ne]))
        co = old.get_candidate_pairs(so)
        cn = set(map(tuple, new.get_candidate_pairs(sn).tolist()))
        clean = {p for p in co if p[0] not in empty and p[1] not in empty}
        ok &= check(f"candidates ({h},{b})", cn == clean,
                    f"original={len(co)} fixed={len(cn)} spurious removed={len(co) - len(cn)}")
        pairs = np.array(sorted(cn))
        for m in S:
            Sc = MinHashLSHIndexer.candidate_similarity(R, pairs, m).toarray()
            d = np.abs(Sc - MinHashLSHIndexer.filter_similarity_matrix(S[m], pairs)).max()
            ok &= check(f"candidate-only {m} ({h},{b})", d < 1e-5, f"max diff {d:.1e}")
    for m in S:
        d = np.abs(CustomItemSimilarity.sparse_similarity(R, m) - S[m]).max()
        ok &= check(f"sparse exact {m}", d < 1e-4, f"max diff {d:.1e}")

    Rd, Td = R.toarray(), T.toarray()
    old = OriginalItemBasedCFRecommender(20); old.fit(S["adjusted_cosine"])
    new = ItemBasedCFRecommender(20).fit(S["adjusted_cosine"])
    bad = 0
    for u in range(60):
        pred, _ = new.score_items(Rd[u])
        test = np.flatnonzero(Td[u] > 0)
        po = np.array([old.predict_rating(Rd[u], i) for i in test])
        a = [i for i, _ in old.recommend_top_n(Rd[u], 10)]
        bn = [i for i, _ in new.recommend_top_n(Rd[u], 10)]
        # lists may differ only where scores tie up to float32 rounding
        same = sorted(np.round(pred[a], 4)) == sorted(np.round(pred[bn], 4))
        if not same or (test.size and np.abs(po - pred[test]).max() > 1e-4):
            bad += 1
    ok &= check("vectorised predictor/ranker vs original (60 users)", bad == 0, f"mismatches={bad}")

    # S-curve
    B = (R > 0).astype(np.float64).tocsc()
    inter = (B.T @ B).toarray(); sz = np.diag(inter)
    J = inter / np.maximum(sz[:, None] + sz[None, :] - inter, 1)
    iu = np.triu_indices(n, 1)
    valid = np.array([i not in empty for i in range(n)])
    v = valid[iu[0]] & valid[iu[1]]
    jv, code = J[iu][v], (iu[0] * n + iu[1])[v]
    idx = MinHashLSHIndexer(128, 32, 42)
    pairs = idx.get_candidate_pairs(idx.generate_minhash_signatures(R))
    hit = np.isin(code, pairs[:, 0] * n + pairs[:, 1])
    m = (jv >= 0.4) & (jv < 0.5)
    expected = idx.candidate_probability(jv[m]).mean()
    ok &= check("S-curve (128,32), Jaccard 0.4-0.5", abs(hit[m].mean() - expected) < 0.1,
                f"measured={hit[m].mean():.2f} theory={expected:.2f}")
    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
