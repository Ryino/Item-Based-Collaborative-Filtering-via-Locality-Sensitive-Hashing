"""Live demo for the presentation video (about 1 second).

    python demo.py                      # user 14, LSH (256, 64)
    python demo.py --user 42 --h 128 --b 32
"""
import argparse
import os
import time

import numpy as np

from src.data_loader import MovieLensDataLoader
from src.similarity import CustomItemSimilarity
from src.lsh import MinHashLSHIndexer
from src.recommender import ItemBasedCFRecommender


def titles():
    t = {}
    with open(os.path.join("data", "ml-100k", "u.item"), encoding="latin-1") as f:
        for line in f:
            p = line.split("|")
            t[int(p[0]) - 1] = p[1]
    return t


def hr(title):
    print("\n" + "=" * 78 + f"\n {title}\n" + "=" * 78)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", type=int, default=14, help="1-based MovieLens user id")
    ap.add_argument("--h", type=int, default=256)
    ap.add_argument("--b", type=int, default=64)
    a = ap.parse_args()
    T = titles()
    u = a.user - 1

    hr("1. Data: MovieLens 100K as a sparse user x item matrix")
    R, Rt, nu, ni = MovieLensDataLoader().load_user_item_matrix(0.2, 42, "100k")
    print(f"users={nu}  items={ni}  train ratings={R.nnz:,}  sparsity={100 * (1 - R.nnz / (nu * ni)):.2f}%")
    print(f"all item pairs = {ni * (ni - 1) // 2:,}")

    hr("2. Exact adjusted cosine over ALL pairs")
    t0 = time.perf_counter()
    S = CustomItemSimilarity.adjusted_cosine_similarity(R)
    print(f"time = {time.perf_counter() - t0:.3f}s   matrix = {ni}x{ni} dense")

    idx = MinHashLSHIndexer(a.h, a.b, 42)
    hr(f"3. MinHash + LSH banding  (h={a.h} hashes, b={a.b} bands, r={idx.rows_per_band} rows)")
    t0 = time.perf_counter(); sig = idx.generate_minhash_signatures(R)
    t1 = time.perf_counter(); pairs = idx.get_candidate_pairs(sig)
    t2 = time.perf_counter(); S_l = MinHashLSHIndexer.candidate_similarity(R, pairs)
    t3 = time.perf_counter()
    print(f"signatures {t1 - t0:.3f}s | banding {t2 - t1:.3f}s | similarity on candidates only {t3 - t2:.3f}s")
    print(f"candidate pairs = {len(pairs):,}  ({100 * len(pairs) / (ni * (ni - 1) / 2):.2f}% of all pairs)")
    print(f"items without ratings skipped = {int((~idx.nonempty_).sum())}   S-curve threshold t = {idx.threshold:.2f}")
    agree = (sig[:, 49] == sig[:, 180]).mean()
    A, B = set(R[:, 49].nonzero()[0]), set(R[:, 180].nonzero()[0])
    print(f"\n'{T[49]}' vs '{T[180]}': signatures agree on {agree:.2f} of {a.h} rows; "
          f"true Jaccard = {len(A & B) / len(A | B):.2f}")

    hr("4. Example candidate pairs among well-known movies (both rated by >= 100 users)")
    pop = np.asarray((R > 0).sum(axis=0)).ravel()
    sims = np.asarray(S_l[pairs[:, 0], pairs[:, 1]]).ravel()
    known = (pop[pairs[:, 0]] >= 100) & (pop[pairs[:, 1]] >= 100)
    print(f"{known.sum():,} of the candidate pairs join two well-known movies")
    for k in [k for k in np.argsort(-sims) if known[k]][:8]:
        i, j = pairs[k]
        print(f"  adj.cos {sims[k]:+.2f}  {T[i][:32]:<32} <-> {T[j][:32]}")

    hr(f"5. Recommendations for user {a.user}")
    Rd, Td = R.toarray(), Rt.toarray()
    print("User rated highly: " + "; ".join(T[i][:30] for i in np.argsort(-Rd[u])[:5]))
    test = set(np.flatnonzero(Td[u] > 0))
    for name, Sm, rank in [("Exact, rank by predicted rating", S, "rating"),
                           ("Exact, rank by summed similarity", S, "similarity_sum"),
                           (f"LSH ({a.h},{a.b}), rank by summed similarity", S_l, "similarity_sum")]:
        top = ItemBasedCFRecommender(20, ranking=rank).fit(Sm).recommend_top_n(Rd[u], 10)
        hits = sum(i in test for i, _ in top)
        print(f"\n  {name}:  {hits}/10 appear in the user's held-out ratings")
        for i, sc in top[:5]:
            print(f"   {'*' if i in test else ' '} {T[i][:44]:<44} score={sc:.2f}  raters={pop[i]}")
    print("\n  (* = in the user's held-out test ratings)")


if __name__ == "__main__":
    main()
