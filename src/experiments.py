"""All experiments promised in the project proposal (and the diagnostics the report needs).

Each function returns plain dicts/lists that main.py stores in results/benchmark_summary.json.
Timing and memory are measured in SEPARATE runs: tracemalloc slows allocation-heavy code,
so times are medians of untraced runs and memory is the traced peak of one extra run.
"""
import gc
import time
import tracemalloc
from typing import Dict, List

import numpy as np
from scipy.sparse import csr_matrix
from scipy.stats import spearmanr

from src.similarity import CustomItemSimilarity
from src.lsh import MinHashLSHIndexer
from src.evaluation import evaluate_cf, evaluate_popularity
from baselines.exact_knn import ExactKNNBaseline
from baselines.popularity import PopularityBaseline

GRID = [(32, 8), (32, 16), (64, 8), (64, 16), (64, 32), (128, 8), (128, 16), (128, 32),
        (128, 64), (256, 16), (256, 32), (256, 64), (256, 128)]
SEEDS = [42, 100, 2026, 7, 99]


def log(*a):
    print(*a, flush=True)


def measure(fn, *args, repeats=3, **kw):
    """(median seconds over `repeats` untraced runs, traced peak MB of one run, result)."""
    times, res = [], None
    for _ in range(repeats):
        gc.collect()
        t0 = time.perf_counter()
        res = fn(*args, **kw)
        times.append(time.perf_counter() - t0)
    del res
    gc.collect()
    tracemalloc.start()
    res = fn(*args, **kw)
    peak = tracemalloc.get_traced_memory()[1] / 2 ** 20
    tracemalloc.stop()
    return float(np.median(times)), float(peak), res


def n_pairs(n):
    return n * (n - 1) // 2


def jaccard_matrix(R):
    B = (R > 0).astype(np.float64).tocsc()
    inter = (B.T @ B).toarray()
    sz = np.diag(inter).copy()
    union = sz[:, None] + sz[None, :] - inter
    J = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    np.fill_diagonal(J, 0.0)
    return J, inter


def topk_lists(S, k=20):
    out = []
    for i in range(S.shape[0]):
        idx = np.argpartition(S[i], -k)[-k:]
        out.append(idx[S[i][idx] > 0])
    return out


def pair_rows(pairs, n):
    rows = [[] for _ in range(n)]
    for i, j in pairs:
        rows[i].append(j); rows[j].append(i)
    return [np.array(r, dtype=np.int64) for r in rows]


def neighbour_recall(nbrs, rows, eligible):
    v = [np.isin(nbrs[i], rows[i]).mean() for i in np.flatnonzero(eligible) if len(nbrs[i])]
    return float(np.mean(v)) if v else 0.0


# ----------------------------------------------------------------------------------- 1. data
def dataset_stats(R, T, name):
    cnt = np.asarray((R > 0).sum(axis=0)).ravel()
    du = np.diff(csr_matrix(R).indptr)
    return dict(dataset=name, users=int(R.shape[0]), items=int(R.shape[1]), train_nnz=int(R.nnz),
                test_nnz=int(T.nnz), total_pairs=int(n_pairs(R.shape[1])),
                sparsity_pct=float(100 * (1 - R.nnz / (R.shape[0] * R.shape[1]))),
                items_without_train_ratings=int((cnt == 0).sum()),
                median_item_popularity=float(np.median(cnt)),
                sum_du_squared=int((du.astype(np.int64) ** 2).sum()))


# ------------------------------------------------------------------------------ 2. build cost
def build_cost(R, configs, repeats=3, include_dense=True, include_knn=True):
    """Offline model-building cost: exact engines vs. the full LSH pipeline."""
    out = {}
    if include_dense:
        for m in ("adjusted_cosine", "cosine", "pearson"):
            t, mem, _ = measure(CustomItemSimilarity.by_name, R, m, repeats=repeats)
            out[f"exact_dense_{m}"] = dict(time_s=t, peak_mb=mem)
    t, mem, _ = measure(CustomItemSimilarity.sparse_similarity, R, "adjusted_cosine", repeats=repeats)
    out["exact_sparse_adjusted_cosine"] = dict(time_s=t, peak_mb=mem)
    if include_knn:
        t, mem, _ = measure(lambda: ExactKNNBaseline(20).fit(R), repeats=1)
        out["sklearn_knn_cosine"] = dict(time_s=t, peak_mb=mem)
    for h, b in configs:
        idx = MinHashLSHIndexer(h, b, 42)
        t_sig, _, sig = measure(idx.generate_minhash_signatures, R, repeats=repeats)
        t_band, _, pairs = measure(idx.get_candidate_pairs, sig, repeats=repeats)
        t_sim, _, _ = measure(MinHashLSHIndexer.candidate_similarity, R, pairs, repeats=repeats)
        t_all, mem, _ = measure(lambda: MinHashLSHIndexer(h, b, 42).build_similarity(R), repeats=repeats)
        out[f"lsh_{h}_{b}"] = dict(h=h, b=b, signature_s=t_sig, banding_s=t_band, candidate_sim_s=t_sim,
                                   time_s=t_all, peak_mb=mem, candidates=int(len(pairs)),
                                   pct_pairs=100 * len(pairs) / n_pairs(R.shape[1]))
        log(f"   build cost lsh ({h},{b}): {t_all:.3f}s {mem:.0f}MB {len(pairs):,} pairs")
    return out


# --------------------------------------------------------------- 3. grid, Jaccard, S-curve
def lsh_grid_and_retrieval(R):
    n = R.shape[1]
    cnt = np.asarray((R > 0).sum(axis=0)).ravel()
    nonempty = cnt > 0
    n_empty = int((~nonempty).sum())
    S = CustomItemSimilarity.adjusted_cosine_similarity(R).astype(np.float64)
    J, inter = jaccard_matrix(R)
    nb_cos, nb_jac = topk_lists(S), topk_lists(J)
    grid = []
    for h, b in GRID:
        rc, rj, cands = [], [], []
        for s in SEEDS:
            idx = MinHashLSHIndexer(h, b, s)
            pairs = idx.get_candidate_pairs(idx.generate_minhash_signatures(R))
            rows = pair_rows(pairs, n)
            rc.append(neighbour_recall(nb_cos, rows, nonempty))
            rj.append(neighbour_recall(nb_jac, rows, nonempty))
            cands.append(len(pairs))
        grid.append(dict(h=h, b=b, r=h // b, threshold=(1 / b) ** (b / h),
                         candidates_seed42=int(cands[0]),
                         candidates_before_fix=int(cands[0] + n_pairs(n_empty)),
                         candidates_mean=float(np.mean(cands)), candidates_sd=float(np.std(cands)),
                         pct_pairs=float(100 * np.mean(cands) / n_pairs(n)),
                         reduction_pct=float(100 - 100 * np.mean(cands) / n_pairs(n)),
                         recall_adjcos=float(np.mean(rc)), recall_adjcos_sd=float(np.std(rc)),
                         recall_jaccard=float(np.mean(rj)), recall_jaccard_sd=float(np.std(rj))))
        log(f"   grid ({h},{b}): {np.mean(cands):,.0f} pairs, recall adjcos {np.mean(rc):.3f}")

    iu = np.triu_indices(n, 1)
    valid = nonempty[iu[0]] & nonempty[iu[1]]
    jv, sv, co = J[iu][valid], S[iu][valid], inter[iu][valid]
    edges = np.linspace(0, 1, 41)
    jacc = dict(n_pairs=int(valid.sum()), n_empty_items=n_empty, spurious_pairs_before_fix=int(n_pairs(n_empty)),
                pct_zero=float(100 * (jv == 0).mean()), p99=float(np.percentile(jv, 99)),
                p999=float(np.percentile(jv, 99.9)), count_ge_05=int((jv >= 0.5).sum()),
                count_ge_06=int((jv >= 0.6).sum()), pct_ge_06=float(100 * (jv >= 0.6).mean()),
                count_eq_1=int((jv >= 0.999).sum()),
                hist_edges=edges.tolist(), hist=np.histogram(jv, edges)[0].tolist(),
                spearman_corated=float(spearmanr(jv[co >= 1], sv[co >= 1]).correlation),
                spearman_corated_ge5=float(spearmanr(jv[co >= 5], sv[co >= 5]).correlation),
                pct_corated_le2=float(100 * (co[co >= 1] <= 2).mean()))

    bins = np.array([0, .05, .1, .15, .2, .25, .3, .35, .4, .45, .5, .55, .6, .65, .7, .75, .8, .9, 1.0001])
    jb = np.digitize(jv, bins) - 1
    nb = len(bins) - 1
    bc = np.bincount(jb, minlength=nb)
    code = iu[0][valid] * n + iu[1][valid]
    scurve = []
    for h, b in [(128, 64), (32, 8), (128, 32), (256, 32)]:
        hits = np.zeros(nb)
        for s in SEEDS:
            idx = MinHashLSHIndexer(h, b, s)
            p = idx.get_candidate_pairs(idx.generate_minhash_signatures(R))
            hits += np.bincount(jb[np.isin(code, p[:, 0] * n + p[:, 1])], minlength=nb)
        scurve.append(dict(h=h, b=b, r=h // b, threshold=(1 / b) ** (b / h), bin_left=bins[:-1].tolist(),
                           bin_right=np.minimum(bins[1:], 1).tolist(), bin_counts=bc.tolist(),
                           measured=(hits / (len(SEEDS) * np.maximum(bc, 1))).tolist()))
    return grid, jacc, scurve


# ------------------------------------------------------------------------ 4. cross-validation
def cross_validation(folds, configs=GRID):
    """5-fold CV on all users: popularity, exact (with/without significance weighting), LSH."""
    per = {}

    def add(name, m):
        per.setdefault(name, []).append(m)

    for fi, (Rtr, Rte, _, n) in enumerate(folds):
        log(f"   CV fold {fi + 1}/{len(folds)}")
        Rd, Td = Rtr.toarray(), Rte.toarray()
        add("popularity", evaluate_popularity(PopularityBaseline().fit(Rd), Rd, Td))
        S = CustomItemSimilarity.sparse_similarity(Rtr, "adjusted_cosine")
        add("exact", evaluate_cf(S, Rd, Td))
        B = (Rtr > 0).astype(np.float32).tocsc()
        co = (B.T @ B).toarray()
        add("exact_sigweight", evaluate_cf(S * np.minimum(co, 50) / 50, Rd, Td))
        del co
        for h, b in configs:
            S_l, pairs = MinHashLSHIndexer(h, b, 42).build_similarity(Rtr)
            m = evaluate_cf(S_l, Rd, Td)
            m["pct_pairs"] = 100 * len(pairs) / n_pairs(n)
            add(f"lsh_{h}_{b}", m)
    return summarise(per), {k: [{kk: d[kk] for kk in ("p@10", "sum_p@10", "map@10", "sum_map@10", "mae")
                                 if kk in d} for d in v] for k, v in per.items()}


def summarise(per: Dict[str, List[Dict]]):
    return {name: {k: dict(mean=float(np.mean([d[k] for d in v])), sd=float(np.std([d[k] for d in v])))
                   for k in v[0]} for name, v in per.items()}


def similarity_comparison(folds, h=256, b=64):
    per = {}
    for fi, (Rtr, Rte, _, n) in enumerate(folds):
        Rd, Td = Rtr.toarray(), Rte.toarray()
        idx = MinHashLSHIndexer(h, b, 42)
        pairs = idx.get_candidate_pairs(idx.generate_minhash_signatures(Rtr))
        for m in ("cosine", "adjusted_cosine", "pearson"):
            per.setdefault(f"{m}_exact", []).append(evaluate_cf(CustomItemSimilarity.sparse_similarity(Rtr, m), Rd, Td, ns=(10,)))
            per.setdefault(f"{m}_lsh", []).append(evaluate_cf(MinHashLSHIndexer.candidate_similarity(Rtr, pairs, m), Rd, Td, ns=(10,)))
        log(f"   similarity comparison fold {fi + 1}")
    return summarise(per)


def k_sweep(folds, ks=(5, 10, 20, 30, 50)):
    per = {}
    for fi, (Rtr, Rte, _, n) in enumerate(folds):
        Rd, Td = Rtr.toarray(), Rte.toarray()
        mats = {"exact": CustomItemSimilarity.sparse_similarity(Rtr, "adjusted_cosine"),
                "lsh_256_128": MinHashLSHIndexer(256, 128, 42).build_similarity(Rtr)[0].toarray(),
                "lsh_128_64": MinHashLSHIndexer(128, 64, 42).build_similarity(Rtr)[0].toarray()}
        for k in ks:
            for name, S in mats.items():
                per.setdefault(f"{name}|{k}", []).append(evaluate_cf(S, Rd, Td, k=k, ns=(10,)))
            per.setdefault(f"sklearn_knn|{k}", []).append(evaluate_cf(ExactKNNBaseline(k).fit(Rtr), Rd, Td, k=k, ns=(10,)))
        log(f"   k sweep fold {fi + 1}")
    s = summarise(per)
    out = {}
    for key, v in s.items():
        name, k = key.split("|")
        out.setdefault(name, {})[k] = v
    return out


def multiseed(fold, configs=((32, 8), (128, 32), (256, 64))):
    Rtr, Rte, _, n = fold
    Rd, Td = Rtr.toarray(), Rte.toarray()
    rows = []
    for h, b in configs:
        ms = []
        for s in SEEDS:
            S_l, pairs = MinHashLSHIndexer(h, b, s).build_similarity(Rtr)
            m = evaluate_cf(S_l, Rd, Td, ns=(10,))
            m["candidates"] = len(pairs)
            ms.append(m)
        rows.append(dict(h=h, b=b, **{k: dict(mean=float(np.mean([d[k] for d in ms])), sd=float(np.std([d[k] for d in ms])))
                                      for k in ("candidates", "mae", "coverage", "p@10", "sum_p@10", "sum_map@10")}))
    return rows


def surprise_baseline(fold):
    from baselines.surprise_baseline import SurpriseCFBaseline
    Rtr, Rte, _, _ = fold
    rmse, mae = SurpriseCFBaseline(20).fit_and_evaluate(Rtr, Rte)
    return None if rmse is None else dict(mae=float(mae), rmse=float(rmse))


# ------------------------------------------------------------------------------ 5. ML-1M quality
def quality_single_split(R, T, configs):
    Rd, Td = R.toarray(), T.toarray()
    out = {"popularity": evaluate_popularity(PopularityBaseline().fit(Rd), Rd, Td, ns=(10,))}
    out["exact"] = evaluate_cf(CustomItemSimilarity.sparse_similarity(R, "adjusted_cosine"), Rd, Td, ns=(10,))
    log("   exact done")
    for h, b in configs:
        S_l, pairs = MinHashLSHIndexer(h, b, 42).build_similarity(R)
        m = evaluate_cf(S_l, Rd, Td, ns=(10,))
        m["pct_pairs"] = 100 * len(pairs) / n_pairs(R.shape[1])
        out[f"lsh_{h}_{b}"] = m
        log(f"   lsh ({h},{b}) done")
    return out


# --------------------------------------------------------------------------- 6. synthetic scaling
def synthetic_catalogue(n_items, seed=0, cluster=20, fav=2, p_fav=0.8, noise=5):
    """|U| = |I|/2. Each user likes `fav` clusters of `cluster` items and rates each w.p. p_fav
    with 3.5 + cluster affinity + item quality + noise (so items in a cluster agree in raters
    AND in rating pattern), plus `noise` random items at 1-3 stars."""
    rng = np.random.default_rng(seed)
    n_users, n_clusters = n_items // 2, n_items // cluster
    quality = rng.normal(0, 0.5, n_items)
    rows, cols, vals = [], [], []
    for u in range(n_users):
        cl = rng.choice(n_clusters, size=fav, replace=False)
        aff = np.repeat(rng.normal(0, 1.0, fav), cluster)
        items = (cl[:, None] * cluster + np.arange(cluster)[None, :]).ravel()
        keep = rng.random(items.size) < p_fav
        items, aff = items[keep], aff[keep]
        rows.append(np.full(items.size, u)); cols.append(items)
        vals.append(np.clip(np.rint(3.5 + aff + quality[items] + rng.normal(0, 0.4, items.size)), 1, 5))
        nz = rng.choice(n_items, size=noise, replace=False)
        rows.append(np.full(noise, u)); cols.append(nz); vals.append(rng.integers(1, 4, noise))
    M = csr_matrix((np.concatenate(vals).astype(np.float32), (np.concatenate(rows), np.concatenate(cols))),
                   shape=(n_users, n_items))
    M.sum_duplicates()
    M.data = np.minimum(M.data, 5)
    return M


def synthetic_scaling(sizes=(2000, 4000, 8000, 16000), h=128, b=32):
    out = []
    for n in sizes:
        R = synthetic_catalogue(n)
        row = dict(items=n, users=n // 2, nnz=int(R.nnz), total_pairs=int(n_pairs(n)))
        if n <= 8000:
            t, m, _ = measure(CustomItemSimilarity.adjusted_cosine_similarity, R, repeats=1)
            row.update(exact_dense_s=t, exact_dense_mb=m)
        t, m, _ = measure(CustomItemSimilarity.sparse_similarity, R, "adjusted_cosine", repeats=1)
        row.update(exact_sparse_s=t, exact_sparse_mb=m)
        t, m, (S_l, pairs) = measure(lambda: MinHashLSHIndexer(h, b, 42).build_similarity(R), repeats=1)
        row.update(lsh_s=t, lsh_mb=m, candidates=int(len(pairs)))
        same = (pairs[:, 0] // 20) == (pairs[:, 1] // 20)
        row["candidate_precision"] = float(same.mean()) if len(pairs) else 0.0
        row["cluster_recall"] = float(same.sum() / ((n // 20) * 190))
        log(f"   synthetic {n}: exact sparse {row['exact_sparse_s']:.2f}s, lsh {t:.2f}s")
        out.append(row)
        del R, S_l
        gc.collect()
    return out
