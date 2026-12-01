"""Vectorised evaluation: rating error, coverage, top-N metrics and query latency.

Every user with at least one test rating is evaluated (no sampling) unless `users` is given.
Rating error uses the user's training mean when an item has no positive neighbour
("fallback"); coverage is the share of test ratings predicted from at least one neighbour.
Relevant items for top-N are all of the user's test items (the convention of the proposal).
"""
import time
from typing import Dict, Iterable, Optional, Sequence

import numpy as np

from src.recommender import ItemBasedCFRecommender
from src.metrics import Evaluator


def _rank_metrics(rec: np.ndarray, actual: set, ns: Sequence[int], acc: Dict):
    rec_list = rec.tolist()
    for n in ns:
        acc[n][0].append(Evaluator.precision_at_k(rec_list, actual, n) if len(rec_list) else 0.0)
        acc[n][1].append(Evaluator.recall_at_k(rec_list, actual, n))
        acc[n][2].append(Evaluator.average_precision_at_k(rec_list, actual, n))


def _summarise(acc, ns, prefix=""):
    out = {}
    for n in ns:
        out[f"{prefix}p@{n}"] = float(np.mean(acc[n][0]))
        out[f"{prefix}r@{n}"] = float(np.mean(acc[n][1]))
        out[f"{prefix}map@{n}"] = float(np.mean(acc[n][2]))
    return out


def active_users(R_test_dense: np.ndarray) -> np.ndarray:
    return np.flatnonzero((R_test_dense > 0).sum(axis=1) > 0)


def evaluate_cf(similarity, R_train_dense: np.ndarray, R_test_dense: np.ndarray, k: int = 20,
                ns: Sequence[int] = (5, 10, 20), users: Optional[Iterable[int]] = None) -> Dict[str, float]:
    """Evaluates one similarity matrix under BOTH ranking rules in one pass.
    Keys: mae, rmse, coverage, query_ms_per_user, p@N/r@N/map@N (ranking='rating'),
    sum_p@N/sum_r@N/sum_map@N (ranking='similarity_sum'), median_pop / sum_median_pop."""
    rec = ItemBasedCFRecommender(k_neighbors=k).fit(similarity)
    users = active_users(R_test_dense) if users is None else np.asarray(list(users))
    counts = (R_train_dense > 0).sum(axis=0)
    gmean = float(R_train_dense[R_train_dense > 0].mean())
    max_n = max(ns)
    errs, direct, total = [], 0, 0
    acc_r = {n: ([], [], []) for n in ns}
    acc_s = {n: ([], [], []) for n in ns}
    pop_r, pop_s = [], []
    q_time = 0.0
    for u in users:
        row = R_train_dense[u]
        test = np.flatnonzero(R_test_dense[u] > 0)
        t0 = time.perf_counter()
        pred, ssum = rec.score_items(row)
        top_r = rec.rank(pred, row, max_n)
        q_time += time.perf_counter() - t0
        top_s = rec.rank(ssum, row, max_n)
        p = pred[test]
        ok = p > 0
        umean = float(row[row > 0].mean()) if (row > 0).any() else gmean
        errs.append(R_test_dense[u, test] - np.where(ok, p, umean))
        direct += int(ok.sum()); total += test.size
        actual = set(test.tolist())
        _rank_metrics(top_r, actual, ns, acc_r)
        _rank_metrics(top_s, actual, ns, acc_s)
        pop_r.extend(counts[top_r[:10]].tolist()); pop_s.extend(counts[top_s[:10]].tolist())
    e = np.concatenate(errs)
    out = dict(mae=float(np.abs(e).mean()), rmse=float(np.sqrt((e ** 2).mean())),
               coverage=float(100.0 * direct / max(total, 1)),
               query_ms_per_user=float(1000.0 * q_time / max(len(users), 1)),
               median_pop=float(np.median(pop_r)) if pop_r else float("nan"),
               sum_median_pop=float(np.median(pop_s)) if pop_s else float("nan"),
               n_users=int(len(users)))
    out.update(_summarise(acc_r, ns))
    out.update(_summarise(acc_s, ns, "sum_"))
    return out


def evaluate_popularity(baseline, R_train_dense, R_test_dense, ns=(5, 10, 20), users=None):
    users = active_users(R_test_dense) if users is None else np.asarray(list(users))
    acc = {n: ([], [], []) for n in ns}
    counts = (R_train_dense > 0).sum(axis=0)
    pops = []
    for u in users:
        top = baseline.recommend(R_train_dense[u], max(ns))
        _rank_metrics(top, set(np.flatnonzero(R_test_dense[u] > 0).tolist()), ns, acc)
        pops.extend(counts[top[:10]].tolist())
    out = _summarise(acc, ns)
    out["median_pop"] = float(np.median(pops))
    return out
