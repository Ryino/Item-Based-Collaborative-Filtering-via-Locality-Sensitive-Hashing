"""Paired t-tests across the five CV folds (report Section 5.5).

    python paired_tests.py        # reads results/benchmark_summary.json
"""
import json

import numpy as np
from scipy.stats import ttest_rel

d = json.load(open("results/benchmark_summary.json"))["cv_per_fold"]


def fold_values(method, metric):
    return np.array([fold[metric] for fold in d[method]])


best = fold_values("lsh_256_64", "sum_p@10")
print("Precision@10 of LSH (256,64) with summed-similarity ranking vs. ...")
for ref, metric, label in [("popularity", "p@10", "popularity baseline"),
                           ("exact", "sum_p@10", "exact adjusted cosine (summed similarity)"),
                           ("exact_sigweight", "sum_p@10", "exact + significance weighting (summed similarity)")]:
    other = fold_values(ref, metric)
    t = ttest_rel(best, other)
    print(f"  {label:<52} per-fold diff {np.round(best - other, 3)}  wins {int((best > other).sum())}/5  "
          f"t={t.statistic:.1f}  p={t.pvalue:.2g}")
