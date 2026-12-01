"""DS8001 benchmark runner: every experiment in the proposal, end to end.

    python main.py                 # full run (~25 min on 2 cores), MovieLens 100K + 1M
    python main.py --skip-1m       # without MovieLens 1M
    python main.py --quick         # smaller: no k sweep, no 16k synthetic point
    python main.py --figures-only  # redraw figures from results/benchmark_summary.json

Outputs: results/benchmark_summary.json (every number in the report) and figures/*.png|pdf.
"""
import argparse
import json
import os
import time

from src.data_loader import MovieLensDataLoader
from src import experiments as E


def save(results, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)


def run(args):
    os.makedirs(args.results_dir, exist_ok=True)
    path = os.path.join(args.results_dir, "benchmark_summary.json")
    results = {}
    t_start = time.time()
    loader = MovieLensDataLoader()

    print("=" * 78 + "\n DS8001: LSH-Accelerated Item-Based Collaborative Filtering Benchmark\n" + "=" * 78)
    R, T, nu, ni = loader.load_user_item_matrix(0.2, 42, "100k")
    results["dataset_100k"] = E.dataset_stats(R, T, "100k")
    d = results["dataset_100k"]
    print(f"[MovieLens 100K] users={nu} items={ni} train={d['train_nnz']:,} sparsity={d['sparsity_pct']:.2f}% "
          f"pairs={d['total_pairs']:,} items without train ratings={d['items_without_train_ratings']}")

    print("\n--- 1. Offline build cost (exact engines vs. full LSH pipeline), ML-100K ---")
    results["build_cost_100k"] = E.build_cost(R, [(32, 8), (128, 32), (256, 64), (128, 64), (256, 128)])
    for k, v in results["build_cost_100k"].items():
        print(f"   {k:<32} {v['time_s']:.3f}s  {v['peak_mb']:.1f}MB")
    save(results, path)

    print("\n--- 2. LSH grid, neighbour recall, Jaccard distribution, S-curve (ML-100K) ---")
    results["lsh_grid"], results["jaccard"], results["scurve"] = E.lsh_grid_and_retrieval(R)
    save(results, path)

    folds = loader.load_kfold_splits(n_splits=5, seed=42, dataset="100k")
    print("\n--- 3. 5-fold cross-validation, all users, N in {5,10,20}, both ranking rules ---")
    results["cv"], results["cv_per_fold"] = E.cross_validation(folds)
    for name in ["popularity", "exact", "lsh_128_32", "lsh_256_64", "lsh_128_64", "lsh_256_128"]:
        m = results["cv"][name]
        mae = f"MAE={m['mae']['mean']:.4f} cov={m['coverage']['mean']:.1f}% " if "mae" in m else ""
        p_rate = f"P@10(rating)={m['p@10']['mean']:.4f} "
        p_sum = f"P@10(sum)={m['sum_p@10']['mean']:.4f}" if "sum_p@10" in m else ""
        print(f"   {name:<14} {mae}{p_rate}{p_sum}")
    save(results, path)

    print("\n--- 4. Similarity function comparison (cosine / adjusted cosine / Pearson), 5 folds ---")
    results["similarity_comparison"] = E.similarity_comparison(folds)
    save(results, path)

    if not args.quick:
        print("\n--- 5. Neighbourhood size k sweep (Sarwar et al. replication), 5 folds ---")
        results["k_sweep"] = E.k_sweep(folds)
        save(results, path)

    print("\n--- 6. Multi-seed stability (fold 1, seeds 42/100/2026/7/99) ---")
    results["multiseed"] = E.multiseed(folds[0])
    results["surprise_knnbasic"] = E.surprise_baseline(folds[0])
    save(results, path)

    if not args.skip_1m:
        print("\n--- 7. MovieLens 1M: build cost and quality (80/20 split, all users) ---")
        try:
            R1, T1, _, _ = loader.load_user_item_matrix(0.2, 42, "1m")
            results["dataset_1m"] = E.dataset_stats(R1, T1, "1m")
            results["build_cost_1m"] = E.build_cost(R1, [(32, 8), (128, 32), (256, 64), (128, 64)], repeats=1,
                                                    include_knn=False)
            results["quality_1m"] = E.quality_single_split(R1, T1, [(128, 32), (256, 64), (128, 64)])
            save(results, path)
        except Exception as exc:  # e.g. no network to download ML-1M
            print(f"   skipped MovieLens 1M ({exc})")

    print("\n--- 8. Synthetic catalogue scaling (2k-16k items) ---")
    results["synthetic_scaling"] = E.synthetic_scaling((2000, 4000, 8000) if args.quick else (2000, 4000, 8000, 16000))
    results["runtime_min"] = (time.time() - t_start) / 60
    save(results, path)
    print(f"\nSaved {path}  ({results['runtime_min']:.1f} min)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="DS8001 LSH-accelerated item-based CF benchmark")
    ap.add_argument("--results-dir", default="./results")
    ap.add_argument("--figures-dir", default="./figures")
    ap.add_argument("--skip-1m", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--figures-only", action="store_true")
    a = ap.parse_args()
    if not a.figures_only:
        run(a)
    from src import figures
    figures.draw_all(os.path.join(a.results_dir, "benchmark_summary.json"), a.figures_dir)
