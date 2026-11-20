import argparse
import json
import os
import time
import tracemalloc

from src.data_loader import MovieLensDataLoader
from src.similarity import CustomItemSimilarity
from src.lsh import MinHashLSHIndexer
from src.recommender import ItemBasedCFRecommender
from src.plots import (
    evaluate_mae_with_fallback,
    evaluate_ranking_metrics_multi_n,
    run_5fold_cross_validation,
    run_dataset_scaling_benchmark,
    run_lsh_parameter_sweep,
    run_mae_neighborhood_sweep,
    run_multiseed_stability_analysis,
)
from baselines.exact_knn import ExactKNNBaseline
from baselines.surprise_baseline import SurpriseCFBaseline


def run_experiments(
    sample_users: int = 100,
    output_dir: str = "./figures",
    skip_plots: bool = False,
    skip_1m: bool = False,
):
    print("==========================================================================")
    print(" DS8001: LSH-Accelerated Item-Based Collaborative Filtering Benchmark")
    print("==========================================================================\n")

    loader = MovieLensDataLoader()
    R_train, R_test, n_users, n_items = loader.load_user_item_matrix(test_ratio=0.2, seed=42, dataset="100k")
    total_pairs = n_items * (n_items - 1) // 2
    sparsity = 100.0 * (1.0 - R_train.nnz / (n_users * n_items))
    print(f"[Data Loaded] MovieLens 100K | Users: {n_users} | Items: {n_items} | Train NNZ: {R_train.nnz} | Sparsity: {sparsity:.2f}%")
    print(f"[Search Space] Total Unique Item Pairs: {total_pairs:,}\n")

    R_train_dense = R_train.toarray()
    R_test_dense = R_test.toarray()

    # -------------------------------------------------------------------------
    # 1. Exact Baselines & Build Time vs. Query Time Separation
    # -------------------------------------------------------------------------
    print("--- 1. Exact Baselines (Offline Build vs. Online Query Latency) ---")
    tracemalloc.start()
    t0 = time.perf_counter()
    S_exact = CustomItemSimilarity.adjusted_cosine_similarity(R_train)
    t_exact = time.perf_counter() - t0
    mem_exact = tracemalloc.get_traced_memory()[1] / (1024 * 1024)
    tracemalloc.stop()

    tracemalloc.start()
    t0 = time.perf_counter()
    knn_baseline = ExactKNNBaseline(k_neighbors=20, metric="cosine")
    S_knn = knn_baseline.fit(R_train)
    t_knn = time.perf_counter() - t0
    mem_knn = tracemalloc.get_traced_memory()[1] / (1024 * 1024)
    tracemalloc.stop()

    rec_exact = ItemBasedCFRecommender(k_neighbors=20)
    rec_exact.fit(S_exact)
    rk_ex = evaluate_ranking_metrics_multi_n(rec_exact, R_train_dense, R_test_dense, sample_users, [5, 10, 20], seed=42)
    mae_ex, rmse_ex, cov_ex = evaluate_mae_with_fallback(rec_exact, R_train_dense, R_test_dense, sample_users, seed=42)

    print(f"Custom Exact Adj. Cosine : Build={t_exact:.4f}s | Query={rk_ex['query_ms_per_user']:.2f} ms/user | Peak Mem={mem_exact:.2f} MB | MAE={mae_ex:.4f} | RMSE={rmse_ex:.4f}")
    print(f"Scikit-Learn Exact k-NN  : Build={t_knn:.4f}s | Peak Mem={mem_knn:.2f} MB")

    surprise_base = SurpriseCFBaseline(k_neighbors=20)
    s_rmse, s_mae = surprise_base.fit_and_evaluate(R_train, R_test)
    if s_rmse is not None:
        print(f"Surprise KNNBasic (k=20) : MAE={s_mae:.4f} | RMSE={s_rmse:.4f}")
    print()

    # -------------------------------------------------------------------------
    # 2. Similarity Metric Comparison (Cosine vs. Adjusted Cosine vs. Pearson)
    # -------------------------------------------------------------------------
    print("--- 2. Similarity Function Comparison (Sarwar et al., 2001 Replication) ---")
    lsh_opt = MinHashLSHIndexer(num_hashes=256, num_bands=32, seed=42)
    tracemalloc.start()
    t0 = time.perf_counter()
    sig_opt = lsh_opt.generate_minhash_signatures(R_train)
    cand_opt = lsh_opt.get_candidate_pairs(sig_opt)
    t_lsh_opt = time.perf_counter() - t0
    mem_lsh_opt = tracemalloc.get_traced_memory()[1] / (1024 * 1024)
    tracemalloc.stop()
    reduction_opt = 100.0 * (1.0 - len(cand_opt) / total_pairs)

    sim_engines = {
        "Uncentered Cosine": CustomItemSimilarity.cosine_similarity(R_train),
        "Adjusted Cosine": S_exact,
        "Pearson Correlation": CustomItemSimilarity.pearson_similarity(R_train),
    }
    sim_comparison = []
    print(f"{'Similarity Engine':<22} | {'Mode':<8} | {'MAE':<7} | {'RMSE':<7} | {'P@10':<7} | {'R@10':<7} | {'MAP@10':<7}")
    print("-" * 78)
    for sim_name, S_mat in sim_engines.items():
        for mode, mat in [("Exact", S_mat), ("LSH-256", lsh_opt.filter_similarity_matrix(S_mat, cand_opt))]:
            rec_m = ItemBasedCFRecommender(k_neighbors=20)
            rec_m.fit(mat)
            mae_v, rmse_v, _ = evaluate_mae_with_fallback(rec_m, R_train_dense, R_test_dense, sample_users, seed=42)
            rk_v = evaluate_ranking_metrics_multi_n(rec_m, R_train_dense, R_test_dense, sample_users, [10], seed=42)
            sim_comparison.append({
                "similarity": sim_name, "mode": mode, "mae": mae_v, "rmse": rmse_v,
                "p@10": rk_v["p@10"], "r@10": rk_v["r@10"], "map@10": rk_v["map@10"],
            })
            print(f"{sim_name:<22} | {mode:<8} | {mae_v:.4f}  | {rmse_v:.4f}  | {rk_v['p@10']:.4f}  | {rk_v['r@10']:.4f}  | {rk_v['map@10']:.4f}")
    print()

    # -------------------------------------------------------------------------
    # 3. Top-N Ranking Evaluation Across N in {5, 10, 20} + Query Latency
    # -------------------------------------------------------------------------
    print("--- 3. Top-N Ranking Evaluation Across N in {5, 10, 20} (Optimal h=256, b=32) ---")
    S_lsh_opt = lsh_opt.filter_similarity_matrix(S_exact, cand_opt)
    rec_lsh_opt = ItemBasedCFRecommender(k_neighbors=20)
    rec_lsh_opt.fit(S_lsh_opt)
    rk_opt = evaluate_ranking_metrics_multi_n(rec_lsh_opt, R_train_dense, R_test_dense, sample_users, [5, 10, 20], seed=42)
    mae_opt, rmse_opt, cov_opt = evaluate_mae_with_fallback(rec_lsh_opt, R_train_dense, R_test_dense, sample_users, seed=42)

    print(f"LSH Build Time: {t_lsh_opt:.4f}s | Query Latency: {rk_opt['query_ms_per_user']:.2f} ms/user | Peak Mem: {mem_lsh_opt:.2f} MB | Reduction: {reduction_opt:.2f}%")
    for n in [5, 10, 20]:
        print(
            f"  N={n:<2} -> Exact: P@{n}={rk_ex[f'p@{n}']:.4f}, R@{n}={rk_ex[f'r@{n}']:.4f}, MAP@{n}={rk_ex[f'map@{n}']:.4f} | "
            f"LSH: P@{n}={rk_opt[f'p@{n}']:.4f}, R@{n}={rk_opt[f'r@{n}']:.4f}, MAP@{n}={rk_opt[f'map@{n}']:.4f}"
        )
    print()

    # -------------------------------------------------------------------------
    # 4. 5-Fold Cross-Validation (Exact vs. Optimal LSH)
    # -------------------------------------------------------------------------
    print("--- 4. 5-Fold Cross-Validation (MovieLens 100K) ---")
    cv_results = run_5fold_cross_validation(loader, sample_users=sample_users, seed=42)
    ex_cv, lsh_cv = cv_results["exact"], cv_results["lsh_256_32"]
    print(f"Exact Adj. Cosine (5-Fold): MAE={ex_cv['mae_mean']:.4f} ± {ex_cv['mae_std']:.4f} | RMSE={ex_cv['rmse_mean']:.4f} ± {ex_cv['rmse_std']:.4f} | P@10={ex_cv['p10_mean']:.4f} ± {ex_cv['p10_std']:.4f} | R@10={ex_cv['r10_mean']:.4f} ± {ex_cv['r10_std']:.4f}")
    print(f"LSH (h=256, b=32) (5-Fold): MAE={lsh_cv['mae_mean']:.4f} ± {lsh_cv['mae_std']:.4f} | RMSE={lsh_cv['rmse_mean']:.4f} ± {lsh_cv['rmse_std']:.4f} | P@10={lsh_cv['p10_mean']:.4f} ± {lsh_cv['p10_std']:.4f} | R@10={lsh_cv['r10_mean']:.4f} ± {lsh_cv['r10_std']:.4f} | Red={lsh_cv['reduction_mean']:.2f}%")
    print()

    # -------------------------------------------------------------------------
    # 5. 5-Seed Randomized LSH Stability Check
    # -------------------------------------------------------------------------
    seeds = [42, 100, 2026, 7, 99]
    print(f"--- 5. Multi-Seed Randomized LSH Stability Check (Seeds: {seeds}) ---")
    stability_results = run_multiseed_stability_analysis(R_train, R_test, S_exact, seeds=seeds, output_dir=output_dir, sample_users=sample_users)
    for row in stability_results:
        print(
            f"{row['label']:<28} | Red={row['reduction_mean']:6.2f}±{row['reduction_std']:4.2f}% | "
            f"P@10={row['precision_mean']:.4f}±{row['precision_std']:.4f} | R@10={row['recall_mean']:.4f}±{row['recall_std']:.4f} | "
            f"Time={row['time_mean']:.3f}s | Mem={row['mem_mean']:.2f}MB"
        )
    print()

    # -------------------------------------------------------------------------
    # 6. Neighborhood Size k Sweep (MAE & RMSE) + Hyperparameter Grid Sweep
    # -------------------------------------------------------------------------
    print("--- 6. Neighborhood Size k Sweep (MAE & RMSE Across k in {5, 10, 20, 30, 50}) ---")
    mae_results = run_mae_neighborhood_sweep(R_train, R_test, S_exact, output_dir=output_dir, sample_users=sample_users, seed=42)
    for row in mae_results:
        print(
            f"k={row['k']:<2} | Exact MAE={row['mae_exact_adj']:.4f} (RMSE={row['rmse_exact_adj']:.4f}) | "
            f"Sklearn MAE={row['mae_sklearn_knn']:.4f} | LSH(256,32) MAE={row['mae_lsh_256_32']:.4f} (Cov={row['cov_lsh_256_32']:.1f}%)"
        )
    print()

    sweep_results = []
    if not skip_plots:
        print("--- 7. Full 12-Configuration LSH Parameter Grid Sweep ---")
        sweep_results = run_lsh_parameter_sweep(R_train, R_test, S_exact, output_dir=output_dir, sample_users=sample_users, seed=42)

    scaling_results = []
    if not skip_1m:
        print("--- 8. Dataset Scaling Benchmark (MovieLens 100K vs. MovieLens 1M) ---")
        try:
            scaling_results = run_dataset_scaling_benchmark(loader, output_dir=output_dir, sample_users=sample_users, seed=42)
            for srow in scaling_results:
                print(
                    f"{srow['dataset'].upper():<4} ({srow['total_pairs']:,} pairs) -> "
                    f"Exact: {srow['exact_time_s']:.3f}s / {srow['exact_mem_mb']:.2f}MB | "
                    f"LSH: {srow['lsh_time_s']:.3f}s / {srow['lsh_mem_mb']:.2f}MB ({srow['reduction']:.2f}% pruned)"
                )
        except Exception as exc:
            print(f"Skipping MovieLens 1M scaling benchmark ({exc}).")

    os.makedirs(output_dir, exist_ok=True)
    summary_payload = {
        "dataset": {"users": int(n_users), "items": int(n_items), "train_nnz": int(R_train.nnz), "total_pairs": int(total_pairs)},
        "exact_baseline": {"build_s": t_exact, "query_ms_per_user": rk_ex["query_ms_per_user"], "memory_mb": mem_exact, "ranking": rk_ex, "mae_20": mae_ex, "rmse_20": rmse_ex},
        "lsh_optimal": {"build_s": t_lsh_opt, "query_ms_per_user": rk_opt["query_ms_per_user"], "memory_mb": mem_lsh_opt, "reduction": reduction_opt, "ranking": rk_opt, "mae_20": mae_opt, "rmse_20": rmse_opt},
        "similarity_comparison": sim_comparison,
        "five_fold_cv": cv_results,
        "multiseed_stability": stability_results,
        "mae_neighborhood_sweep": mae_results,
        "hyperparameter_sweep": sweep_results,
        "dataset_scaling_100k_1m": scaling_results,
    }
    with open(os.path.join(output_dir, "benchmark_summary.json"), "w", encoding="utf-8") as jf:
        json.dump(summary_payload, jf, indent=2)

    print(f"\nAll benchmarks and figures saved to: {os.path.abspath(output_dir)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DS8001 LSH-Accelerated IBCF Benchmark Runner")
    parser.add_argument("--sample-users", type=int, default=100, help="Number of randomly sampled test users")
    parser.add_argument("--output-dir", type=str, default="./figures", help="Output directory for figures & JSON")
    parser.add_argument("--skip-plots", action="store_true", help="Skip 12-config grid sweep plots")
    parser.add_argument("--skip-1m", action="store_true", help="Skip MovieLens 1M scaling download/benchmark")
    args = parser.parse_args()

    run_experiments(sample_users=args.sample_users, output_dir=args.output_dir, skip_plots=args.skip_plots, skip_1m=args.skip_1m)