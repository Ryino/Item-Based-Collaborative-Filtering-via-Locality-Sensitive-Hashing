import os
import time
import tracemalloc
from typing import Dict, List, Tuple
import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import csr_matrix

from src.data_loader import MovieLensDataLoader
from src.similarity import CustomItemSimilarity
from src.lsh import MinHashLSHIndexer
from src.recommender import ItemBasedCFRecommender
from src.metrics import Evaluator
from baselines.exact_knn import ExactKNNBaseline


def get_random_active_users(R_test_dense: np.ndarray, sample_users: int = 100, seed: int = 42) -> np.ndarray:
    """Returns a reproducible random sample of users who have at least one test rating."""
    active_users = np.where((R_test_dense > 0).sum(axis=1) > 0)[0]
    rng = np.random.default_rng(seed)
    n_select = min(sample_users, len(active_users))
    return rng.choice(active_users, size=n_select, replace=False)


def evaluate_mae_with_fallback(
    recommender: ItemBasedCFRecommender,
    R_train_dense: np.ndarray,
    R_test_dense: np.ndarray,
    sample_users: int = 100,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Computes MAE, RMSE, and direct neighbor coverage (%) on randomly sampled active test users."""
    y_true_list: List[float] = []
    y_pred_list: List[float] = []
    direct_preds = 0
    total_preds = 0

    non_zero_global = R_train_dense[R_train_dense > 0]
    global_mean = float(np.mean(non_zero_global)) if len(non_zero_global) > 0 else 3.0
    sampled_users = get_random_active_users(R_test_dense, sample_users=sample_users, seed=seed)

    for u in sampled_users:
        test_items = np.where(R_test_dense[u] > 0)[0]
        user_train = R_train_dense[u]
        rated_mask = user_train > 0
        user_mean = float(np.mean(user_train[rated_mask])) if np.any(rated_mask) else global_mean

        for item_idx in test_items:
            pred = recommender.predict_rating(user_train, int(item_idx))
            total_preds += 1
            if pred > 0:
                direct_preds += 1
            else:
                pred = user_mean
            y_true_list.append(float(R_test_dense[u, item_idx]))
            y_pred_list.append(float(pred))

    y_true_arr = np.array(y_true_list, dtype=np.float32)
    y_pred_arr = np.array(y_pred_list, dtype=np.float32)
    return (
        Evaluator.mae(y_true_arr, y_pred_arr),
        Evaluator.rmse(y_true_arr, y_pred_arr),
        100.0 * direct_preds / max(total_preds, 1),
    )


def evaluate_ranking_metrics_multi_n(
    recommender: ItemBasedCFRecommender,
    R_train_dense: np.ndarray,
    R_test_dense: np.ndarray,
    sample_users: int = 100,
    n_values: List[int] = None,
    seed: int = 42,
) -> Dict[str, float]:
    """Evaluates P@N, R@N, MAP@N across N in {5, 10, 20} and measures online query latency (ms/user)."""
    if n_values is None:
        n_values = [5, 10, 20]
    max_n = max(n_values)
    sampled_users = get_random_active_users(R_test_dense, sample_users=sample_users, seed=seed)

    metrics_acc = {n: {"p": [], "r": [], "map": []} for n in n_values}
    t_q0 = time.perf_counter()
    for u in sampled_users:
        actual_items = set(np.where(R_test_dense[u] > 0)[0])
        top_items = [item for item, _ in recommender.recommend_top_n(R_train_dense[u], top_n=max_n)]
        for n in n_values:
            metrics_acc[n]["p"].append(Evaluator.precision_at_k(top_items, actual_items, k=n))
            metrics_acc[n]["r"].append(Evaluator.recall_at_k(top_items, actual_items, k=n))
            metrics_acc[n]["map"].append(Evaluator.average_precision_at_k(top_items, actual_items, k=n))
    total_query_s = time.perf_counter() - t_q0

    summary: Dict[str, float] = {
        "query_total_s": float(total_query_s),
        "query_ms_per_user": float(1000.0 * total_query_s / max(len(sampled_users), 1)),
    }
    for n in n_values:
        summary[f"p@{n}"] = float(np.mean(metrics_acc[n]["p"]))
        summary[f"r@{n}"] = float(np.mean(metrics_acc[n]["r"]))
        summary[f"map@{n}"] = float(np.mean(metrics_acc[n]["map"]))
    return summary


def run_lsh_parameter_sweep(
    R_train: csr_matrix,
    R_test: csr_matrix,
    S_exact: np.ndarray,
    output_dir: str = "./figures",
    sample_users: int = 100,
    seed: int = 42,
) -> List[Dict]:
    """Sweeps (h, b) LSH configurations and saves Figure 1 and Figure 2."""
    os.makedirs(output_dir, exist_ok=True)
    _, n_items = R_train.shape
    R_train_dense = R_train.toarray()
    R_test_dense = R_test.toarray()

    rec_exact = ItemBasedCFRecommender(k_neighbors=20)
    rec_exact.fit(S_exact)
    base_metrics = evaluate_ranking_metrics_multi_n(rec_exact, R_train_dense, R_test_dense, sample_users, [10], seed)
    baseline_rec = base_metrics["r@10"]

    configs = [
        (32, 8), (32, 16),
        (64, 8), (64, 16), (64, 32),
        (128, 8), (128, 16), (128, 32), (128, 64),
        (256, 16), (256, 32), (256, 64),
    ]
    total_pairs = n_items * (n_items - 1) // 2
    results: List[Dict] = []

    for num_hashes, num_bands in configs:
        tracemalloc.start()
        t0 = time.perf_counter()
        lsh = MinHashLSHIndexer(num_hashes=num_hashes, num_bands=num_bands, seed=seed)
        sig_matrix = lsh.generate_minhash_signatures(R_train)
        candidate_pairs = lsh.get_candidate_pairs(sig_matrix)
        t_elapsed = time.perf_counter() - t0
        mem_peak = tracemalloc.get_traced_memory()[1] / (1024 * 1024)
        tracemalloc.stop()

        reduction = 100.0 * (1.0 - len(candidate_pairs) / total_pairs)
        S_lsh = lsh.filter_similarity_matrix(S_exact, candidate_pairs)
        rec_lsh = ItemBasedCFRecommender(k_neighbors=20)
        rec_lsh.fit(S_lsh)
        m = evaluate_ranking_metrics_multi_n(rec_lsh, R_train_dense, R_test_dense, sample_users, [10], seed)

        results.append({
            "h": num_hashes,
            "b": num_bands,
            "r": num_hashes // num_bands,
            "candidates": len(candidate_pairs),
            "reduction": reduction,
            "precision": m["p@10"],
            "recall": m["r@10"],
            "map": m["map@10"],
            "query_ms": m["query_ms_per_user"],
            "time": t_elapsed,
            "mem": mem_peak,
        })

    # Figure 1: Scatter Plot (Search Space Reduction vs. Recall@10)
    plt.figure(figsize=(10, 6), dpi=300)
    colors = {32: "#1f77b4", 64: "#ff7f0e", 128: "#2ca02c", 256: "#d62728"}
    markers = {32: "o", 64: "s", 128: "^", 256: "D"}

    for h_val in [32, 64, 128, 256]:
        sub = [r for r in results if r["h"] == h_val]
        plt.scatter(
            [r["reduction"] for r in sub],
            [r["recall"] for r in sub],
            color=colors[h_val],
            marker=markers[h_val],
            s=75,
            label=f"h = {h_val} hashes",
            zorder=5,
        )

    plt.axhline(
        y=baseline_rec,
        color="#d9534f",
        linestyle="--",
        linewidth=1.5,
        label=f"Exact Baseline Recall ({baseline_rec:.4f})",
        zorder=3,
    )

    offsets = {
        (32, 8): (8, -2),
        (32, 16): (-45, -14),
        (64, 8): (-58, -12),
        (64, 16): (8, 2),
        (64, 32): (8, 4),
        (128, 8): (-62, -12),
        (128, 16): (8, -4),
        (128, 32): (-62, 4),
        (128, 64): (8, 4),
        (256, 16): (8, 6),
        (256, 32): (8, -4),
        (256, 64): (-62, -4),
    }
    for r in results:
        dx, dy = offsets.get((r["h"], r["b"]), (8, 4))
        plt.annotate(
            f"b={r['b']} (r={r['r']})",
            (r["reduction"], r["recall"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.5,
            fontweight="bold",
            alpha=0.88,
            arrowprops=dict(arrowstyle="-", color="gray", lw=0.5, alpha=0.5) if abs(dx) > 20 or abs(dy) > 10 else None,
        )

    plt.title("Search Space Reduction (%) vs. Recommendation Recall@10", fontsize=12, fontweight="bold", pad=12)
    plt.xlabel("Search Space Reduction (%)", fontsize=10, fontweight="bold")
    plt.ylabel("Recall@10", fontsize=10, fontweight="bold")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.xlim(86, 101.4)
    plt.ylim(-0.005, max(0.08, max(r["recall"] for r in results) + 0.01))
    plt.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig1_search_reduction_vs_recall.png"))
    plt.close()

    # Figure 2: Dual-Axis Bar Chart (Indexing Time & Peak Memory)
    fig, ax1 = plt.subplots(figsize=(10.5, 5.5), dpi=300)
    labels = [f"h={r['h']}, b={r['b']}" for r in results]
    times = [r["time"] for r in results]
    memories = [r["mem"] for r in results]
    x = np.arange(len(labels))
    width = 0.36

    c1, c2 = "#1B365D", "#5C768D"
    ax1.set_xlabel("LSH Hyperparameter Configuration (h=hashes, b=bands)", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Indexing Time (seconds)", color=c1, fontsize=10, fontweight="bold")
    ax1.bar(x - width / 2, times, width, label="Indexing Time (s)", color=c1, alpha=0.88)
    ax1.tick_params(axis="y", labelcolor=c1)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)

    ax2 = ax1.twinx()
    ax2.set_ylabel("Peak Memory (MB)", color=c2, fontsize=10, fontweight="bold")
    ax2.bar(x + width / 2, memories, width, label="Peak Memory (MB)", color=c2, alpha=0.88)
    ax2.tick_params(axis="y", labelcolor=c2)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, facecolor="white", fontsize=9)
    plt.title("LSH Indexing Execution Time & Memory Footprint across Configurations", fontsize=12, fontweight="bold", pad=12)
    fig.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig2_lsh_time_memory_scaling.png"))
    plt.close()

    return results


def run_mae_neighborhood_sweep(
    R_train: csr_matrix,
    R_test: csr_matrix,
    S_exact: np.ndarray,
    output_dir: str = "./figures",
    sample_users: int = 100,
    seed: int = 42,
) -> List[Dict]:
    """Replicates Sarwar et al. (2001) neighborhood sensitivity: MAE & RMSE across k in {5, 10, 20, 30, 50}."""
    os.makedirs(output_dir, exist_ok=True)
    R_train_dense = R_train.toarray()
    R_test_dense = R_test.toarray()
    k_values = [5, 10, 20, 30, 50]

    lsh_opt = MinHashLSHIndexer(num_hashes=256, num_bands=32, seed=seed)
    S_lsh_opt = lsh_opt.filter_similarity_matrix(S_exact, lsh_opt.get_candidate_pairs(lsh_opt.generate_minhash_signatures(R_train)))

    lsh_std = MinHashLSHIndexer(num_hashes=128, num_bands=16, seed=seed)
    S_lsh_std = lsh_std.filter_similarity_matrix(S_exact, lsh_std.get_candidate_pairs(lsh_std.generate_minhash_signatures(R_train)))

    mae_results: List[Dict] = []
    for k in k_values:
        rec_exact = ItemBasedCFRecommender(k_neighbors=k)
        rec_exact.fit(S_exact)
        mae_ex, rmse_ex, cov_ex = evaluate_mae_with_fallback(rec_exact, R_train_dense, R_test_dense, sample_users, seed)

        knn_base = ExactKNNBaseline(k_neighbors=k, metric="cosine")
        S_knn = knn_base.fit(R_train)
        rec_knn = ItemBasedCFRecommender(k_neighbors=k)
        rec_knn.fit(S_knn)
        mae_knn, rmse_knn, cov_knn = evaluate_mae_with_fallback(rec_knn, R_train_dense, R_test_dense, sample_users, seed)

        rec_opt = ItemBasedCFRecommender(k_neighbors=k)
        rec_opt.fit(S_lsh_opt)
        mae_opt, rmse_opt, cov_opt = evaluate_mae_with_fallback(rec_opt, R_train_dense, R_test_dense, sample_users, seed)

        rec_std = ItemBasedCFRecommender(k_neighbors=k)
        rec_std.fit(S_lsh_std)
        mae_std, rmse_std, cov_std = evaluate_mae_with_fallback(rec_std, R_train_dense, R_test_dense, sample_users, seed)

        mae_results.append({
            "k": k,
            "mae_exact_adj": mae_ex, "rmse_exact_adj": rmse_ex, "cov_exact_adj": cov_ex,
            "mae_sklearn_knn": mae_knn, "rmse_sklearn_knn": rmse_knn,
            "mae_lsh_256_32": mae_opt, "rmse_lsh_256_32": rmse_opt, "cov_lsh_256_32": cov_opt,
            "mae_lsh_128_16": mae_std, "rmse_lsh_128_16": rmse_std, "cov_lsh_128_16": cov_std,
        })

    plt.figure(figsize=(9.5, 5.5), dpi=300)
    ks = [r["k"] for r in mae_results]
    plt.plot(ks, [r["mae_exact_adj"] for r in mae_results], "o-", color="#1B365D", lw=2, label="Exact Adjusted Cosine (Custom)")
    plt.plot(ks, [r["mae_sklearn_knn"] for r in mae_results], "s--", color="#5C768D", lw=1.8, label="Exact Cosine k-NN (scikit-learn)")
    plt.plot(ks, [r["mae_lsh_256_32"] for r in mae_results], "D-", color="#D9534F", lw=2, label="LSH-Filtered Adj. Cosine (h=256, b=32)")
    plt.plot(ks, [r["mae_lsh_128_16"] for r in mae_results], "^:", color="#2CA02C", lw=1.8, label="LSH-Filtered Adj. Cosine (h=128, b=16)")

    plt.title("Prediction MAE Across Neighborhood Size k (Sarwar et al., 2001 Replication)", fontsize=11.5, fontweight="bold", pad=12)
    plt.xlabel("Neighborhood Size (k)", fontsize=10, fontweight="bold")
    plt.ylabel("Mean Absolute Error (MAE)", fontsize=10, fontweight="bold")
    plt.xticks(ks)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="best", frameon=True, facecolor="white", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig3_mae_vs_neighborhood_k.png"))
    plt.close()

    return mae_results


def run_multiseed_stability_analysis(
    R_train: csr_matrix,
    R_test: csr_matrix,
    S_exact: np.ndarray,
    seeds: List[int] = None,
    output_dir: str = "./figures",
    sample_users: int = 100,
) -> List[Dict]:
    """Evaluates randomized MinHash/LSH stability across multiple independent random seeds."""
    os.makedirs(output_dir, exist_ok=True)
    if seeds is None:
        seeds = [42, 100, 2026, 7, 99]

    _, n_items = R_train.shape
    total_pairs = n_items * (n_items - 1) // 2
    R_train_dense = R_train.toarray()
    R_test_dense = R_test.toarray()

    target_configs = [
        (32, 8, "Lightweight (h=32, b=8, r=4)"),
        (128, 16, "Balanced (h=128, b=16, r=8)"),
        (256, 32, "Optimal (h=256, b=32, r=8)"),
    ]
    stability_summary: List[Dict] = []

    for h, b, label in target_configs:
        reds, precs, recs, maps, times, mems = [], [], [], [], [], []
        for s in seeds:
            tracemalloc.start()
            t0 = time.perf_counter()
            lsh = MinHashLSHIndexer(num_hashes=h, num_bands=b, seed=s)
            sig = lsh.generate_minhash_signatures(R_train)
            cands = lsh.get_candidate_pairs(sig)
            elapsed = time.perf_counter() - t0
            peak_mb = tracemalloc.get_traced_memory()[1] / (1024 * 1024)
            tracemalloc.stop()

            red = 100.0 * (1.0 - len(cands) / total_pairs)
            S_lsh = lsh.filter_similarity_matrix(S_exact, cands)
            rec_model = ItemBasedCFRecommender(k_neighbors=20)
            rec_model.fit(S_lsh)
            m = evaluate_ranking_metrics_multi_n(rec_model, R_train_dense, R_test_dense, sample_users, [10], seed=42)

            reds.append(red)
            precs.append(m["p@10"])
            recs.append(m["r@10"])
            maps.append(m["map@10"])
            times.append(elapsed)
            mems.append(peak_mb)

        stability_summary.append({
            "label": label, "h": h, "b": b, "r": h // b, "num_seeds": len(seeds),
            "reduction_mean": float(np.mean(reds)), "reduction_std": float(np.std(reds)),
            "precision_mean": float(np.mean(precs)), "precision_std": float(np.std(precs)),
            "recall_mean": float(np.mean(recs)), "recall_std": float(np.std(recs)),
            "map_mean": float(np.mean(maps)), "map_std": float(np.std(maps)),
            "time_mean": float(np.mean(times)), "time_std": float(np.std(times)),
            "mem_mean": float(np.mean(mems)), "mem_std": float(np.std(mems)),
        })

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), dpi=300)
    short_labels = [f"h={r['h']}, b={r['b']}\n(r={r['r']})" for r in stability_summary]
    x = np.arange(len(short_labels))
    width = 0.34

    axes[0].bar(x - width / 2, [r["precision_mean"] for r in stability_summary], width, yerr=[r["precision_std"] for r in stability_summary], capsize=4, color="#1B365D", label="Precision@10")
    axes[0].bar(x + width / 2, [r["recall_mean"] for r in stability_summary], width, yerr=[r["recall_std"] for r in stability_summary], capsize=4, color="#D9534F", label="Recall@10")
    axes[0].set_title(f"Ranking Quality Stability ({len(seeds)} Random Seeds)", fontsize=10.5, fontweight="bold")
    axes[0].set_ylabel("Score (Mean ± 1 SD)", fontsize=9.5, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_labels, fontsize=8.5)
    axes[0].grid(True, axis="y", linestyle=":", alpha=0.6)
    axes[0].legend(fontsize=8.5)

    ax_r2 = axes[1].twinx()
    axes[1].bar(x - width / 2, [r["time_mean"] for r in stability_summary], width, yerr=[r["time_std"] for r in stability_summary], capsize=4, color="#2CA02C", label="Indexing Time (s)")
    ax_r2.bar(x + width / 2, [r["mem_mean"] for r in stability_summary], width, yerr=[r["mem_std"] for r in stability_summary], capsize=4, color="#5C768D", label="Peak Memory (MB)")
    axes[1].set_title(f"Runtime & Memory Stability ({len(seeds)} Random Seeds)", fontsize=10.5, fontweight="bold")
    axes[1].set_ylabel("Indexing Time (s)", color="#2CA02C", fontsize=9.5, fontweight="bold")
    ax_r2.set_ylabel("Peak Memory (MB)", color="#5C768D", fontsize=9.5, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short_labels, fontsize=8.5)
    axes[1].grid(True, axis="y", linestyle=":", alpha=0.6)

    h1, l1 = axes[1].get_legend_handles_labels()
    h2, l2 = ax_r2.get_legend_handles_labels()
    axes[1].legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.5)

    fig.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig4_multiseed_stability.png"))
    plt.close()
    return stability_summary


def run_5fold_cross_validation(
    loader: MovieLensDataLoader,
    sample_users: int = 100,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    """Executes 5-Fold Cross-Validation comparing Exact Adjusted Cosine vs. Optimal LSH (h=256, b=32)."""
    folds = loader.load_kfold_splits(n_splits=5, seed=seed, dataset="100k")
    exact_stats = {"mae": [], "rmse": [], "p10": [], "r10": []}
    lsh_stats = {"mae": [], "rmse": [], "p10": [], "r10": [], "reduction": []}

    for fold_idx, (R_tr, R_te, _, n_items) in enumerate(folds):
        total_pairs = n_items * (n_items - 1) // 2
        R_tr_d = R_tr.toarray()
        R_te_d = R_te.toarray()

        S_ex = CustomItemSimilarity.adjusted_cosine_similarity(R_tr)
        rec_ex = ItemBasedCFRecommender(k_neighbors=20)
        rec_ex.fit(S_ex)
        mae_e, rmse_e, _ = evaluate_mae_with_fallback(rec_ex, R_tr_d, R_te_d, sample_users, seed=seed + fold_idx)
        rk_e = evaluate_ranking_metrics_multi_n(rec_ex, R_tr_d, R_te_d, sample_users, [10], seed=seed + fold_idx)
        exact_stats["mae"].append(mae_e)
        exact_stats["rmse"].append(rmse_e)
        exact_stats["p10"].append(rk_e["p@10"])
        exact_stats["r10"].append(rk_e["r@10"])

        lsh = MinHashLSHIndexer(num_hashes=256, num_bands=32, seed=seed + fold_idx)
        cands = lsh.get_candidate_pairs(lsh.generate_minhash_signatures(R_tr))
        S_lsh = lsh.filter_similarity_matrix(S_ex, cands)
        rec_l = ItemBasedCFRecommender(k_neighbors=20)
        rec_l.fit(S_lsh)
        mae_l, rmse_l, _ = evaluate_mae_with_fallback(rec_l, R_tr_d, R_te_d, sample_users, seed=seed + fold_idx)
        rk_l = evaluate_ranking_metrics_multi_n(rec_l, R_tr_d, R_te_d, sample_users, [10], seed=seed + fold_idx)
        lsh_stats["mae"].append(mae_l)
        lsh_stats["rmse"].append(rmse_l)
        lsh_stats["p10"].append(rk_l["p@10"])
        lsh_stats["r10"].append(rk_l["r@10"])
        lsh_stats["reduction"].append(100.0 * (1.0 - len(cands) / total_pairs))

    return {
        "exact": {f"{k}_mean": float(np.mean(v)) for k, v in exact_stats.items()}
        | {f"{k}_std": float(np.std(v)) for k, v in exact_stats.items()},
        "lsh_256_32": {f"{k}_mean": float(np.mean(v)) for k, v in lsh_stats.items()}
        | {f"{k}_std": float(np.std(v)) for k, v in lsh_stats.items()},
    }


def run_dataset_scaling_benchmark(
    loader: MovieLensDataLoader,
    output_dir: str = "./figures",
    sample_users: int = 100,
    seed: int = 42,
) -> List[Dict]:
    """Benchmarks sub-quadratic scaling across MovieLens 100K (1.41M pairs) vs. MovieLens 1M (6.87M pairs)."""
    os.makedirs(output_dir, exist_ok=True)
    scaling_rows: List[Dict] = []

    for ds_name, label in [("100k", "MovieLens 100K\n(943u × 1,682i)"), ("1m", "MovieLens 1M\n(6,040u × 3,706i)")]:
        R_tr, R_te, n_u, n_i = loader.load_user_item_matrix(test_ratio=0.2, seed=seed, dataset=ds_name)
        total_pairs = n_i * (n_i - 1) // 2

        tracemalloc.start()
        t0 = time.perf_counter()
        S_ex = CustomItemSimilarity.adjusted_cosine_similarity(R_tr)
        t_ex = time.perf_counter() - t0
        mem_ex = tracemalloc.get_traced_memory()[1] / (1024 * 1024)
        tracemalloc.stop()

        tracemalloc.start()
        t0 = time.perf_counter()
        lsh = MinHashLSHIndexer(num_hashes=256, num_bands=32, seed=seed)
        sig = lsh.generate_minhash_signatures(R_tr)
        cands = lsh.get_candidate_pairs(sig)
        t_lsh = time.perf_counter() - t0
        mem_lsh = tracemalloc.get_traced_memory()[1] / (1024 * 1024)
        tracemalloc.stop()

        reduction = 100.0 * (1.0 - len(cands) / total_pairs)
        scaling_rows.append({
            "dataset": ds_name,
            "label": label,
            "users": int(n_u),
            "items": int(n_i),
            "total_pairs": int(total_pairs),
            "candidates": int(len(cands)),
            "reduction": float(reduction),
            "exact_time_s": float(t_ex),
            "exact_mem_mb": float(mem_ex),
            "lsh_time_s": float(t_lsh),
            "lsh_mem_mb": float(mem_lsh),
        })

    # Figure 5: Dataset Scaling Comparison (100K vs 1M)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), dpi=300)
    x = np.arange(len(scaling_rows))
    width = 0.34
    xlabels = [r["label"] for r in scaling_rows]

    axes[0].bar(x - width / 2, [r["exact_mem_mb"] for r in scaling_rows], width, color="#1B365D", label="Exact Dense Matrix")
    axes[0].bar(x + width / 2, [r["lsh_mem_mb"] for r in scaling_rows], width, color="#D9534F", label="LSH Index (h=256, b=32)")
    axes[0].set_title("Peak Memory Scaling (100K vs. 1M)", fontsize=10.5, fontweight="bold")
    axes[0].set_ylabel("Peak Memory (MB)", fontsize=9.5, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(xlabels, fontsize=8.5)
    axes[0].grid(True, axis="y", linestyle=":", alpha=0.6)
    axes[0].legend(fontsize=8.5)

    axes[1].bar(x - width / 2, [r["exact_time_s"] for r in scaling_rows], width, color="#1B365D", label="Exact Build Time (s)")
    axes[1].bar(x + width / 2, [r["lsh_time_s"] for r in scaling_rows], width, color="#2CA02C", label="LSH Index Time (s)")
    axes[1].set_title("Build / Indexing Time Scaling (100K vs. 1M)", fontsize=10.5, fontweight="bold")
    axes[1].set_ylabel("Execution Time (seconds)", fontsize=9.5, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(xlabels, fontsize=8.5)
    axes[1].grid(True, axis="y", linestyle=":", alpha=0.6)
    axes[1].legend(fontsize=8.5)

    fig.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig5_dataset_scaling_100k_vs_1m.png"))
    plt.close()
    return scaling_rows