# DS8001: Scalability and Performance Analysis of Item-Based Collaborative Filtering via Locality-Sensitive Hashing

## Project Overview
This repository implements and benchmarks a sub-quadratic **Item-Based Collaborative Filtering (IBCF)** pipeline accelerated via **MinHash** and **Locality-Sensitive Hashing (LSH)** banding. Building upon [Sarwar et al. (2001)](https://dl.acm.org/doi/10.1145/371920.372071) and [Leskovec et al. (2020)](http://www.mmds.org/), the system avoids the $O(|I|^2 \cdot |U|)$ all-pairs similarity bottleneck by pruning low-overlap item pairs prior to similarity evaluation.

### Key Empirical Highlights
- **Search Space Pruning:** Achieves **99.91% candidate pair reduction** on MovieLens 100K ($1,221$ evaluated pairs out of $1,413,721$) and **99.99% reduction** on MovieLens 1M ($548$ pairs out of $6,865,365$) at $h=256, b=32$ ($r=8$).
- **Peak Memory Scaling:** Reduces peak RAM by **7.71×** on MovieLens 100K ($46.02\text{ MB} \rightarrow 5.97\text{ MB}$) and **17.74×** on MovieLens 1M ($448.39\text{ MB} \rightarrow 25.28\text{ MB}$).
- **Online Query Latency:** Cuts per-user Top-$N$ recommendation query latency by **2.97×** ($41.88\text{ ms/user} \rightarrow 14.09\text{ ms/user}$).
- **Top-$N$ Ranking Gains:** More than doubles Top-10 ranking quality over exact dense similarity ($\text{Precision@10} = 0.1260$ vs. $0.0600$; $\text{Recall@10} = 0.0491$ vs. $0.0170$; $\text{MAP@10} = 0.0716$ vs. $0.0234$) and holds consistently across **5-fold cross-validation** and **5 independent random seeds**.

---

## Repository Structure
```text
ds8001-lsh-recommender/
│
├── data/                                   # Auto-downloaded MovieLens 100K & 1M datasets
├── figures/                                # Generated high-DPI plots & JSON benchmark log
│   ├── fig1_search_reduction_vs_recall.png
│   ├── fig2_lsh_time_memory_scaling.png
│   ├── fig3_mae_vs_neighborhood_k.png
│   ├── fig4_multiseed_stability.png
│   ├── fig5_dataset_scaling_100k_vs_1m.png
│   └── benchmark_summary.json
│
├── src/                                    # Custom algorithmic implementations
│   ├── __init__.py
│   ├── data_loader.py                      # MovieLens 100K & 1M loader, 80/20 & 5-fold CV splits
│   ├── similarity.py                       # Vectorized Cosine, Adjusted Cosine, & Pearson metrics
│   ├── lsh.py                              # Universal MinHash signatures & LSH band bucketing
│   ├── recommender.py                      # Top-k neighborhood rating & Top-N ranking engine
│   ├── metrics.py                          # MAE, RMSE, Precision@N, Recall@N, MAP@N evaluators
│   └── plots.py                            # Sweep runners, multi-seed, CV, & Matplotlib figures
│
├── baselines/                              # External reference library wrappers
│   ├── __init__.py
│   ├── exact_knn.py                        # Brute-force Cosine k-NN via scikit-learn
│   └── surprise_baseline.py                # Item-based KNNBasic via scikit-surprise
│
├── main.py                                 # End-to-end CLI benchmark & figure orchestrator
├── README.md                               # Setup, execution, and attribution documentation
└── requirements.txt                        # Python package dependencies
```

---

## Setup & Installation

### Requirements
- Python 3.11+
- Core packages: `numpy`, `scipy`, `scikit-learn`, `pandas`, `matplotlib`
- Optional baseline package: `scikit-surprise` (if C++ build tools are unavailable on Windows/Python 3.11+, `main.py` automatically catches `ImportError` and continues with the `scikit-learn` exact $k$-NN baseline)

```bash
# 1. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate

# 2. Install core dependencies
pip install numpy scipy scikit-learn pandas matplotlib

# 3. (Optional) Install scikit-surprise for additional baseline validation
pip install scikit-surprise
```

---

## Running the Benchmark Suite

Execute the full 8-stage experimental pipeline (auto-downloads MovieLens 100K and MovieLens 1M into `./data/` and saves all 5 figures plus `benchmark_summary.json` into `./figures/`):

```bash
python main.py
```

### Optional CLI Flags
| Flag | Default | Description |
| :--- | :--- | :--- |
| `--sample-users <int>` | `100` | Number of randomly sampled active test users evaluated per split |
| `--output-dir <path>` | `./figures` | Directory where PNG figures and `benchmark_summary.json` are saved |
| `--skip-plots` | `False` | Skips the 12-configuration $(h, b)$ hyperparameter sweep (`fig1` & `fig2`) |
| `--skip-1m` | `False` | Skips downloading/benchmarking MovieLens 1M (`fig5`) for fast offline runs |

Example fast run on MovieLens 100K only:
```bash
python main.py --skip-1m --sample-users 100
```

---

## Experimental Modules Executed by `main.py`
1. **Offline Build vs. Online Query Latency & Baselines:** Compares custom Exact Adjusted Cosine, `scikit-learn` `NearestNeighbors`, and `scikit-surprise` `KNNBasic` ($k=20$).
2. **Similarity Metric Comparison:** Evaluates Uncentered Cosine, Adjusted Cosine, and Pearson Correlation in both Exact and LSH ($h=256, b=32$) modes.
3. **Multi-Cutoff Top-$N$ Ranking:** Evaluates $\text{Precision@}N$, $\text{Recall@}N$, and $\text{MAP@}N$ across $N \in \{5, 10, 20\}$ alongside online query latency ($\text{ms/user}$).
4. **5-Fold Cross-Validation:** Evaluates generalization stability across 5 stratified/shuffled folds (`KFold(n_splits=5, shuffle=True, random_state=42)`).
5. **Multi-Seed Randomized LSH Stability:** Quantifies variance ($\text{Mean} \pm 1\text{ SD}$) across 5 independent random seeds (`[42, 100, 2026, 7, 99]`) and saves `fig4_multiseed_stability.png`.
6. **Sarwar et al. (2001) Neighborhood Sweep:** Evaluates MAE, RMSE, and direct neighbor coverage across $k \in \{5, 10, 20, 30, 50\}$ and saves `fig3_mae_vs_neighborhood_k.png`.
7. **12-Configuration LSH Grid Sweep:** Sweeps $h \in \{32, 64, 128, 256\}$ and $b \in \{8, 16, 32, 64\}$ ($r = h/b \in \{2, 4, 8, 16\}$) and saves `fig1_search_reduction_vs_recall.png` and `fig2_lsh_time_memory_scaling.png`.
8. **Dataset Scaling Benchmark (100K vs. 1M):** Measures memory and build-time scaling from $1.41\text{M}$ pairs (MovieLens 100K) to $6.87\text{M}$ pairs (MovieLens 1M) and saves `fig5_dataset_scaling_100k_vs_1m.png`.

---# Item-Based-Collaborative-Filtering-via-Locality-Sensitive-Hashing
