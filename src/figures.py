"""Report figures, drawn from results/benchmark_summary.json (python main.py --figures-only)."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "legend.fontsize": 8, "lines.linewidth": 2, "lines.markersize": 6,
    "figure.dpi": 150, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
    "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left",
})


def _save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, name + ".pdf"))
    fig.savefig(os.path.join(out, name + ".png"), dpi=220)
    plt.close(fig)


def fig_scurve(d, out):
    sc = {(s["h"], s["b"]): s for s in d["scurve"]}
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.2), sharey=True)
    for ax, key in zip(axes, [(128, 64), (32, 8), (128, 32), (256, 32)]):
        s = sc[key]; r, b = s["r"], s["b"]
        x = np.linspace(0, 1, 200)
        ax.plot(x, 1 - (1 - x ** r) ** b, color=BLUE, label="Theory 1-(1-s^r)^b")
        mid = (np.array(s["bin_left"]) + np.array(s["bin_right"])) / 2
        keep = np.array(s["bin_counts"]) >= 15
        ax.plot(mid[keep], np.array(s["measured"])[keep], "o", color=ORANGE, markersize=5,
                markeredgecolor="white", markeredgewidth=0.8, label="Measured (5 seeds)")
        ax.axvline(s["threshold"], color=INK2, lw=0.8, ls=":")
        ax.set_title(f"h={key[0]}, b={b}, r={r}", fontsize=8.5)
        ax.set_xlabel("Jaccard s"); ax.set_xlim(0, 1); ax.set_ylim(-0.03, 1.03)
    axes[0].set_ylabel("P(pair becomes candidate)")
    axes[0].legend(loc="lower right", fontsize=7, handlelength=1.2)
    fig.tight_layout(w_pad=0.6)
    _save(fig, out, "fig_scurve")


def fig_jaccard(d, out):
    e = d["jaccard"]
    edges, hist = np.array(e["hist_edges"]), np.array(e["hist"])
    fig, ax = plt.subplots(figsize=(6.4, 2.5))
    ax.bar(edges[:-1], np.maximum(hist, 0.8), width=np.diff(edges) * 0.9, align="edge", color=BLUE)
    ax.set_yscale("log"); ax.set_ylim(0.8, 3e6)
    ax.set_xlabel("Jaccard similarity of the two items' rater sets"); ax.set_ylabel("Item pairs (log scale)")
    for t, lab in [(0.125, "r=2, b=64\nt=0.13"), (0.42, "r=4, b=32\nt=0.42"), (0.648, "r=8, b=32\nt=0.65")]:
        ax.axvline(t, color=INK2, lw=1, ls="--")
        ax.text(t + 0.01, 6e5, lab, fontsize=7.5, color=INK2, va="top")
    ax.set_title("Most item pairs share few raters: 99%% of pairs have Jaccard < %.2f" % e["p99"])
    _save(fig, out, "fig_jaccard_distribution")


def fig_recall(d, out):
    rows = d["lsh_grid"]
    x = np.array([r["pct_pairs"] for r in rows])
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    ax.plot(x, [r["recall_jaccard"] for r in rows], "o", color=ORANGE, label="Top-20 Jaccard neighbours")
    ax.plot(x, [r["recall_adjcos"] for r in rows], "s", color=BLUE, label="Top-20 adjusted-cosine neighbours")
    for r in rows:
        if (r["h"], r["b"]) in [(256, 128), (128, 64), (64, 32), (32, 16), (256, 64), (32, 8)]:
            ax.annotate(f"({r['h']},{r['b']})", (r["pct_pairs"], r["recall_jaccard"]), xytext=(-4, 5),
                        textcoords="offset points", fontsize=6.5, color=INK2, ha="right")
    ax.set_xscale("log"); ax.set_ylim(0, 1)
    ax.set_xlabel("Item pairs evaluated (% of all pairs, log scale)"); ax.set_ylabel("Neighbour recall")
    ax.legend(loc="upper left")
    ax.set_title("LSH finds Jaccard neighbours, not adjusted-cosine ones")
    _save(fig, out, "fig_neighbour_recall")


def fig_build_cost(d, out):
    sets = [("build_cost_100k", "MovieLens 100K (1,682 items)")]
    if "build_cost_1m" in d:
        sets.append(("build_cost_1m", "MovieLens 1M (3,706 items)"))
    labels = [("exact_dense_adjusted_cosine", "Exact, dense (BLAS)"), ("exact_sparse_adjusted_cosine", "Exact, sparse product"),
              ("lsh_32_8", "LSH (32,8)"), ("lsh_128_32", "LSH (128,32)"), ("lsh_256_64", "LSH (256,64)"),
              ("lsh_128_64", "LSH (128,64)")]
    fig, axes = plt.subplots(2, len(sets), figsize=(7.0, 4.0), squeeze=False)
    for c, (key, title) in enumerate(sets):
        bc = d[key]
        labs = [(k, l) for k, l in labels if k in bc]
        y = np.arange(len(labs))[::-1]
        cols = [INK2 if k.startswith("exact") else BLUE for k, _ in labs]
        for r, (metric, xl, fmt) in enumerate([("time_s", "Build time (s, median)", "{:.3f}"),
                                               ("peak_mb", "Peak traced memory (MB)", "{:.0f}")]):
            ax = axes[r, c]
            vals = [bc[k][metric] for k, _ in labs]
            ax.barh(y, vals, color=cols, height=0.62)
            for yi, v in zip(y, vals):
                ax.text(v, yi, " " + fmt.format(v), va="center", fontsize=7, color=INK)
            ax.set_xlim(0, max(vals) * 1.3); ax.grid(axis="y", visible=False); ax.set_xlabel(xl)
            ax.set_yticks(y); ax.set_yticklabels([l for _, l in labs] if c == 0 else [])
            if r == 0:
                ax.set_title(title)
    fig.tight_layout(h_pad=1.0, w_pad=1.0)
    _save(fig, out, "fig_build_cost")


def fig_ranking(d, out):
    cv = d["cv"]
    sc = d.get("similarity_comparison", {})
    entries = []
    if "cosine_exact" in sc:
        entries.append(("Exact plain cosine (all pairs)", "cos"))
    entries += [("Exact adjusted cosine (all pairs)", "exact"), ("Exact adj. cosine + significance wt.", "exact_sigweight")]
    for h, b in [(32, 8), (64, 16), (128, 32), (256, 32), (256, 64), (128, 64), (256, 128)]:
        entries.append((f"LSH h={h}, b={b}  ({cv[f'lsh_{h}_{b}']['pct_pairs']['mean']:.2g}% of pairs)", f"lsh_{h}_{b}"))
    fig, ax = plt.subplots(figsize=(6.4, 3.5))
    y = np.arange(len(entries))[::-1]
    pop = cv["popularity"]["p@10"]["mean"]
    ax.axvline(pop, color=INK2, lw=1.2, ls="--")
    ax.text(pop - 0.003, y[-1] - 0.75, f"Popularity baseline {pop:.3f}", fontsize=7.5, color=INK2, ha="right")
    def vals(k):
        src = sc["cosine_exact"] if k == "cos" else cv[k]
        return src["p@10"]["mean"], src["sum_p@10"]["mean"]
    for yi, (lab, k) in zip(y, entries):
        va, vs = vals(k)
        ax.plot([va, vs], [yi, yi], color=GRID, lw=2.5, zorder=1)
        ax.plot(va, yi, "o", color=BLUE, markersize=7, zorder=2, label="Rank by predicted rating (original)" if yi == y[0] else None)
        ax.plot(vs, yi, "D", color=ORANGE, markersize=6.5, zorder=2, label="Rank by summed similarity (Deshpande & Karypis)" if yi == y[0] else None)
    ax.set_yticks(y); ax.set_yticklabels([e[0] for e in entries], fontsize=7.5)
    ax.set_xlabel("Precision@10 (mean of 5 folds, all users)")
    ax.set_xlim(0, max(0.3, max(vals(k)[1] for _, k in entries) + 0.03))
    ax.set_ylim(y[-1] - 1.1, y[0] + 0.6); ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.4, 1.01), ncol=2, fontsize=7.5)
    _save(fig, out, "fig_ranking_rule")


def fig_mae_tradeoff(d, out):
    cv = d["cv"]
    keys = [k for k in cv if k.startswith("lsh_")]
    pct = np.array([cv[k]["pct_pairs"]["mean"] for k in keys])
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5))
    ex = cv["exact"]["mae"]["mean"]
    axes[0].axhline(ex, color=INK2, ls="--", lw=1.2)
    axes[0].text(pct.min(), ex + 0.003, f"Exact {ex:.3f}", fontsize=7.5, color=INK2)
    axes[0].plot(pct, [cv[k]["mae"]["mean"] for k in keys], "o", color=BLUE)
    axes[0].set_ylabel("MAE (user-mean fallback)")
    axes[1].plot(pct, [cv[k]["coverage"]["mean"] for k in keys], "o", color=BLUE)
    axes[1].set_ylabel("Coverage (%)"); axes[1].set_ylim(-3, 103)
    for k, x_ in zip(keys, pct):
        h, b = k.split("_")[1:]
        if (int(h), int(b)) in [(256, 128), (128, 64), (32, 8), (256, 32), (128, 32)]:
            off = {(256, 128): (-2, -11), (128, 64): (-30, -11), (256, 32): (6, 4)}.get((int(h), int(b)), (4, -9))
            axes[1].annotate(f"({h},{b})", (x_, cv[k]["coverage"]["mean"]), xytext=off, textcoords="offset points",
                             fontsize=6.5, color=INK2)
    for ax in axes:
        ax.set_xscale("log"); ax.set_xlabel("Item pairs evaluated (% of all, log)")
    axes[0].set_title("MAE reaches exact level at r=2"); axes[1].set_title("…because coverage rises")
    fig.tight_layout(w_pad=1.5)
    _save(fig, out, "fig_mae_tradeoff")


def fig_mae_k(d, out):
    if "k_sweep" not in d:
        return
    ks = d["k_sweep"]; kk = [5, 10, 20, 30, 50]
    fig, ax = plt.subplots(figsize=(4.6, 2.7))
    for name, lab, col, mk in [("exact", "Exact adjusted cosine", INK2, "o"),
                               ("sklearn_knn", "scikit-learn cosine k-NN", AQUA, "^"),
                               ("lsh_256_128", "LSH (256,128)", BLUE, "s"),
                               ("lsh_128_64", "LSH (128,64)", ORANGE, "D")]:
        ax.plot(kk, [ks[name][str(k)]["mae"]["mean"] for k in kk], marker=mk, color=col, label=lab,
                ls="--" if name == "exact" else "-", zorder=3 if name == "exact" else 2)
    ax.set_xticks(kk); ax.set_xlabel("Neighbourhood size k"); ax.set_ylabel("MAE (5-fold mean)")
    ax.legend(fontsize=7); ax.set_title("Sarwar et al. replication: MAE across k")
    _save(fig, out, "fig_mae_vs_k")


def fig_similarity(d, out):
    sc = d["similarity_comparison"]
    metrics = [("cosine", "Cosine"), ("adjusted_cosine", "Adjusted cosine"), ("pearson", "Pearson")]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4))
    x = np.arange(3); w = 0.36
    for ax, key, yl in [(axes[0], "mae", "MAE (5-fold mean)"), (axes[1], "sum_p@10", "P@10, summed-similarity ranking")]:
        ex = [sc[f"{m}_exact"][key]["mean"] for m, _ in metrics]
        ls = [sc[f"{m}_lsh"][key]["mean"] for m, _ in metrics]
        ax.bar(x - w / 2 - 0.01, ex, w, color=INK2, label="Exact (all pairs)")
        ax.bar(x + w / 2 + 0.01, ls, w, color=BLUE, label="LSH (256,64)")
        for xi, v in zip(x - w / 2, ex):
            ax.text(xi, v, f"{v:.3f}", ha="center", va="bottom", fontsize=7)
        for xi, v in zip(x + w / 2, ls):
            ax.text(xi, v, f"{v:.3f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x); ax.set_xticklabels([l for _, l in metrics]); ax.set_ylabel(yl); ax.grid(axis="x", visible=False)
        lo = min(ex + ls)
        if key == "mae":
            ax.set_ylim(lo - 0.08, max(ex + ls) + 0.03)
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=7.5)
    axes[0].set_title("Rating error: adjusted cosine is best"); axes[1].set_title("Top-N: plain cosine is best")
    fig.tight_layout(w_pad=1.5)
    _save(fig, out, "fig_similarity_comparison")


def fig_scaling(d, out):
    sc = d["synthetic_scaling"]
    n = np.array([r["items"] for r in sc])
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
    dense = [r for r in sc if "exact_dense_s" in r]
    for ax, suf, yl in [(axes[0], "s", "Build time (s)"), (axes[1], "mb", "Peak traced memory (MB)")]:
        ax.plot([r["items"] for r in dense], [r[f"exact_dense_{suf}"] for r in dense], "o-", color=INK2, label="Exact, dense (BLAS)")
        ax.plot(n, [r[f"exact_sparse_{suf}"] for r in sc], "s-", color=ORANGE, label="Exact, sparse product")
        ax.plot(n, [r[f"lsh_{suf}"] for r in sc], "D-", color=BLUE, label="LSH pipeline (128,32)")
        ax.set_xscale("log", base=2); ax.set_yscale("log")
        ax.set_xticks(n); ax.set_xticklabels([f"{x // 1000}k" for x in n]); ax.minorticks_off()
        ax.set_xlabel("Items in synthetic catalogue (users = items/2)"); ax.set_ylabel(yl)
    axes[0].legend(loc="upper left", fontsize=7)
    axes[0].set_title("Time: sparse brute force stays fastest"); axes[1].set_title("Memory: LSH grows linearly")
    fig.tight_layout(w_pad=1.5)
    _save(fig, out, "fig_scaling")


def draw_all(results_path, out_dir):
    d = json.load(open(results_path))
    for f in (fig_scurve, fig_jaccard, fig_recall, fig_build_cost, fig_ranking, fig_mae_tradeoff,
              fig_mae_k, fig_similarity, fig_scaling):
        try:
            f(d, out_dir)
        except KeyError as exc:
            print(f"   figure {f.__name__} skipped (missing {exc})")
    print(f"figures written to {os.path.abspath(out_dir)}")
