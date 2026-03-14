#!/usr/bin/env python3
"""
plot_results.py — CL-TiRGN Standalone Evaluation Plotter
==========================================================
Load a JSON results file produced by run_5seed.py and regenerate
all comparison plots. Can also take manual metric inputs.

Usage:
    # From a JSON file produced by run_5seed.py:
    python plot_results.py --json ../plots/ICEWS14/results_ICEWS14_continual.json

    # From manually specified values (for quick single-run plots):
    python plot_results.py -d ICEWS14 --mrr 0.4400 --h1 0.3450 --h3 0.4780 --h10 0.6250

    # With published baselines overlay:
    python plot_results.py --json ../plots/ICEWS14/results_ICEWS14_continual.json --show-baselines
"""

import argparse
import json
import os
import sys
import numpy as np

# Published baselines (same as run_5seed.py)
PUBLISHED_BASELINES = {
    "ICEWS14": {
        "RE-GCN": {"MRR": 40.78, "Hits@1": 30.39, "Hits@3": 44.55, "Hits@10": 60.07},
        "TiRGN":  {"MRR": 43.44, "Hits@1": 33.80, "Hits@3": 47.22, "Hits@10": 62.05},
    },
    "ICEWS18": {
        "RE-GCN": {"MRR": 30.53, "Hits@1": 21.17, "Hits@3": 34.10, "Hits@10": 48.57},
        "TiRGN":  {"MRR": 32.04, "Hits@1": 22.67, "Hits@3": 35.57, "Hits@10": 50.46},
    },
    "GDELT": {
        "RE-GCN": {"MRR": 19.00, "Hits@1": 11.85, "Hits@3": 20.86, "Hits@10": 33.75},
        "TiRGN":  {"MRR": 20.37, "Hits@1": 12.91, "Hits@3": 22.37, "Hits@10": 35.56},
    },
    "WIKI": {
        "RE-GCN": {"MRR": 77.47, "Hits@1": 73.29, "Hits@3": 79.90, "Hits@10": 84.81},
        "TiRGN":  {"MRR": 78.38, "Hits@1": 74.62, "Hits@3": 80.17, "Hits@10": 85.26},
    },
    "YAGO": {
        "RE-GCN": {"MRR": 90.70, "Hits@1": 88.82, "Hits@3": 91.82, "Hits@10": 93.69},
        "TiRGN":  {"MRR": 91.07, "Hits@1": 89.38, "Hits@3": 91.99, "Hits@10": 94.12},
    },
}

PALETTE = {
    "RE-GCN":    "#A8C5DA",
    "TiRGN":     "#6FA8DC",
    "CL-TiRGN":  "#2E75B6",
    "bg":        "#F8F9FA",
    "accent":    "#55A868",
    "warn":      "#C44E52",
    "orange":    "#DD8452",
}


def _setup_ax(ax, bg):
    ax.set_facecolor(bg)
    for sp in ax.spines.values():
        sp.set_edgecolor("#CCCCCC")


def plot_comparison(dataset, our_vals, our_stds, our_label, baselines, plots_dir, show_baselines=True):
    """Main grouped bar comparison chart."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(plots_dir, exist_ok=True)
    bg = PALETTE["bg"]
    metrics = ["MRR", "Hits@1", "Hits@3", "Hits@10"]

    all_models = (list(baselines.keys()) if show_baselines else []) + [our_label]
    all_colors = [PALETTE.get(m, "#BBBBBB") for m in all_models]

    fig, ax = plt.subplots(figsize=(13, 6), facecolor=bg)
    _setup_ax(ax, bg)

    x = np.arange(len(metrics))
    n = len(all_models)
    w = 0.7 / n

    for mi, model in enumerate(all_models):
        if model == our_label:
            vals = [v * 100 if v <= 1 else v for v in our_vals]
            errs = [e * 100 if e <= 1 else e for e in our_stds]
        else:
            b = baselines.get(model, {})
            vals = [b.get("MRR", 0), b.get("Hits@1", 0), b.get("Hits@3", 0), b.get("Hits@10", 0)]
            errs = [0.0] * 4

        offset = (mi - n / 2 + 0.5) * w
        bars = ax.bar(x + offset, vals, w, label=model,
                      color=all_colors[mi], edgecolor="white", linewidth=0.9,
                      yerr=errs, capsize=3,
                      error_kw={"elinewidth": 1.2, "ecolor": "#555"})
        for b_, v_, e_ in zip(bars, vals, errs):
            ax.text(b_.get_x() + b_.get_width() / 2,
                    b_.get_height() + max(e_, 0) + 0.35,
                    f"{v_:.1f}", ha="center", va="bottom", fontsize=8, color="#222")

    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=12)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Score (%)", fontsize=12)
    ax.set_title(f"CL-TiRGN vs Baselines — {dataset}", fontsize=14, fontweight="bold", pad=16)
    ax.legend(fontsize=10, loc="upper left", framealpha=0.85)
    ax.grid(axis="y", alpha=0.35, linestyle="--")
    plt.tight_layout()
    out = os.path.join(plots_dir, f"comparison_{dataset}.png")
    plt.savefig(out, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")


def plot_mrr_bar(dataset, mrr_raw, mrr_filter, plots_dir):
    """Simple MRR raw vs filtered bar."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bg = PALETTE["bg"]
    fig, ax = plt.subplots(figsize=(7, 5), facecolor=bg)
    _setup_ax(ax, bg)
    vals = [mrr_raw * 100, mrr_filter * 100]
    bars = ax.bar(["MRR (Raw)", "MRR (Filtered)"], vals,
                  color=[PALETTE["TiRGN"], PALETTE["CL-TiRGN"]],
                  width=0.4, edgecolor="white", linewidth=1.2)
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.4,
                f"{b.get_height():.2f}%", ha="center", fontsize=12, fontweight="bold")
    ax.set_ylim(0, max(vals) * 1.2 + 2)
    ax.set_ylabel("MRR (%)", fontsize=12)
    ax.set_title(f"CL-TiRGN — MRR on {dataset}", fontsize=14, fontweight="bold", pad=14)
    ax.grid(axis="y", alpha=0.4, linestyle="--")
    plt.tight_layout()
    out = os.path.join(plots_dir, "mrr_comparison.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"  Saved: {out}")


def plot_hits_bar(dataset, hits_raw, hits_filter, plots_dir):
    """Hits@1, @3, @10 side-by-side bars."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bg = PALETTE["bg"]
    fig, ax = plt.subplots(figsize=(9, 5), facecolor=bg)
    _setup_ax(ax, bg)
    x = np.arange(3)
    labels = ["Hits@1", "Hits@3", "Hits@10"]
    raw_vals  = [v * 100 if v <= 1 else v for v in hits_raw]
    filt_vals = [v * 100 if v <= 1 else v for v in hits_filter]
    w = 0.32
    b1 = ax.bar(x - w / 2, raw_vals,  w, label="Raw",      color=PALETTE["TiRGN"],   edgecolor="white")
    b2 = ax.bar(x + w / 2, filt_vals, w, label="Filtered", color=PALETTE["CL-TiRGN"], edgecolor="white")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.3,
                f"{b.get_height():.1f}%", ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=12)
    ax.set_ylabel("Hits@k (%)", fontsize=12)
    ax.set_title(f"CL-TiRGN — Hits@k on {dataset}", fontsize=14, fontweight="bold", pad=14)
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.4, linestyle="--")
    plt.tight_layout()
    out = os.path.join(plots_dir, "hits_at_k.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"  Saved: {out}")


def plot_cep_from_csv(csv_path, dataset, plots_dir):
    """Load continual_eval_*.csv and generate stream-over-time plots."""
    import csv
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not os.path.exists(csv_path):
        print(f"  [CEP] CSV not found: {csv_path}")
        return

    rows = []
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({k: float(v) for k, v in row.items()})

    if not rows:
        return

    xs    = [r["snapshot_idx"] for r in rows]
    fmrr  = [r["f_mrr"]  * 100 for r in rows]
    bmrr  = [r["b_mrr"]  * 100 for r in rows]
    h1    = [r["hits@1"] * 100 for r in rows]
    h3    = [r["hits@3"] * 100 for r in rows]
    h10   = [r["hits@10"]* 100 for r in rows]

    bg = PALETTE["bg"]

    # F-MRR vs B-MRR over stream
    fig, ax = plt.subplots(figsize=(10, 5), facecolor=bg)
    _setup_ax(ax, bg)
    ax.plot(xs, fmrr, color=PALETTE["CL-TiRGN"], linewidth=2, label="F-MRR (Forward)")
    ax.fill_between(xs, fmrr, alpha=0.12, color=PALETTE["CL-TiRGN"])
    ax.plot(xs, bmrr, color=PALETTE["orange"], linewidth=1.8, linestyle="--", label="B-MRR (Stability)")
    ax.axhline(np.mean(fmrr), color=PALETTE["CL-TiRGN"], linestyle=":", linewidth=1.2,
               label=f"Mean F-MRR={np.mean(fmrr):.2f}%")
    ax.set_xlabel("Streaming Snapshot", fontsize=12)
    ax.set_ylabel("MRR (%)", fontsize=12)
    ax.set_title(f"CL-TiRGN — F-MRR vs B-MRR Stream ({dataset})", fontsize=14, fontweight="bold", pad=14)
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3, linestyle="--")
    plt.tight_layout()
    out = os.path.join(plots_dir, "fmrr_vs_bmrr_stream.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"  Saved: {out}")

    # Hits@k over stream
    fig, ax = plt.subplots(figsize=(10, 5), facecolor=bg)
    _setup_ax(ax, bg)
    ax.plot(xs, h1,  color=PALETTE["TiRGN"],   linewidth=1.8, label="Hits@1")
    ax.plot(xs, h3,  color=PALETTE["orange"],  linewidth=1.8, label="Hits@3")
    ax.plot(xs, h10, color=PALETTE["accent"],  linewidth=1.8, label="Hits@10")
    ax.set_xlabel("Streaming Snapshot", fontsize=12)
    ax.set_ylabel("Hits@k (%)", fontsize=12)
    ax.set_title(f"CL-TiRGN — Hits@k over Stream ({dataset})", fontsize=14, fontweight="bold", pad=14)
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3, linestyle="--")
    plt.tight_layout()
    out = os.path.join(plots_dir, "hits_stream.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"  Saved: {out}")


def main():
    parser = argparse.ArgumentParser(description="CL-TiRGN Plot Generator")
    parser.add_argument("--json",           type=str, default=None,
                        help="Path to results JSON from run_5seed.py")
    parser.add_argument("-d", "--dataset",  type=str, default="ICEWS14")
    parser.add_argument("--mrr",            type=float, default=None,
                        help="Filtered MRR (0–1 scale)")
    parser.add_argument("--mrr-raw",        type=float, default=None)
    parser.add_argument("--h1",             type=float, default=None)
    parser.add_argument("--h3",             type=float, default=None)
    parser.add_argument("--h10",            type=float, default=None)
    parser.add_argument("--show-baselines", action="store_true", default=True)
    parser.add_argument("--cep-csv",        type=str, default=None,
                        help="Path to continual_eval_*.csv for stream plots")
    parser.add_argument("--out-dir",        type=str, default=None)
    args = parser.parse_args()

    # Determine dataset and plots_dir
    dataset = args.dataset
    plots_dir = args.out_dir or os.path.join('..', 'plots', dataset)
    os.makedirs(plots_dir, exist_ok=True)

    our_vals = our_stds = None
    our_label = "CL-TiRGN"

    # Load from JSON
    if args.json:
        with open(args.json) as f:
            data = json.load(f)
        dataset   = data.get("dataset", dataset)
        our_label = "CL-TiRGN" if data.get("mode") == "continual" else "TiRGN (ours)"
        agg       = data.get("aggregated", {})
        our_vals  = [agg.get("MRR_filter", {}).get("mean", 0),
                     agg.get("Hits@1",     {}).get("mean", 0),
                     agg.get("Hits@3",     {}).get("mean", 0),
                     agg.get("Hits@10",    {}).get("mean", 0)]
        our_stds  = [agg.get("MRR_filter", {}).get("std", 0),
                     agg.get("Hits@1",     {}).get("std", 0),
                     agg.get("Hits@3",     {}).get("std", 0),
                     agg.get("Hits@10",    {}).get("std", 0)]
    elif args.mrr is not None:
        our_vals  = [args.mrr, args.h1 or 0, args.h3 or 0, args.h10 or 0]
        our_stds  = [0.0, 0.0, 0.0, 0.0]
    else:
        print("ERROR: Provide --json or --mrr. See --help.")
        sys.exit(1)

    baselines = PUBLISHED_BASELINES.get(dataset, {})
    print(f"\nGenerating plots for {dataset} → {plots_dir}\n")

    plot_comparison(dataset, our_vals, our_stds, our_label,
                    baselines if args.show_baselines else {}, plots_dir, args.show_baselines)
    plot_mrr_bar(dataset, our_vals[0], our_vals[0], plots_dir)
    plot_hits_bar(dataset, our_vals[1:], our_vals[1:], plots_dir)

    if args.cep_csv:
        plot_cep_from_csv(args.cep_csv, dataset, plots_dir)
    else:
        # Try auto-discover
        auto_csv = os.path.join(plots_dir, f"continual_eval_{dataset}.csv")
        if os.path.exists(auto_csv):
            plot_cep_from_csv(auto_csv, dataset, plots_dir)

    print(f"\nAll plots saved to: {os.path.abspath(plots_dir)}")


if __name__ == "__main__":
    main()
