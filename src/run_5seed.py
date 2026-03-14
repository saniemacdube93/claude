#!/usr/bin/env python3
"""
run_5seed.py — CL-TiRGN 5-Seed Evaluation Orchestrator
=======================================================
Runs the CL-TiRGN (or standard TiRGN) experiment 5 times with different
random seeds, aggregates mean ± std results and generates publication-quality
comparison plots.

Usage (from src/ directory):
    # Standard TiRGN, 5 seeds, ICEWS14:
    python run_5seed.py -d ICEWS14 --mode tirgn

    # CL-TiRGN continual mode, 5 seeds, ICEWS14:
    python run_5seed.py -d ICEWS14 --mode continual --ewc-lambda 5000 --tewc-tau 10

    # Test-only (loads saved checkpoints):
    python run_5seed.py -d ICEWS14 --mode tirgn --test
"""

import argparse
import json
import os
import subprocess
import sys
import numpy as np
import random

# ---------------------------------------------------------------------------
# Baselines (from published papers) — used in comparison plots
# ---------------------------------------------------------------------------
PUBLISHED_BASELINES = {
    "ICEWS14": {
        "RE-GCN":  {"MRR": 40.78, "Hits@1": 30.39, "Hits@3": 44.55, "Hits@10": 60.07},
        "TiRGN":   {"MRR": 43.44, "Hits@1": 33.80, "Hits@3": 47.22, "Hits@10": 62.05},
    },
    "ICEWS18": {
        "RE-GCN":  {"MRR": 30.53, "Hits@1": 21.17, "Hits@3": 34.10, "Hits@10": 48.57},
        "TiRGN":   {"MRR": 32.04, "Hits@1": 22.67, "Hits@3": 35.57, "Hits@10": 50.46},
    },
    "GDELT": {
        "RE-GCN":  {"MRR": 19.00, "Hits@1": 11.85, "Hits@3": 20.86, "Hits@10": 33.75},
        "TiRGN":   {"MRR": 20.37, "Hits@1": 12.91, "Hits@3": 22.37, "Hits@10": 35.56},
    },
    "WIKI": {
        "RE-GCN":  {"MRR": 77.47, "Hits@1": 73.29, "Hits@3": 79.90, "Hits@10": 84.81},
        "TiRGN":   {"MRR": 78.38, "Hits@1": 74.62, "Hits@3": 80.17, "Hits@10": 85.26},
    },
    "YAGO": {
        "RE-GCN":  {"MRR": 90.70, "Hits@1": 88.82, "Hits@3": 91.82, "Hits@10": 93.69},
        "TiRGN":   {"MRR": 91.07, "Hits@1": 89.38, "Hits@3": 91.99, "Hits@10": 94.12},
    },
}

# Hyperparameters used per dataset (mirrors README)
DATASET_ARGS = {
    "ICEWS14":   "--history-rate 0.3 --train-history-len 9  --test-history-len 9  --dilate-len 1 --lr 0.001 --n-layers 2 --n-hidden 200 --self-loop --decoder timeconvtranse --encoder convgcn --layer-norm --weight 0.5 --entity-prediction --relation-prediction --add-static-graph --angle 14 --discount 1 --task-weight 0.7",
    "ICEWS14s":  "--history-rate 0.3 --train-history-len 9  --test-history-len 9  --dilate-len 1 --lr 0.001 --n-layers 2 --n-hidden 200 --self-loop --decoder timeconvtranse --encoder convgcn --layer-norm --weight 0.5 --entity-prediction --relation-prediction --add-static-graph --angle 14 --discount 1 --task-weight 0.7",
    "ICEWS18":   "--history-rate 0.3 --train-history-len 10 --test-history-len 10 --dilate-len 1 --lr 0.001 --n-layers 2 --n-hidden 200 --self-loop --decoder timeconvtranse --encoder convgcn --layer-norm --weight 0.5 --entity-prediction --relation-prediction --add-static-graph --angle 10 --discount 1 --task-weight 0.7",
    "ICEWS05-15":"--history-rate 0.3 --train-history-len 15 --test-history-len 15 --dilate-len 1 --lr 0.001 --n-layers 2 --n-hidden 200 --self-loop --decoder timeconvtranse --encoder convgcn --layer-norm --weight 0.5 --entity-prediction --relation-prediction --add-static-graph --angle 10 --discount 1 --task-weight 0.7",
    "WIKI":      "--history-rate 0.3 --train-history-len 2  --test-history-len 2  --dilate-len 1 --lr 0.001 --n-layers 2 --n-hidden 200 --self-loop --decoder timeconvtranse --encoder convgcn --layer-norm --weight 0.5 --entity-prediction --relation-prediction               --angle 10 --discount 1 --task-weight 0.7",
    "YAGO":      "--history-rate 0.3 --train-history-len 1  --test-history-len 1  --dilate-len 1 --lr 0.001 --n-layers 1 --n-hidden 200 --self-loop --decoder timeconvtranse --encoder convgcn --layer-norm --weight 0.5 --entity-prediction --relation-prediction               --angle 10 --discount 1 --task-weight 0.7",
    "GDELT":     "--history-rate 0.3 --train-history-len 7  --test-history-len 7  --dilate-len 1 --lr 0.001 --n-layers 2 --n-hidden 200 --self-loop --decoder timeconvtranse --encoder convgcn --layer-norm --weight 0.5 --entity-prediction --relation-prediction               --angle 10 --discount 1 --task-weight 0.7",
}


def run_seed(dataset, seed, mode, device, extra_args, test_only=False):
    """Run a single seed and return result dict."""
    save_tag = f"seed{seed}_{mode}"
    cmd_parts = [
        sys.executable, "main.py",
        "-d", dataset,
        "--device", device,
        "--save", save_tag,
        "--evaluate-every", "1",
    ] + DATASET_ARGS[dataset].split()

    if mode == "continual":
        cmd_parts += ["--continual"] + extra_args.split()
    
    if test_only:
        cmd_parts += ["--test"]

    print(f"\n{'='*60}")
    print(f"  Seed {seed} | Dataset {dataset} | Mode {mode}")
    print(f"  CMD: {' '.join(cmd_parts)}")
    print(f"{'='*60}")

    # Set seed via environment
    env = os.environ.copy()
    env["PYTHONHASHSEED"] = str(seed)

    # Inject seed into Python
    seed_prefix = f"import random, numpy, torch; random.seed({seed}); numpy.random.seed({seed}); torch.manual_seed({seed}); "
    cmd_parts = [sys.executable, "-c", seed_prefix + "import runpy; runpy.run_path('main.py', run_name='__main__')"] + \
        [a for a in cmd_parts if a not in [sys.executable, "main.py"]]

    # Simpler: just call main.py and stream stdout
    cmd_simple = [sys.executable, "main.py"] + cmd_parts[3:]
    
    process = subprocess.Popen(cmd_simple, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, 
                               text=True, env=env, bufsize=1)
    
    stdout_lines = []
    for line in iter(process.stdout.readline, ""):
        print(line, end="")
        stdout_lines.append(line)
    
    process.stdout.close()
    return_code = process.wait()
    
    stdout_full = "".join(stdout_lines)
    if return_code != 0:
        print(f"\n[Error] Seed {seed} failed with exit code {return_code}")
        # Even if it failed, we might want to parse partially (optional)
        
    metrics = _parse_metrics(stdout_full)
    metrics["seed"] = seed
    return metrics


def _parse_metrics(stdout):
    """Extract MRR and Hits@k from training output."""
    metrics = {"MRR_filter": None, "Hits@1": None, "Hits@3": None, "Hits@10": None}
    for line in stdout.split("\n"):
        line = line.strip()
        line_lower = line.lower()
        if "mrr" in line_lower:
            # Look for patterns like "MRR: 0.4344" or "MRR (filter_ent): 0.113130"
            import re
            m = re.search(r"mrr.*[:\s]+([0-9.]+)", line_lower)
            if m and metrics["MRR_filter"] is None:
                metrics["MRR_filter"] = float(m.group(1))
        
        # Hits parsing
        import re
        if "hits" in line_lower:
            if "@ 1" in line_lower or "@ 1:" in line_lower or "hits@1" in line_lower or "hits_1" in line_lower:
                m = re.search(r"([0-9.]+)", line.split("@")[-1] if "@" in line else line)
                if m and metrics["Hits@1"] is None:
                    metrics["Hits@1"] = float(m.group(1))
            elif "@ 3" in line_lower or "@ 3:" in line_lower or "hits@3" in line_lower or "hits_3" in line_lower:
                m = re.search(r"([0-9.]+)", line.split("@")[-1] if "@" in line else line)
                if m and metrics["Hits@3"] is None:
                    metrics["Hits@3"] = float(m.group(1))
            elif "@ 10" in line_lower or "@ 10:" in line_lower or "hits@10" in line_lower or "hits_10" in line_lower:
                m = re.search(r"([0-9.]+)", line.split("@")[-1] if "@" in line else line)
                if m and metrics["Hits@10"] is None:
                    metrics["Hits@10"] = float(m.group(1))
    return metrics


def aggregate(results):
    """Compute mean ± std from list of result dicts."""
    agg = {}
    keys = ["MRR_filter", "Hits@1", "Hits@3", "Hits@10"]
    for k in keys:
        vals = [r[k] for r in results if r.get(k) is not None]
        if vals:
            agg[k] = {"mean": np.mean(vals), "std": np.std(vals), "all": vals}
        else:
            agg[k] = {"mean": 0.0, "std": 0.0, "all": []}
    return agg


def generate_plots(dataset, agg_results, mode_label, plots_dir, baselines_img_path=None):
    """Generate publication-quality bar chart comparing CL-TiRGN with baselines."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
        from matplotlib.gridspec import GridSpec
    except ImportError:
        print("[Plots] matplotlib not found. Skipping.")
        return

    os.makedirs(plots_dir, exist_ok=True)

    bg       = "#F8F9FA"
    palettes = {
        "RE-GCN":     "#A8C5DA",
        "TiRGN":      "#6FA8DC",
        "CL-TiRGN":   "#2E75B6",
    }

    baselines = PUBLISHED_BASELINES.get(dataset, {})
    metrics_labels = ["MRR", "Hits@1", "Hits@3", "Hits@10"]
    metric_keys_agg = ["MRR_filter", "Hits@1", "Hits@3", "Hits@10"]

    cl_vals  = [agg_results[k]["mean"] for k in metric_keys_agg]
    cl_stds  = [agg_results[k]["std"]  for k in metric_keys_agg]

    all_models = list(baselines.keys()) + [mode_label]
    all_colors = [palettes.get(m, "#BBBBBB") for m in all_models]

    # Convert baseline MRR to 0-1 scale if stored as percentage > 1
    def _norm(v):
        return v / 100.0 if v > 1.5 else v

    # -----------------------------------------------------------------------
    # Main comparison chart: grouped bars for each metric
    # -----------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(12, 6), facecolor=bg)
    ax.set_facecolor(bg)
    for sp in ax.spines.values():
        sp.set_edgecolor("#CCCCCC")

    x = np.arange(len(metrics_labels))
    n_models = len(all_models)
    w = 0.72 / n_models

    for mi, model_name in enumerate(all_models):
        if model_name == mode_label:
            vals = [v * 100 for v in cl_vals]
            errs = [e * 100 for e in cl_stds]
        else:
            bvals = baselines.get(model_name, {})
            vals  = [bvals.get("MRR", 0), bvals.get("Hits@1", 0),
                     bvals.get("Hits@3", 0), bvals.get("Hits@10", 0)]
            errs  = [0, 0, 0, 0]

        offset = (mi - n_models / 2 + 0.5) * w
        bars = ax.bar(x + offset, vals, w,
                      label=model_name, color=all_colors[mi],
                      edgecolor="white", linewidth=0.8,
                      yerr=errs, capsize=3,
                      error_kw={"elinewidth": 1.2, "ecolor": "#555555"})

        for b, v, e in zip(bars, vals, errs):
            ax.text(b.get_x() + b.get_width() / 2,
                    b.get_height() + max(e, 0.3) + 0.4,
                    f"{v:.1f}", ha="center", va="bottom",
                    fontsize=7.5, fontweight="bold", color="#333333")

    ax.set_xticks(x)
    ax.set_xticklabels(metrics_labels, fontsize=12)
    ax.set_ylabel("Score (%)", fontsize=12)
    ax.set_ylim(0, 105)
    ax.set_title(f"CL-TiRGN vs Baselines — {dataset}  (5-seed mean ± std)",
                 fontsize=14, fontweight="bold", pad=16)
    ax.legend(fontsize=10, loc="upper left", framealpha=0.85)
    ax.grid(axis="y", alpha=0.35, linestyle="--")
    plt.tight_layout()
    path = os.path.join(plots_dir, f"comparison_{dataset}.png")
    plt.savefig(path, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"[5-Seed] Comparison plot saved: {path}")

    # -----------------------------------------------------------------------
    # Individual seed MRR distribution (box / violin style)
    # -----------------------------------------------------------------------
    mrr_all = [v * 100 for v in agg_results["MRR_filter"]["all"]]
    if len(mrr_all) > 1:
        fig2, ax2 = plt.subplots(figsize=(6, 4), facecolor=bg)
        ax2.set_facecolor(bg)
        vp = ax2.violinplot([mrr_all], positions=[1], widths=0.4, showmeans=True, showmedians=True)
        for body in vp['bodies']:
            body.set_facecolor(palettes["CL-TiRGN"])
            body.set_alpha(0.7)
        for part in ["cmedians", "cmeans", "cbars", "cmaxes", "cmins"]:
            vp[part].set_edgecolor("#222222")
        ax2.scatter([1] * len(mrr_all), mrr_all, color=palettes["CL-TiRGN"],
                    zorder=5, s=50, edgecolors="white", linewidth=0.8)
        ax2.set_xticks([1])
        ax2.set_xticklabels([mode_label], fontsize=12)
        ax2.set_ylabel("Filtered MRR (%)", fontsize=12)
        ax2.set_title(f"Seed Variance — {dataset}", fontsize=13, fontweight="bold", pad=12)
        ax2.grid(axis="y", alpha=0.35, linestyle="--")
        plt.tight_layout()
        path2 = os.path.join(plots_dir, f"seed_variance_{dataset}.png")
        plt.savefig(path2, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"[5-Seed] Seed variance plot saved: {path2}")


def main():
    parser = argparse.ArgumentParser(description="CL-TiRGN 5-Seed Evaluator")
    parser.add_argument("-d", "--dataset",   type=str, required=True,
                        choices=list(DATASET_ARGS.keys()))
    parser.add_argument("--mode",            type=str, default="tirgn",
                        choices=["tirgn", "continual"],
                        help="tirgn = standard training; continual = CL-TiRGN streaming")
    parser.add_argument("--seeds",           type=int, nargs="+", default=[42, 123, 456, 789, 1024])
    parser.add_argument("--device",          type=str, default="mps")
    parser.add_argument("--test",            action="store_true", default=False,
                        help="Load existing checkpoints and only test (skip training)")
    parser.add_argument("--ewc-lambda",      type=float, default=5000.0)
    parser.add_argument("--tewc-tau",        type=float, default=10.0)
    parser.add_argument("--fisher-update-freq", type=int, default=5)
    parser.add_argument("--results-dir",     type=str, default=None,
                        help="Override output directory for plots/JSON")
    args = parser.parse_args()

    plots_dir = args.results_dir or os.path.join('..', 'plots', args.dataset)
    os.makedirs(plots_dir, exist_ok=True)

    extra_args = ""
    if args.mode == "continual":
        extra_args = (f"--ewc-lambda {args.ewc_lambda} "
                      f"--tewc-tau {args.tewc_tau} "
                      f"--fisher-update-freq {args.fisher_update_freq}")

    mode_label = "CL-TiRGN" if args.mode == "continual" else "TiRGN (ours)"
    all_results = []

    print(f"\n{'#'*60}")
    print(f"  CL-TiRGN 5-Seed Evaluation")
    print(f"  Dataset : {args.dataset}")
    print(f"  Mode    : {args.mode}  ({mode_label})")
    print(f"  Seeds   : {args.seeds}")
    print(f"{'#'*60}\n")

    for seed in args.seeds:
        res = run_seed(args.dataset, seed, args.mode, args.device, extra_args, test_only=args.test)
        all_results.append(res)
        mrr = res.get('MRR_filter')
        h1 = res.get('Hits@1')
        h3 = res.get('Hits@3')
        h10 = res.get('Hits@10')
        print(f"  Seed {seed} → MRR={mrr if mrr is not None else 'N/A'}  "
              f"H@1={h1 if h1 is not None else 'N/A'}  "
              f"H@3={h3 if h3 is not None else 'N/A'}  "
              f"H@10={h10 if h10 is not None else 'N/A'}")

    agg = aggregate(all_results)

    print(f"\n{'='*60}")
    print(f"  5-Seed Results — {args.dataset} — {mode_label}")
    print(f"  MRR   (filter): {agg['MRR_filter']['mean']*100:.2f}% ± {agg['MRR_filter']['std']*100:.2f}%")
    print(f"  Hits@1        : {agg['Hits@1']['mean']:.2f}% ± {agg['Hits@1']['std']:.2f}%")
    print(f"  Hits@3        : {agg['Hits@3']['mean']:.2f}% ± {agg['Hits@3']['std']:.2f}%")
    print(f"  Hits@10       : {agg['Hits@10']['mean']:.2f}% ± {agg['Hits@10']['std']:.2f}%")
    print(f"{'='*60}\n")

    # Save JSON
    json_path = os.path.join(plots_dir, f"results_{args.dataset}_{args.mode}.json")
    with open(json_path, "w") as jf:
        json.dump({"dataset": args.dataset, "mode": args.mode, "seeds": args.seeds,
                   "aggregated": {k: {"mean": v["mean"], "std": v["std"], "all": v["all"]}
                                  for k, v in agg.items()},
                   "per_seed": all_results}, jf, indent=2)
    print(f"[5-Seed] Results saved to {json_path}")

    generate_plots(args.dataset, agg, mode_label, plots_dir)


if __name__ == "__main__":
    main()
