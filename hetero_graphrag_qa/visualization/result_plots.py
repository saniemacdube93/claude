"""
Result Visualizations
---------------------
Generates publication-quality plots for the paper:

1. Bar chart: Model comparison (EM & F1) across datasets
2. Radar chart: Multi-metric model comparison
3. Ablation bar chart: Component contribution
4. Hop analysis line chart: Performance vs reasoning depth
5. Source attribution pie chart: Which source answers correctly
6. Latency vs accuracy scatter: Efficiency vs performance trade-off
7. Retrieval score heatmap: Source contribution per query type
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")    # Non-interactive backend (safe for scripts)
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import seaborn as sns
from loguru import logger


# ── Publication style ─────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

PALETTE = {
    "HeteroGraphRAG (ours)": "#2196F3",   # Blue
    "BM25+Reader":            "#FF9800",   # Orange
    "DPR+FiD":                "#4CAF50",   # Green
    "KG-Only":                "#9C27B0",   # Purple
    "Text-Only-RAG":          "#F44336",   # Red
    "Table-Only":             "#795548",   # Brown
}


class ResultPlotter:
    """Generates all paper figures from experiment result JSON files."""

    def __init__(self, results_dir: Path, plots_dir: Path):
        self.results_dir = Path(results_dir)
        self.plots_dir = Path(plots_dir)
        self.plots_dir.mkdir(parents=True, exist_ok=True)

    # ── Figure 1: Main Results Bar Chart ────────────────────────────────────

    def plot_main_results(
        self,
        results: Dict[str, Dict],
        datasets: List[str] = None,
        metric: str = "EM",
        title: str = None,
    ):
        """
        Grouped bar chart comparing all models across datasets.
        One group per dataset, bars per model.
        """
        if datasets is None:
            datasets = list(results.keys())

        models = list({
            m for d in results.values() for m in d.keys()
        })
        # Sort: ours first, then alphabetical
        models = sorted(models, key=lambda m: (0 if "Hetero" in m else 1, m))

        n_datasets = len(datasets)
        n_models = len(models)
        x = np.arange(n_datasets)
        bar_width = 0.8 / n_models

        fig, ax = plt.subplots(figsize=(10, 5))

        for i, model in enumerate(models):
            scores = []
            for ds in datasets:
                m = results.get(ds, {}).get(model, {})
                scores.append(m.get(metric, 0.0) * 100)  # as percentage
            offset = (i - n_models / 2 + 0.5) * bar_width
            bars = ax.bar(
                x + offset, scores, bar_width * 0.9,
                label=model,
                color=PALETTE.get(model, f"C{i}"),
                edgecolor="white",
                linewidth=0.5,
            )
            # Value labels on bars
            for bar in bars:
                h = bar.get_height()
                if h > 0:
                    ax.text(
                        bar.get_x() + bar.get_width() / 2, h + 0.3,
                        f"{h:.1f}", ha="center", va="bottom", fontsize=7,
                    )

        ax.set_xlabel("Dataset")
        ax.set_ylabel(f"{metric} (%)")
        ax.set_title(title or f"Model Comparison — {metric}")
        ax.set_xticks(x)
        ax.set_xticklabels([d.replace("/", "\n") for d in datasets])
        ax.legend(loc="upper right", framealpha=0.9)
        ax.set_ylim(0, max(
            v.get(metric, 0) * 100 + 10
            for d in results.values() for v in d.values()
        ) or 100)

        path = self.plots_dir / f"fig1_main_results_{metric.lower()}.pdf"
        fig.savefig(path, format="pdf")
        fig.savefig(str(path).replace(".pdf", ".png"))
        plt.close(fig)
        logger.success(f"Figure 1 saved: {path}")

    # ── Figure 2: Radar Chart (Multi-metric) ────────────────────────────────

    def plot_radar(
        self,
        model_metrics: Dict[str, Dict],
        metric_keys: List[str] = None,
        title: str = "Multi-Metric Comparison",
    ):
        """
        Radar/spider chart comparing models across multiple metrics.
        Each axis is one metric.
        """
        if metric_keys is None:
            metric_keys = ["EM", "F1", "ROUGE-L", "BLEU-4"]

        # Filter to available metrics
        metric_keys = [m for m in metric_keys if any(
            m in v for v in model_metrics.values()
        )]
        if not metric_keys:
            return

        angles = np.linspace(0, 2 * np.pi, len(metric_keys), endpoint=False).tolist()
        angles += angles[:1]  # close the polygon

        fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

        for i, (model, metrics) in enumerate(model_metrics.items()):
            values = [metrics.get(m, 0.0) * 100 for m in metric_keys]
            values += values[:1]
            color = PALETTE.get(model, f"C{i}")
            ax.plot(angles, values, "o-", linewidth=2, label=model, color=color)
            ax.fill(angles, values, alpha=0.1, color=color)

        ax.set_thetagrids(np.degrees(angles[:-1]), metric_keys)
        ax.set_ylim(0, 100)
        ax.set_title(title, y=1.1, fontsize=14, fontweight="bold")
        ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))

        path = self.plots_dir / "fig2_radar_chart.pdf"
        fig.savefig(path, format="pdf")
        fig.savefig(str(path).replace(".pdf", ".png"))
        plt.close(fig)
        logger.success(f"Figure 2 (radar) saved: {path}")

    # ── Figure 3: Ablation Bar Chart ─────────────────────────────────────────

    def plot_ablation(self, ablation_results: Dict[str, Dict], metric: str = "F1"):
        """
        Horizontal bar chart showing contribution of each component.
        Bars coloured by relative gain vs full model.
        """
        full_score = ablation_results.get("Full Model", {}).get(metric, 0.0) * 100
        configs = list(ablation_results.keys())
        scores = [ablation_results[c].get(metric, 0.0) * 100 for c in configs]

        fig, ax = plt.subplots(figsize=(9, 5))

        colors = []
        for c, s in zip(configs, scores):
            if "Full" in c:
                colors.append("#2196F3")
            elif s >= full_score:
                colors.append("#4CAF50")
            else:
                colors.append("#F44336")

        bars = ax.barh(configs, scores, color=colors, edgecolor="white", height=0.6)

        # Annotate with difference from full
        for bar, c, s in zip(bars, configs, scores):
            diff = s - full_score
            label = f"{s:.2f}%" if "Full" in c else f"{s:.2f}% ({diff:+.2f}%)"
            ax.text(
                max(s + 0.3, 1), bar.get_y() + bar.get_height() / 2,
                label, va="center", fontsize=9,
            )

        ax.axvline(full_score, color="#2196F3", linestyle="--", alpha=0.7, label="Full Model")
        ax.set_xlabel(f"{metric} Score (%)")
        ax.set_title(f"Ablation Study — Component Contribution ({metric})")
        ax.legend()
        ax.set_xlim(0, max(scores) * 1.2 if scores else 100)
        ax.invert_yaxis()

        path = self.plots_dir / f"fig3_ablation_{metric.lower()}.pdf"
        fig.savefig(path, format="pdf")
        fig.savefig(str(path).replace(".pdf", ".png"))
        plt.close(fig)
        logger.success(f"Figure 3 (ablation) saved: {path}")

    # ── Figure 4: Hop Analysis Line Chart ────────────────────────────────────

    def plot_hop_analysis(self, hop_results: Dict[str, Dict]):
        """
        Line plot: EM score vs KG hop depth for HeteroGraphRAG vs KG-Only.
        """
        hops = [1, 2, 3]
        models = ["HeteroGraphRAG", "KG-Only"]

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        for ax, metric in zip(axes, ["EM", "F1"]):
            for model in models:
                scores = [
                    hop_results.get(f"{model}_{h}hop", {}).get(metric, 0.0) * 100
                    for h in hops
                ]
                color = PALETTE.get(model + " (ours)" if "Hetero" in model else model,
                                    "#2196F3" if "Hetero" in model else "#9C27B0")
                ax.plot(hops, scores, "o-", label=model, color=color, linewidth=2, markersize=8)
                for h, s in zip(hops, scores):
                    ax.annotate(f"{s:.1f}", (h, s), textcoords="offset points",
                                xytext=(0, 8), ha="center", fontsize=9)

            ax.set_xlabel("KG Reasoning Hops")
            ax.set_ylabel(f"{metric} (%)")
            ax.set_title(f"{metric} vs Hop Depth (MetaQA)")
            ax.set_xticks(hops)
            ax.legend()

        fig.tight_layout()
        path = self.plots_dir / "fig4_hop_analysis.pdf"
        fig.savefig(path, format="pdf")
        fig.savefig(str(path).replace(".pdf", ".png"))
        plt.close(fig)
        logger.success(f"Figure 4 (hop analysis) saved: {path}")

    # ── Figure 5: Source Attribution Pie Chart ───────────────────────────────

    def plot_source_attribution(self, attribution_counts: Dict[str, int], dataset: str = ""):
        """
        Pie chart showing what fraction of correct answers came from each source.
        """
        labels = list(attribution_counts.keys())
        sizes = list(attribution_counts.values())
        if not any(sizes):
            return

        colors = ["#2196F3", "#FF9800", "#4CAF50", "#9C27B0"]
        explode = [0.05] * len(labels)

        fig, ax = plt.subplots(figsize=(7, 7))
        wedges, texts, autotexts = ax.pie(
            sizes, labels=labels, colors=colors[:len(labels)],
            autopct="%1.1f%%", explode=explode, startangle=90,
            wedgeprops=dict(edgecolor="white", linewidth=2),
        )
        for at in autotexts:
            at.set_fontsize(11)
            at.set_fontweight("bold")

        ax.set_title(
            f"Correct Answer Source Attribution\n{dataset}",
            fontsize=13, fontweight="bold"
        )

        path = self.plots_dir / "fig5_source_attribution.pdf"
        fig.savefig(path, format="pdf")
        fig.savefig(str(path).replace(".pdf", ".png"))
        plt.close(fig)
        logger.success(f"Figure 5 (attribution) saved: {path}")

    # ── Figure 6: Latency vs Accuracy Scatter ────────────────────────────────

    def plot_latency_accuracy(
        self, model_stats: Dict[str, Dict], metric: str = "F1"
    ):
        """
        Scatter plot: latency (x) vs accuracy (y). Bubble size = n_sources.
        Each point is one model.
        """
        fig, ax = plt.subplots(figsize=(9, 6))

        for i, (model, stats) in enumerate(model_stats.items()):
            latency = stats.get("mean_latency_ms", 0)
            accuracy = stats.get(metric, 0.0) * 100
            color = PALETTE.get(model, f"C{i}")
            n_sources = stats.get("n_sources", 1)

            ax.scatter(
                latency, accuracy,
                s=150 * n_sources, color=color, edgecolors="white",
                linewidth=1.5, zorder=3, label=model, alpha=0.85,
            )
            ax.annotate(
                model, (latency, accuracy),
                textcoords="offset points", xytext=(8, 4), fontsize=9,
            )

        ax.set_xlabel("Mean Latency (ms)")
        ax.set_ylabel(f"{metric} (%)")
        ax.set_title(f"Efficiency vs Performance Trade-off ({metric})")
        ax.legend(loc="lower right")

        path = self.plots_dir / f"fig6_latency_accuracy_{metric.lower()}.pdf"
        fig.savefig(path, format="pdf")
        fig.savefig(str(path).replace(".pdf", ".png"))
        plt.close(fig)
        logger.success(f"Figure 6 (latency-accuracy) saved: {path}")

    # ── Figure 7: Score Distribution Violin Plot ─────────────────────────────

    def plot_score_distribution(
        self, per_sample_results: Dict[str, List[float]], metric: str = "F1"
    ):
        """
        Violin plot of per-sample metric distributions across models.
        Shows variance, not just mean — important for statistical analysis.
        """
        fig, ax = plt.subplots(figsize=(10, 6))

        models = list(per_sample_results.keys())
        data = [per_sample_results[m] for m in models]
        colors = [PALETTE.get(m, f"C{i}") for i, m in enumerate(models)]

        parts = ax.violinplot(data, positions=range(len(models)), widths=0.6,
                              showmeans=True, showmedians=True)

        for i, (pc, color) in enumerate(zip(parts["bodies"], colors)):
            pc.set_facecolor(color)
            pc.set_alpha(0.7)

        parts["cmeans"].set_color("black")
        parts["cmedians"].set_color("red")

        legend_elements = [
            mpatches.Patch(color="black", label="Mean"),
            mpatches.Patch(color="red", label="Median"),
        ]
        ax.legend(handles=legend_elements)
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels(models, rotation=20, ha="right")
        ax.set_ylabel(f"{metric} Score")
        ax.set_title(f"Per-Sample {metric} Distribution")

        path = self.plots_dir / f"fig7_score_distribution_{metric.lower()}.pdf"
        fig.savefig(path, format="pdf")
        fig.savefig(str(path).replace(".pdf", ".png"))
        plt.close(fig)
        logger.success(f"Figure 7 (score distribution) saved: {path}")

    # ── Figure 8: Source Contribution Heatmap ────────────────────────────────

    def plot_source_heatmap(self, source_scores: Dict):
        """
        Heatmap: question categories (rows) x knowledge sources (cols).
        Cell value = mean retrieval score for that source on that question type.
        """
        if not source_scores:
            return
        categories = list(source_scores.keys())
        sources = ["Text", "KG", "Table"]
        data = np.array([
            [source_scores[cat].get(s, 0.0) for s in sources]
            for cat in categories
        ])

        fig, ax = plt.subplots(figsize=(8, max(4, len(categories) * 0.5 + 2)))
        sns.heatmap(
            data, annot=True, fmt=".3f", cmap="Blues",
            xticklabels=sources, yticklabels=categories,
            linewidths=0.5, ax=ax, vmin=0, vmax=1,
            cbar_kws={"label": "Mean Retrieval Score"},
        )
        ax.set_title("Source Contribution by Question Category")
        ax.set_xlabel("Knowledge Source")
        ax.set_ylabel("Question Category")

        path = self.plots_dir / "fig8_source_heatmap.pdf"
        fig.savefig(path, format="pdf")
        fig.savefig(str(path).replace(".pdf", ".png"))
        plt.close(fig)
        logger.success(f"Figure 8 (source heatmap) saved: {path}")

    # ── Convenience: generate all plots from results dir ─────────────────────

    def generate_all(self, results_dir: Path):
        """
        Load all result files from results_dir and generate all figures.
        Call this after running all experiments.
        """
        results_dir = Path(results_dir)

        # Load main results
        main_results = {}
        for f in results_dir.rglob("all_results_*.json"):
            dataset = f.parent.name
            with open(f) as fh:
                data = json.load(fh)
            main_results[dataset] = data

        if main_results:
            self.plot_main_results(main_results, metric="EM",
                                   title="Main Results — Exact Match")
            self.plot_main_results(main_results, metric="F1",
                                   title="Main Results — F1 Score")

            # Radar for best split
            all_model_results = {}
            for ds_data in main_results.values():
                for model, metrics in ds_data.items():
                    if model not in all_model_results:
                        all_model_results[model] = metrics
            self.plot_radar(all_model_results)

        # Ablation
        abl_file = next(results_dir.rglob("ablation_results.json"), None)
        if abl_file:
            with open(abl_file) as f:
                self.plot_ablation(json.load(f))

        # Hop analysis
        hop_file = next(results_dir.rglob("hop_analysis.json"), None)
        if hop_file:
            with open(hop_file) as f:
                self.plot_hop_analysis(json.load(f))

        logger.success(f"All figures saved to {self.plots_dir}")
