"""
Paper Table Generator
---------------------
Reads experiment result JSON files and generates:
  - LaTeX tables for the paper
  - Markdown summary tables
  - Comparison CSV files

Usage:
  python -m experiments.generate_paper_tables --results_dir results/
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

from loguru import logger

try:
    from tabulate import tabulate
    TABULATE_AVAILABLE = True
except ImportError:
    TABULATE_AVAILABLE = False


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", default="results")
    parser.add_argument("--output_dir", default="paper_tables")
    return parser.parse_args()


def load_results(results_dir: Path) -> Dict:
    """Load all JSON result files."""
    all_results = {}
    for json_file in results_dir.rglob("all_results_*.json"):
        dataset = json_file.parent.name
        split = json_file.stem.replace("all_results_", "")
        with open(json_file) as f:
            data = json.load(f)
        all_results[f"{dataset}/{split}"] = data
    return all_results


def generate_main_table(results: Dict, output_dir: Path):
    """
    Table 1: Main Results — EM and F1 across models and datasets.
    """
    METRICS = ["EM", "F1", "ROUGE-L", "BLEU-4"]
    rows = []

    for split_key, model_results in sorted(results.items()):
        dataset, split = split_key.split("/")
        for model_name, metrics in model_results.items():
            row = {"Model": model_name, "Dataset": dataset, "Split": split}
            for m in METRICS:
                row[m] = f"{metrics.get(m, 0.0):.4f}"
            rows.append(row)

    if not rows:
        logger.warning("No results found to generate table")
        return

    # Markdown
    if TABULATE_AVAILABLE:
        md_table = tabulate(rows, headers="keys", tablefmt="pipe", floatfmt=".4f")
    else:
        headers = list(rows[0].keys())
        md_table = "| " + " | ".join(headers) + " |\n"
        md_table += "| " + " | ".join(["---"] * len(headers)) + " |\n"
        for row in rows:
            md_table += "| " + " | ".join(str(v) for v in row.values()) + " |\n"

    with open(output_dir / "table1_main_results.md", "w") as f:
        f.write("# Table 1: Main Experimental Results\n\n")
        f.write(md_table)
    logger.success("Table 1 (Markdown) saved")

    # LaTeX
    latex = _to_latex(rows, caption="Main Experimental Results", label="tab:main")
    with open(output_dir / "table1_main_results.tex", "w") as f:
        f.write(latex)
    logger.success("Table 1 (LaTeX) saved")


def generate_ablation_table(results_dir: Path, output_dir: Path):
    """Table 2: Ablation Study results."""
    abl_file = results_dir / "hybridqa" / "ablation_results.json"
    if not abl_file.exists():
        abl_file = next(results_dir.rglob("ablation_results.json"), None)
    if abl_file is None:
        logger.warning("No ablation results found")
        return

    with open(abl_file) as f:
        abl_data = json.load(f)

    METRICS = ["EM", "F1", "ROUGE-L"]
    rows = []
    for config_name, metrics in abl_data.items():
        row = {"Configuration": config_name}
        for m in METRICS:
            row[m] = f"{metrics.get(m, 0.0):.4f}"
        rows.append(row)

    if TABULATE_AVAILABLE:
        md = tabulate(rows, headers="keys", tablefmt="pipe")
    else:
        md = str(rows)

    with open(output_dir / "table2_ablation.md", "w") as f:
        f.write("# Table 2: Ablation Study\n\n")
        f.write(md)

    latex = _to_latex(rows, caption="Ablation Study (HybridQA)", label="tab:ablation")
    with open(output_dir / "table2_ablation.tex", "w") as f:
        f.write(latex)
    logger.success("Table 2 (Ablation) saved")


def generate_hop_table(results_dir: Path, output_dir: Path):
    """Table 3: Hop complexity analysis (MetaQA)."""
    hop_file = results_dir / "hop_analysis" / "hop_analysis.json"
    if not hop_file.exists():
        logger.warning("No hop analysis results found")
        return

    with open(hop_file) as f:
        hop_data = json.load(f)

    rows = []
    for hop in [1, 2, 3]:
        row = {"Hops": str(hop)}
        for model in ["HeteroGraphRAG", "KG-Only"]:
            key = f"{model}_{hop}hop"
            metrics = hop_data.get(key, {})
            row[f"{model} EM"] = f"{metrics.get('EM', 0.0):.4f}"
            row[f"{model} F1"] = f"{metrics.get('F1', 0.0):.4f}"
        rows.append(row)

    if TABULATE_AVAILABLE:
        md = tabulate(rows, headers="keys", tablefmt="pipe")
    else:
        md = str(rows)

    with open(output_dir / "table3_hop_analysis.md", "w") as f:
        f.write("# Table 3: Hop Complexity Analysis (MetaQA)\n\n")
        f.write(md)

    latex = _to_latex(rows, caption="Hop Complexity Analysis (MetaQA)", label="tab:hop")
    with open(output_dir / "table3_hop_analysis.tex", "w") as f:
        f.write(latex)
    logger.success("Table 3 (Hop Analysis) saved")


def _to_latex(rows: List[Dict], caption: str, label: str) -> str:
    """Convert list of row dicts to a LaTeX booktabs table."""
    if not rows:
        return ""
    headers = list(rows[0].keys())
    col_format = "l" + "r" * (len(headers) - 1)

    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{col_format}}}",
        "\\toprule",
        " & ".join(f"\\textbf{{{h}}}" for h in headers) + " \\\\",
        "\\midrule",
    ]
    for row in rows:
        lines.append(" & ".join(str(v) for v in row.values()) + " \\\\")
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ]
    return "\n".join(lines)


def main():
    args = parse_args()
    results_dir = Path(args.results_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = load_results(results_dir)
    if results:
        generate_main_table(results, output_dir)
    generate_ablation_table(results_dir, output_dir)
    generate_hop_table(results_dir, output_dir)

    logger.success(f"All paper tables saved to {output_dir}/")


if __name__ == "__main__":
    main()
