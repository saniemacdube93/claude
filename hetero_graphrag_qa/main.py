"""
HeteroGraphRAG — Main CLI Entry Point
=======================================
PhD Paper 1: Question Answering over Heterogeneous Knowledge Sources

Usage (from the hetero_graphrag_qa/ directory):

  # Download datasets
  python main.py download

  # Run smoke test (50 samples, fast)
  python main.py smoke --dataset hybridqa

  # Full evaluation
  python main.py eval --dataset hybridqa --split validation

  # Run all baselines too
  python main.py eval --dataset webqsp --split test --run_baselines

  # Ablation study
  python main.py ablation --dataset hybridqa

  # Hop analysis (MetaQA)
  python main.py hop_analysis

  # Generate all paper tables + plots
  python main.py paper_outputs

  # Single question demo
  python main.py demo --question "Who directed The Dark Knight?"
"""
from __future__ import annotations

import sys
from pathlib import Path

import click
from loguru import logger

# ── Logging setup ─────────────────────────────────────────────────────────────
logger.remove()
logger.add(
    sys.stderr,
    format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | {message}",
    level="INFO",
)
logger.add(
    Path("logs") / "hetero_graphrag_{time}.log",
    rotation="50 MB",
    level="DEBUG",
)


@click.group()
def cli():
    """HeteroGraphRAG: QA over Heterogeneous Knowledge Sources."""
    pass


# ── Download ──────────────────────────────────────────────────────────────────

@cli.command()
@click.option("--dataset", default="all", help="Dataset to download: webqsp|hybridqa|metaqa|all")
def download(dataset: str):
    """Download datasets from HuggingFace."""
    from data.downloaders.download_datasets import (
        download_webqsp, download_hybridqa, download_metaqa, download_all
    )
    if dataset == "all":
        download_all()
    elif dataset == "webqsp":
        download_webqsp()
    elif dataset == "hybridqa":
        download_hybridqa()
    elif dataset == "metaqa":
        download_metaqa()
    else:
        logger.error(f"Unknown dataset: {dataset}")


# ── Smoke test ────────────────────────────────────────────────────────────────

@cli.command()
@click.option("--dataset", default="hybridqa", help="Dataset: webqsp|hybridqa|metaqa")
@click.option("--n_samples", default=50)
@click.option("--device", default="mps")
def smoke(dataset: str, n_samples: int, device: str):
    """Quick smoke test on a small sample to verify everything works."""
    logger.info(f"Smoke test: {dataset}, n={n_samples}, device={device}")

    from configs.base_config import get_config
    from data import HybridQALoader, WebQSPLoader, MetaQALoader
    from experiments.pipeline import Pipeline
    from evaluation.evaluator import Evaluator

    cfg = get_config(dataset, device=device)
    data_dir = cfg.data_dir.parent

    if dataset == "webqsp":
        samples = WebQSPLoader(data_dir).load("validation", max_samples=n_samples)
    elif dataset == "hybridqa":
        samples = HybridQALoader(data_dir).load("validation", max_samples=n_samples)
    else:
        samples = MetaQALoader(data_dir).load("test", hop=1, max_samples=n_samples)

    pipeline = Pipeline(cfg)
    pipeline.build(samples)
    evaluator = pipeline.get_evaluator()
    report = evaluator.evaluate(samples)

    logger.info(f"Smoke test complete: EM={report['metrics']['EM']:.4f}")
    click.echo(f"\n✓ Smoke test passed. EM={report['metrics']['EM']:.4f}")


# ── Full evaluation ───────────────────────────────────────────────────────────

@cli.command()
@click.option("--dataset", default="hybridqa")
@click.option("--split", default="validation")
@click.option("--device", default="mps")
@click.option("--max_samples", default=None, type=int)
@click.option("--run_baselines", is_flag=True)
@click.option("--force_rebuild", is_flag=True)
@click.option("--output_dir", default="results/main_experiments")
def eval(dataset, split, device, max_samples, run_baselines, force_rebuild, output_dir):
    """Run full evaluation pipeline."""
    import subprocess
    cmd = [
        sys.executable, "-m", "experiments.run_main_experiments",
        "--dataset", dataset,
        "--split", split,
        "--device", device,
        "--output_dir", output_dir,
    ]
    if max_samples:
        cmd += ["--max_samples", str(max_samples)]
    if run_baselines:
        cmd += ["--run_baselines"]
    if force_rebuild:
        cmd += ["--force_rebuild"]
    subprocess.run(cmd, check=True)


# ── Ablation ──────────────────────────────────────────────────────────────────

@cli.command()
@click.option("--dataset", default="hybridqa")
@click.option("--split", default="validation")
@click.option("--max_samples", default=500, type=int)
@click.option("--device", default="mps")
def ablation(dataset, split, max_samples, device):
    """Run ablation study."""
    import subprocess
    subprocess.run([
        sys.executable, "-m", "experiments.run_ablation",
        "--dataset", dataset,
        "--split", split,
        "--max_samples", str(max_samples),
        "--device", device,
    ], check=True)


# ── Hop analysis ──────────────────────────────────────────────────────────────

@cli.command()
@click.option("--max_samples", default=1000, type=int)
@click.option("--device", default="mps")
def hop_analysis(max_samples, device):
    """Run MetaQA hop complexity analysis."""
    import subprocess
    subprocess.run([
        sys.executable, "-m", "experiments.run_hop_analysis",
        "--max_samples", str(max_samples),
        "--device", device,
    ], check=True)


# ── Paper outputs ─────────────────────────────────────────────────────────────

@cli.command()
@click.option("--results_dir", default="results")
@click.option("--plots_dir", default="plots")
def paper_outputs(results_dir, plots_dir):
    """Generate all paper tables (LaTeX) and figures (PDF/PNG)."""
    import subprocess
    subprocess.run([
        sys.executable, "-m", "experiments.generate_paper_tables",
        "--results_dir", results_dir,
        "--output_dir", "paper_tables",
    ], check=True)

    from visualization.result_plots import ResultPlotter
    plotter = ResultPlotter(Path(results_dir), Path(plots_dir))
    plotter.generate_all(Path(results_dir))
    click.echo(f"\n✓ Paper outputs saved to paper_tables/ and {plots_dir}/")


# ── Interactive demo ──────────────────────────────────────────────────────────

@cli.command()
@click.option("--question", prompt="Enter your question", help="Question to answer")
@click.option("--dataset", default="hybridqa")
@click.option("--device", default="mps")
def demo(question: str, dataset: str, device: str):
    """Answer a single question using HeteroGraphRAG."""
    from configs.base_config import get_config
    from data import HybridQALoader, WebQSPLoader
    from experiments.pipeline import Pipeline

    cfg = get_config(dataset, device=device)
    data_dir = cfg.data_dir.parent

    # Load small sample to build the index
    if dataset == "webqsp":
        samples = WebQSPLoader(data_dir).load("test", max_samples=200)
    else:
        samples = HybridQALoader(data_dir).load("validation", max_samples=200)

    pipeline = Pipeline(cfg)
    pipeline.build(samples)
    retriever = pipeline.get_fusion_retriever()

    from models.answer_generator import OllamaAnswerGenerator
    generator = OllamaAnswerGenerator(cfg)

    result = retriever.retrieve(question)
    evidence = result.to_evidence_bundle()
    gen_result = generator.generate(evidence)

    click.echo(f"\n{'='*60}")
    click.echo(f"Question : {question}")
    click.echo(f"Answer   : {gen_result.answer}")
    click.echo(f"Sources  : {', '.join(gen_result.attributed_sources)}")
    click.echo("=" * 60)

    if result.text_results:
        click.echo("\n[Top text chunk]")
        click.echo(result.text_results[0][0].text[:200])
    if result.kg_results:
        t, _ = result.kg_results[0]
        click.echo(f"\n[Top KG triple] {t.head} → {t.relation} → {t.tail}")
    if result.table_results:
        click.echo(f"\n[Top table row] {result.table_results[0][0].row_text[:200]}")


if __name__ == "__main__":
    cli()
