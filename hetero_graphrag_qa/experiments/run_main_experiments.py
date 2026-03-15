"""
Main Experiment Runner
----------------------
Runs HeteroGraphRAG and all baselines on a dataset split.
Produces Table 1 of the paper.

Usage:
  python -m experiments.run_main_experiments --dataset hybridqa --split validation
  python -m experiments.run_main_experiments --dataset webqsp --split test --max_samples 500
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from loguru import logger

from configs.base_config import get_config
from data import WebQSPLoader, HybridQALoader, MetaQALoader
from experiments.pipeline import Pipeline
from baselines import (
    BM25Baseline, DPRFiDBaseline, KGOnlyBaseline,
    TextOnlyRAGBaseline, TableOnlyBaseline
)


def parse_args():
    parser = argparse.ArgumentParser(description="HeteroGraphRAG Main Experiment Runner")
    parser.add_argument("--dataset", default="hybridqa",
                        choices=["webqsp", "hybridqa", "metaqa"])
    parser.add_argument("--split", default="validation",
                        choices=["train", "validation", "test"])
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Limit samples for quick runs")
    parser.add_argument("--device", default="mps",
                        help="Compute device: mps | cpu | cuda")
    parser.add_argument("--force_rebuild", action="store_true",
                        help="Rebuild indices even if cached")
    parser.add_argument("--output_dir", default="results/main_experiments",
                        help="Directory to save result JSON files")
    parser.add_argument("--run_baselines", action="store_true",
                        help="Also run all baseline systems")
    return parser.parse_args()


def load_dataset(args, cfg):
    data_dir = cfg.data_dir.parent  # ROOT/data
    if args.dataset == "webqsp":
        loader = WebQSPLoader(data_dir)
    elif args.dataset == "hybridqa":
        loader = HybridQALoader(data_dir)
    else:
        loader = MetaQALoader(data_dir)
    samples = loader.load(split=args.split, max_samples=args.max_samples)
    return samples


def run_hetero_graphrag(samples, cfg, output_dir: Path, force_rebuild: bool):
    """Run the full HeteroGraphRAG system."""
    logger.info("=" * 60)
    logger.info("Running HeteroGraphRAG (our system)")
    logger.info("=" * 60)

    pipeline = Pipeline(cfg)
    pipeline.build(samples, force_rebuild=force_rebuild)
    evaluator = pipeline.get_evaluator()

    save_path = output_dir / f"hetero_graphrag_{cfg.dataset}_{cfg.dataset}.json"
    report = evaluator.evaluate(samples, save_path=save_path)
    return report


def run_baselines(samples, pipeline: Pipeline, cfg, output_dir: Path):
    """Run all 5 baselines and save their results."""
    from models.answer_generator import OllamaAnswerGenerator
    from models.query_encoder import QueryEncoder

    encoder = QueryEncoder.get_instance(cfg.embedding_model, cfg.device)
    generator = OllamaAnswerGenerator(cfg)
    linker_entities = pipeline.entities

    results = {}

    # Baseline 1: BM25
    logger.info("Running BM25+Reader baseline…")
    bm25 = BM25Baseline(pipeline.text_chunks)
    r = bm25.evaluate(samples, save_path=output_dir / f"bm25_{cfg.dataset}.json")
    results["BM25+Reader"] = r["metrics"]

    # Baseline 2: DPR+FiD
    logger.info("Running DPR+FiD baseline…")
    dpr = DPRFiDBaseline(pipeline.index, encoder, generator, cfg)
    r = dpr.evaluate(samples, save_path=output_dir / f"dpr_fid_{cfg.dataset}.json")
    results["DPR+FiD"] = r["metrics"]

    # Baseline 3: KG-Only
    if pipeline.entities:
        logger.info("Running KG-Only baseline…")
        from retrieval.entity_linker import EntityLinker
        from retrieval.kg_retriever import KGRetriever
        linker = EntityLinker(pipeline.entities)
        kg_ret = KGRetriever(pipeline.entities, cfg)
        kg_only = KGOnlyBaseline(kg_ret, linker, generator, cfg)
        r = kg_only.evaluate(samples, save_path=output_dir / f"kg_only_{cfg.dataset}.json")
        results["KG-Only"] = r["metrics"]

    # Baseline 4: Text-Only RAG
    logger.info("Running Text-Only-RAG baseline…")
    text_rag = TextOnlyRAGBaseline(pipeline.index, encoder, generator, cfg)
    r = text_rag.evaluate(samples, save_path=output_dir / f"text_only_{cfg.dataset}.json")
    results["Text-Only-RAG"] = r["metrics"]

    # Baseline 5: Table-Only
    if pipeline.table_rows:
        logger.info("Running Table-Only baseline…")
        from retrieval.table_retriever import TableRetriever
        table_ret = TableRetriever(pipeline.index, cfg)
        table_ret.build_tfidf(pipeline.table_rows)
        table_only = TableOnlyBaseline(table_ret, encoder, generator, cfg)
        r = table_only.evaluate(samples, save_path=output_dir / f"table_only_{cfg.dataset}.json")
        results["Table-Only"] = r["metrics"]

    return results


def main():
    args = parse_args()
    cfg = get_config(args.dataset, device=args.device)
    output_dir = Path(args.output_dir) / args.dataset
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Dataset: {args.dataset} | Split: {args.split} | Device: {args.device}")

    samples = load_dataset(args, cfg)
    logger.info(f"Loaded {len(samples)} samples")

    # Build pipeline
    pipeline = Pipeline(cfg)
    pipeline.build(samples, force_rebuild=args.force_rebuild)

    # Run HeteroGraphRAG
    evaluator = pipeline.get_evaluator()
    save_path = output_dir / f"hetero_graphrag_{args.split}.json"
    hetero_results = evaluator.evaluate(samples, save_path=save_path)

    all_results = {"HeteroGraphRAG (ours)": hetero_results["metrics"]}

    # Run baselines if requested
    if args.run_baselines:
        baseline_results = run_baselines(samples, pipeline, cfg, output_dir)
        all_results.update(baseline_results)

    # Save combined results for paper table generation
    combined_path = output_dir / f"all_results_{args.split}.json"
    with open(combined_path, "w") as f:
        json.dump(all_results, f, indent=2)
    logger.success(f"Combined results saved to {combined_path}")

    return all_results


if __name__ == "__main__":
    main()
