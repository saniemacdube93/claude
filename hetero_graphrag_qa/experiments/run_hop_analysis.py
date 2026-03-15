"""
Hop Complexity Analysis (MetaQA)
---------------------------------
Evaluates HeteroGraphRAG and KG-Only baseline across 1/2/3-hop MetaQA splits.
Produces Table 3 of the paper.

Usage:
  python -m experiments.run_hop_analysis --device mps
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from loguru import logger

from configs.base_config import get_config
from data.loaders.metaqa_loader import MetaQALoader
from experiments.pipeline import Pipeline
from baselines import KGOnlyBaseline
from retrieval.entity_linker import EntityLinker
from retrieval.kg_retriever import KGRetriever
from models.answer_generator import OllamaAnswerGenerator


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_samples", type=int, default=1000)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--output_dir", default="results/hop_analysis")
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_results = {}

    for hop in [1, 2, 3]:
        logger.info(f"\n{'='*60}")
        logger.info(f"MetaQA {hop}-hop analysis")
        logger.info("=" * 60)

        cfg = get_config("metaqa", device=args.device, metaqa_hop=hop)
        data_dir = cfg.data_dir.parent
        loader = MetaQALoader(data_dir)
        samples = loader.load(split="test", hop=hop, max_samples=args.max_samples)

        # Build pipeline
        pipeline = Pipeline(cfg)
        pipeline.build(samples)

        # HeteroGraphRAG
        evaluator = pipeline.get_evaluator()
        report = evaluator.evaluate(
            samples,
            save_path=output_dir / f"hetero_graphrag_{hop}hop.json"
        )
        all_results[f"HeteroGraphRAG_{hop}hop"] = report["metrics"]

        # KG-Only baseline for comparison
        generator = OllamaAnswerGenerator(cfg)
        linker = EntityLinker(pipeline.entities)
        kg_ret = KGRetriever(pipeline.entities, cfg)
        kg_only = KGOnlyBaseline(kg_ret, linker, generator, cfg)
        r = kg_only.evaluate(
            samples,
            save_path=output_dir / f"kg_only_{hop}hop.json"
        )
        all_results[f"KG-Only_{hop}hop"] = r["metrics"]

        logger.info(f"{hop}-hop | HeteroGraphRAG EM={report['metrics']['EM']:.4f} | "
                    f"KG-Only EM={r['metrics']['EM']:.4f}")

    # Save combined
    with open(output_dir / "hop_analysis.json", "w") as f:
        json.dump(all_results, f, indent=2)
    logger.success(f"Hop analysis saved to {output_dir}")
    return all_results


if __name__ == "__main__":
    main()
