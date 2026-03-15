"""
Ablation Study Runner
---------------------
Systematically removes one component at a time to measure each component's
contribution. Produces Table 2 of the paper.

Ablations:
  1. Full model (HeteroGraphRAG)
  2. w/o Text source (use_text_source=False)
  3. w/o KG source (use_kg_source=False)
  4. w/o Table source (use_table_source=False)
  5. w/o HGT (use_hgt=False → simple MLP fusion)
  6. w/o Entity Linking (use_entity_linking=False, random KG seeds)
  7. w/o Source Fusion (use_fusion=False, text only with equal weights)

Usage:
  python -m experiments.run_ablation --dataset hybridqa --split validation
"""
from __future__ import annotations

import argparse
import copy
import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Dict, List

from loguru import logger

from configs.base_config import get_config
from data import HybridQALoader, WebQSPLoader
from experiments.pipeline import Pipeline


ABLATION_CONFIGS = [
    ("Full Model",           {}),
    ("w/o Text Source",      {"use_text_source": False}),
    ("w/o KG Source",        {"use_kg_source": False}),
    ("w/o Table Source",     {"use_table_source": False}),
    ("w/o Entity Linking",   {"use_entity_linking": False}),
    ("w/o Source Fusion",    {"use_fusion": False, "use_kg_source": False, "use_table_source": False}),
]


def parse_args():
    parser = argparse.ArgumentParser(description="HeteroGraphRAG Ablation Study")
    parser.add_argument("--dataset", default="hybridqa", choices=["webqsp", "hybridqa"])
    parser.add_argument("--split", default="validation")
    parser.add_argument("--max_samples", type=int, default=500,
                        help="Samples per ablation (default 500 for speed)")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--output_dir", default="results/ablation")
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output_dir) / args.dataset
    output_dir.mkdir(parents=True, exist_ok=True)

    cfg = get_config(args.dataset, device=args.device)
    data_dir = cfg.data_dir.parent

    if args.dataset == "hybridqa":
        loader = HybridQALoader(data_dir)
    else:
        loader = WebQSPLoader(data_dir)
    samples = loader.load(split=args.split, max_samples=args.max_samples)
    logger.info(f"Ablation: {len(samples)} samples on {args.dataset}/{args.split}")

    # Build base pipeline once (cache it)
    base_pipeline = Pipeline(cfg)
    base_pipeline.build(samples, force_rebuild=False)

    all_results: Dict[str, Dict] = {}

    for ablation_name, overrides in ABLATION_CONFIGS:
        logger.info(f"\n{'='*60}")
        logger.info(f"Ablation: {ablation_name}")
        logger.info(f"Overrides: {overrides}")
        logger.info("=" * 60)

        # Create modified config
        abl_cfg = get_config(args.dataset, device=args.device)
        for k, v in overrides.items():
            setattr(abl_cfg, k, v)

        # Reuse the pre-built pipeline but with modified config
        abl_pipeline = Pipeline(abl_cfg)
        abl_pipeline.text_chunks = base_pipeline.text_chunks
        abl_pipeline.entities = base_pipeline.entities
        abl_pipeline.table_rows = base_pipeline.table_rows
        abl_pipeline.index = base_pipeline.index

        evaluator = abl_pipeline.get_evaluator()
        save_path = output_dir / f"{ablation_name.replace('/', '_').replace(' ', '_')}.json"
        report = evaluator.evaluate(samples, save_path=save_path)
        all_results[ablation_name] = report["metrics"]
        logger.info(f"[{ablation_name}] EM={report['metrics']['EM']:.4f} "
                    f"F1={report['metrics']['F1']:.4f}")

    # Save combined
    combined_path = output_dir / "ablation_results.json"
    with open(combined_path, "w") as f:
        json.dump(all_results, f, indent=2)
    logger.success(f"Ablation results saved to {combined_path}")

    return all_results


if __name__ == "__main__":
    main()
