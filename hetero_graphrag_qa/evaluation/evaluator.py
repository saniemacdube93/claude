"""
Evaluator
---------
Runs inference + evaluation over a full dataset split and returns structured results.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from loguru import logger
from tqdm import tqdm

from data.loaders.base_loader import QASample
from evaluation.metrics import compute_all_metrics, exact_match, token_f1
from models.answer_generator import OllamaAnswerGenerator, GenerationResult
from retrieval.fusion_retriever import FusionRetriever


@dataclass
class EvalResult:
    """Result for a single QA sample."""
    sample_id: str
    question: str
    gold_answers: List[str]
    prediction: str
    em: float
    f1: float
    attributed_sources: List[str] = field(default_factory=list)
    latency_ms: float = 0.0
    raw_generation: str = ""


class Evaluator:
    """
    Runs the full HeteroGraphRAG pipeline over a list of QASamples and
    computes all evaluation metrics.

    Parameters
    ----------
    retriever  : FusionRetriever (orchestrates all three sources)
    generator  : OllamaAnswerGenerator
    cfg        : HeteroGraphRAGConfig
    """

    def __init__(
        self,
        retriever: FusionRetriever,
        generator: OllamaAnswerGenerator,
        cfg,
    ):
        self.retriever = retriever
        self.generator = generator
        self.cfg = cfg

    def evaluate(
        self,
        samples: List[QASample],
        save_path: Optional[Path] = None,
    ) -> Dict:
        """
        Run inference and evaluation over all samples.

        Returns
        -------
        dict with aggregate metric scores and per-sample results
        """
        per_sample: List[EvalResult] = []

        logger.info(f"Evaluating {len(samples)} samples…")
        for sample in tqdm(samples, desc="Evaluating"):
            result = self._evaluate_single(sample)
            per_sample.append(result)

        # Aggregate metrics
        predictions = [r.prediction for r in per_sample]
        golds = [r.gold_answers for r in per_sample]
        metrics = compute_all_metrics(predictions, golds)

        # Add source attribution accuracy
        total_attributed = sum(
            1 for r in per_sample if r.attributed_sources
        )
        metrics["source_attribution_pct"] = total_attributed / len(per_sample) if per_sample else 0.0

        # Latency stats
        latencies = [r.latency_ms for r in per_sample]
        metrics["mean_latency_ms"] = float(np.mean(latencies))
        metrics["p95_latency_ms"] = float(np.percentile(latencies, 95))

        report = {
            "metrics": metrics,
            "per_sample": [vars(r) for r in per_sample],
            "n_samples": len(samples),
        }

        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            with open(save_path, "w") as f:
                json.dump(report, f, indent=2)
            logger.success(f"Results saved to {save_path}")

        self._print_summary(metrics)
        return report

    # ── Internal ──────────────────────────────────────────────────────────────

    def _evaluate_single(self, sample: QASample) -> EvalResult:
        t0 = time.time()

        # Retrieve evidence from all sources
        table_ids = [t.get("table_id") for t in sample.tables if isinstance(t, dict)]
        fusion_result = self.retriever.retrieve(
            question=sample.question,
            linked_table_ids=table_ids if table_ids else None,
            seed_entities=sample.kg_entities if sample.kg_entities else None,
        )

        # Generate answer
        evidence = fusion_result.to_evidence_bundle()
        gen: GenerationResult = self.generator.generate(evidence)

        latency = (time.time() - t0) * 1000

        return EvalResult(
            sample_id=sample.question_id,
            question=sample.question,
            gold_answers=sample.gold_answers,
            prediction=gen.answer,
            em=exact_match(gen.answer, sample.gold_answers),
            f1=token_f1(gen.answer, sample.gold_answers),
            attributed_sources=gen.attributed_sources,
            latency_ms=latency,
            raw_generation=gen.raw_response,
        )

    @staticmethod
    def _print_summary(metrics: Dict):
        logger.info("=" * 50)
        logger.info("EVALUATION RESULTS")
        logger.info("=" * 50)
        for k, v in metrics.items():
            if isinstance(v, float):
                logger.info(f"  {k:30s}: {v:.4f}")
            else:
                logger.info(f"  {k:30s}: {v}")
        logger.info("=" * 50)
