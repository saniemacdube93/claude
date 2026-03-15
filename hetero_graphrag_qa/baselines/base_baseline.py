"""Base class for all baselines."""
from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Optional

from loguru import logger
from tqdm import tqdm

from data.loaders.base_loader import QASample
from evaluation.metrics import compute_all_metrics, exact_match, token_f1
from evaluation.evaluator import EvalResult


class BaseBaseline(ABC):
    """Abstract base for all baseline systems."""

    name: str = "baseline"

    @abstractmethod
    def predict(self, sample: QASample) -> str:
        """Return a single answer string for one QASample."""

    def evaluate(
        self, samples: List[QASample], save_path: Optional[Path] = None
    ) -> Dict:
        """Evaluate over a list of QASamples and return metrics."""
        per_sample: List[EvalResult] = []

        logger.info(f"[{self.name}] Evaluating {len(samples)} samples…")
        for sample in tqdm(samples, desc=f"{self.name}"):
            t0 = time.time()
            try:
                pred = self.predict(sample)
            except Exception as e:
                logger.warning(f"Prediction failed for {sample.question_id}: {e}")
                pred = "Unknown"
            latency = (time.time() - t0) * 1000

            per_sample.append(EvalResult(
                sample_id=sample.question_id,
                question=sample.question,
                gold_answers=sample.gold_answers,
                prediction=pred,
                em=exact_match(pred, sample.gold_answers),
                f1=token_f1(pred, sample.gold_answers),
                latency_ms=latency,
            ))

        predictions = [r.prediction for r in per_sample]
        golds = [r.gold_answers for r in per_sample]
        metrics = compute_all_metrics(predictions, golds)
        metrics["model"] = self.name

        report = {
            "model": self.name,
            "metrics": metrics,
            "per_sample": [vars(r) for r in per_sample],
            "n_samples": len(samples),
        }

        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            with open(save_path, "w") as f:
                json.dump(report, f, indent=2)
            logger.success(f"[{self.name}] Results saved to {save_path}")

        self._print_summary(metrics)
        return report

    def _print_summary(self, metrics: Dict):
        logger.info(f"[{self.name}] EM={metrics.get('EM', 0):.4f} "
                    f"F1={metrics.get('F1', 0):.4f} "
                    f"ROUGE-L={metrics.get('ROUGE-L', 0):.4f}")
