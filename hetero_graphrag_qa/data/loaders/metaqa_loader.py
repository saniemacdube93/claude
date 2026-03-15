"""
MetaQA Dataset Loader
---------------------
MetaQA: Movie QA over a Freebase-style KG.
  - 1-hop: ~96K training, ~9.9K test
  - 2-hop: ~118K training, ~14.8K test
  - 3-hop: ~114K training, ~14.3K test

HuggingFace: rmanluo/RoG-metaqa3
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

from loguru import logger

from .base_loader import QASample, KGTriple


class MetaQALoader:
    """Load MetaQA (1/2/3-hop) for KG-only ablation studies."""

    HF_REPO = "rmanluo/RoG-metaqa3"

    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir) / "metaqa"

    def load(
        self, split: str = "test", hop: int = 2, max_samples: Optional[int] = None
    ) -> List[QASample]:
        """
        Load MetaQA samples.
        split ∈ {'train', 'validation', 'test'}
        hop ∈ {1, 2, 3}
        """
        try:
            return self._load_from_hf(split, hop, max_samples)
        except Exception as e:
            logger.warning(f"HF load failed ({e}), falling back to local files")
            return self._load_from_local(split, hop, max_samples)

    def _load_from_hf(self, split: str, hop: int, max_samples: Optional[int]) -> List[QASample]:
        from datasets import load_dataset
        logger.info(f"Loading MetaQA {hop}-hop/{split} from HuggingFace…")
        ds = load_dataset(self.HF_REPO, split=split, trust_remote_code=True)
        samples = []
        for idx, row in enumerate(ds):
            if max_samples and idx >= max_samples:
                break
            samples.append(self._parse_row(row, split, hop))
        logger.success(f"Loaded {len(samples)} MetaQA {hop}-hop samples ({split})")
        return samples

    def _load_from_local(self, split: str, hop: int, max_samples: Optional[int]) -> List[QASample]:
        """Load from locally formatted text files (MetaQA raw format: q\ta1|a2)."""
        fname = f"{hop}hop_{split}.txt"
        path = self.data_dir / str(hop) + "hop" / fname
        if not path.exists():
            path = self.data_dir / fname
        if not path.exists():
            raise FileNotFoundError(
                f"MetaQA file not found: {path}. "
                f"Run: python -m hetero_graphrag_qa.data.downloaders.download_datasets"
            )
        samples = []
        with open(path) as f:
            for idx, line in enumerate(f):
                if max_samples and idx >= max_samples:
                    break
                line = line.strip()
                if not line:
                    continue
                parts = line.split("\t")
                if len(parts) < 2:
                    continue
                question = parts[0].strip()
                answers = [a.strip().lower() for a in parts[1].split("|")]
                samples.append(QASample(
                    question_id=f"metaqa_{hop}hop_{idx}",
                    question=question,
                    gold_answers=answers,
                    source="metaqa",
                    split=split,
                    hop=hop,
                ))
        logger.success(f"Loaded {len(samples)} MetaQA {hop}-hop samples from {path}")
        return samples

    @staticmethod
    def _parse_row(row: dict, split: str, hop: int) -> QASample:
        qid = str(row.get("id", row.get("question_id", f"metaqa_{id(row)}")))
        question = row.get("question", "")
        raw_answers = row.get("answer", row.get("answers", []))
        if isinstance(raw_answers, str):
            gold_answers = [raw_answers.strip().lower()]
        elif isinstance(raw_answers, list):
            gold_answers = [str(a).strip().lower() for a in raw_answers]
        else:
            gold_answers = ["unknown"]

        kg_entities = []
        graph = row.get("graph", {})
        if isinstance(graph, dict):
            nodes = graph.get("nodes", [])
            kg_entities = [str(n) for n in nodes]

        return QASample(
            question_id=qid,
            question=question,
            gold_answers=gold_answers,
            kg_entities=kg_entities,
            source="metaqa",
            split=split,
            hop=hop,
            raw=row,
        )
