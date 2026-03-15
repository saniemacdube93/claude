"""
WebQSP Dataset Loader
---------------------
WebQSP: 4,737 complex questions over Freebase KG (1–2 hop).
HuggingFace: rmanluo/RoG-webqsp

Each sample has:
  - question: natural language question
  - answer: list of entity names/strings
  - graph: dict with 'nodes' and 'edges' lists (KG subgraph)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

from loguru import logger

from .base_loader import QASample, KGTriple


class WebQSPLoader:
    """Load and parse the WebQSP dataset."""

    HF_REPO = "rmanluo/RoG-webqsp"

    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir) / "webqsp"

    def load(self, split: str = "test", max_samples: Optional[int] = None) -> List[QASample]:
        """
        Load WebQSP split.

        Parameters
        ----------
        split : "train" | "validation" | "test"
        max_samples : if set, truncate for quick smoke tests
        """
        # Try HuggingFace first
        try:
            return self._load_from_hf(split, max_samples)
        except Exception as e:
            logger.warning(f"HF load failed ({e}), falling back to local JSON")
            return self._load_from_json(split, max_samples)

    def _load_from_hf(self, split: str, max_samples: Optional[int]) -> List[QASample]:
        from datasets import load_dataset
        logger.info(f"Loading WebQSP/{split} from HuggingFace…")
        ds = load_dataset(self.HF_REPO, split=split, trust_remote_code=True)
        samples = []
        for idx, row in enumerate(ds):
            if max_samples and idx >= max_samples:
                break
            samples.append(self._parse_hf_row(row, split))
        logger.success(f"Loaded {len(samples)} WebQSP samples ({split})")
        return samples

    def _parse_hf_row(self, row: dict, split: str) -> QASample:
        qid = str(row.get("id", row.get("question_id", f"webqsp_{id(row)}")))
        question = row.get("question", "")
        # Answers may be a list of strings or list of dicts
        raw_answers = row.get("answer", row.get("answers", []))
        gold_answers = self._normalise_answers(raw_answers)

        # KG graph from RoG-webqsp format
        kg_triples = []
        graph = row.get("graph", {})
        if isinstance(graph, dict):
            edges = graph.get("edges", [])
            for e in edges:
                if isinstance(e, (list, tuple)) and len(e) >= 3:
                    kg_triples.append(KGTriple(head=str(e[0]), relation=str(e[1]), tail=str(e[2])))

        # Seed entities (topic entities for the question)
        topic_entities = row.get("topic_entity", row.get("entities", []))
        if isinstance(topic_entities, str):
            topic_entities = [topic_entities]
        elif isinstance(topic_entities, dict):
            topic_entities = list(topic_entities.keys())

        return QASample(
            question_id=qid,
            question=question,
            gold_answers=gold_answers,
            kg_entities=topic_entities,
            source="webqsp",
            split=split,
            raw={"triples": [vars(t) for t in kg_triples]},
        )

    def _load_from_json(self, split: str, max_samples: Optional[int]) -> List[QASample]:
        """Load from locally saved JSON files."""
        file_map = {
            "train": self.data_dir / "train.json",
            "validation": self.data_dir / "validation.json",
            "test": self.data_dir / "test.json",
        }
        path = file_map.get(split)
        if not path or not path.exists():
            raise FileNotFoundError(
                f"WebQSP {split} not found at {path}. "
                f"Run: python -m hetero_graphrag_qa.data.downloaders.download_datasets"
            )
        with open(path) as f:
            records = json.load(f)
        samples = []
        for idx, row in enumerate(records):
            if max_samples and idx >= max_samples:
                break
            samples.append(self._parse_hf_row(row, split))
        logger.success(f"Loaded {len(samples)} WebQSP samples from {path}")
        return samples

    @staticmethod
    def _normalise_answers(raw) -> List[str]:
        if isinstance(raw, str):
            return [raw.strip().lower()]
        if isinstance(raw, list):
            out = []
            for a in raw:
                if isinstance(a, str):
                    out.append(a.strip().lower())
                elif isinstance(a, dict):
                    val = a.get("answer_argument", a.get("name", a.get("id", "")))
                    if val:
                        out.append(str(val).strip().lower())
            return list(set(out)) if out else ["unknown"]
        return ["unknown"]
