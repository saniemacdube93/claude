"""
HybridQA Dataset Loader
-----------------------
HybridQA: 69,611 Q/A over Wikipedia tables + linked passages.
Each question requires reasoning over BOTH a table AND linked text.

HuggingFace: TREC-AToMiC/HybridQA  (or wenhuchen/HybridQA)
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import List, Optional, Dict

from loguru import logger

from .base_loader import QASample, TableRecord


class HybridQALoader:
    """Load and parse the HybridQA dataset (table + text QA)."""

    HF_REPO = "wenhuchen/HybridQA"

    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir) / "hybridqa"
        self._tables: Optional[Dict[str, TableRecord]] = None

    # ── Public API ────────────────────────────────────────────────────────────

    def load(self, split: str = "validation", max_samples: Optional[int] = None) -> List[QASample]:
        """Load HybridQA split. split ∈ {'train', 'validation', 'test'}"""
        try:
            return self._load_from_hf(split, max_samples)
        except Exception as e:
            logger.warning(f"HF load failed ({e}), falling back to local JSON")
            return self._load_from_json(split, max_samples)

    def load_tables(self) -> Dict[str, TableRecord]:
        """Load all Wikipedia tables (cached after first call)."""
        if self._tables is not None:
            return self._tables

        table_path = self.data_dir / "tables.json"
        if not table_path.exists():
            logger.warning(f"Tables file not found at {table_path}; table retrieval disabled")
            self._tables = {}
            return self._tables

        with open(table_path) as f:
            raw_tables = json.load(f)

        self._tables = {}
        for tid, tdata in raw_tables.items():
            self._tables[tid] = self._parse_table(tid, tdata)

        logger.success(f"Loaded {len(self._tables)} Wikipedia tables")
        return self._tables

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _load_from_hf(self, split: str, max_samples: Optional[int]) -> List[QASample]:
        from datasets import load_dataset
        logger.info(f"Loading HybridQA/{split} from HuggingFace…")
        ds = load_dataset(self.HF_REPO, split=split, trust_remote_code=True)
        samples = []
        for idx, row in enumerate(ds):
            if max_samples and idx >= max_samples:
                break
            samples.append(self._parse_row(row, split))
        logger.success(f"Loaded {len(samples)} HybridQA samples ({split})")
        return samples

    def _load_from_json(self, split: str, max_samples: Optional[int]) -> List[QASample]:
        file_map = {
            "train": self.data_dir / "train.json",
            "validation": self.data_dir / "validation.json",
            "test": self.data_dir / "test.json",
        }
        path = file_map.get(split)
        if not path or not path.exists():
            raise FileNotFoundError(
                f"HybridQA {split} not found at {path}. "
                f"Run: python -m hetero_graphrag_qa.data.downloaders.download_datasets"
            )
        with open(path) as f:
            records = json.load(f)
        if isinstance(records, dict):
            records = list(records.values())
        samples = []
        for idx, row in enumerate(records):
            if max_samples and idx >= max_samples:
                break
            samples.append(self._parse_row(row, split))
        logger.success(f"Loaded {len(samples)} HybridQA samples from {path}")
        return samples

    def _parse_row(self, row: dict, split: str) -> QASample:
        qid = str(row.get("question_id", row.get("uid", id(row))))
        question = row.get("question", "")
        answer = row.get("answer-text", row.get("answer", ""))
        gold_answers = [answer.strip().lower()] if answer else ["unknown"]

        # Linked passages from the row (list of passage strings)
        passages = []
        for link in row.get("passage_links", row.get("passages", [])):
            if isinstance(link, str):
                passages.append(link)
            elif isinstance(link, dict):
                passages.append(link.get("passage", link.get("text", "")))

        # Table ID
        table_id = row.get("table_id", "")
        tables_data = []
        if table_id:
            tables_data = [{"table_id": table_id}]

        return QASample(
            question_id=qid,
            question=question,
            gold_answers=gold_answers,
            passages=passages,
            tables=tables_data,
            source="hybridqa",
            split=split,
            raw=row,
        )

    @staticmethod
    def _parse_table(tid: str, tdata: dict) -> TableRecord:
        headers = [col.get("column_name", col) if isinstance(col, dict) else str(col)
                   for col in tdata.get("header", [])]
        rows = []
        for row in tdata.get("rows", []):
            if isinstance(row, list):
                cells = [cell.get("value", cell) if isinstance(cell, dict) else str(cell)
                         for cell in row]
                rows.append(cells)
        return TableRecord(
            table_id=tid,
            title=tdata.get("title", tid),
            headers=headers,
            rows=rows,
            section_title=tdata.get("section_title", ""),
            url=tdata.get("url", ""),
        )
