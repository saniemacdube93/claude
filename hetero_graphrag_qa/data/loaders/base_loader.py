"""Shared data structures for all dataset loaders."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any


@dataclass
class QASample:
    """Universal QA sample across all datasets."""
    question_id: str
    question: str
    gold_answers: List[str]                  # normalised answer strings
    # Source-specific context (may be empty at load time)
    kg_entities: List[str] = field(default_factory=list)   # seed entity IDs
    passages: List[str] = field(default_factory=list)      # linked text passages
    tables: List[Dict[str, Any]] = field(default_factory=list)  # linked tables
    # Metadata
    source: str = ""                          # "webqsp" | "hybridqa" | "metaqa"
    split: str = "test"
    hop: Optional[int] = None                 # MetaQA hop count
    raw: Optional[Dict[str, Any]] = None      # original raw record


@dataclass
class KGTriple:
    head: str
    relation: str
    tail: str
    head_id: Optional[str] = None
    tail_id: Optional[str] = None


@dataclass
class TableRecord:
    table_id: str
    title: str
    headers: List[str]
    rows: List[List[str]]
    section_title: str = ""
    url: str = ""

    def to_linear(self) -> str:
        """Linearize table to a string for embedding."""
        lines = [f"Table: {self.title}"]
        lines.append(" | ".join(self.headers))
        for row in self.rows:
            lines.append(" | ".join(str(c) for c in row))
        return "\n".join(lines)

    def row_strings(self) -> List[str]:
        """Return each row as a standalone string."""
        out = []
        for row in self.rows:
            pairs = [f"{h}: {v}" for h, v in zip(self.headers, row)]
            out.append(f"{self.title} | " + " | ".join(pairs))
        return out
