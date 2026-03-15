"""
Heterogeneous graph node type definitions.
Each node type corresponds to one knowledge source.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np


@dataclass
class TextChunkNode:
    node_id: str
    text: str
    source_doc: str
    embedding: np.ndarray = field(repr=False)
    # Graph index (assigned during graph construction)
    graph_idx: int = -1


@dataclass
class KGEntityNode:
    node_id: str                  # entity name or Freebase MID
    name: str
    embedding: np.ndarray = field(repr=False)
    graph_idx: int = -1


@dataclass
class TableRowNode:
    node_id: str                  # f"{table_id}_r{row_idx}"
    table_id: str
    table_title: str
    row_text: str
    embedding: np.ndarray = field(repr=False)
    graph_idx: int = -1


@dataclass
class QuestionNode:
    node_id: str
    question: str
    embedding: np.ndarray = field(repr=False)
    graph_idx: int = -1


# ── Type aliases ──────────────────────────────────────────────────────────────
NODE_TYPES = ["text_chunk", "kg_entity", "table_row", "question"]
EDGE_TYPES = [
    ("text_chunk", "text_similar", "text_chunk"),
    ("kg_entity", "kg_relation", "kg_entity"),
    ("table_row", "table_text_link", "text_chunk"),
    ("text_chunk", "table_text_link_rev", "table_row"),
    ("text_chunk", "entity_mention", "kg_entity"),
    ("kg_entity", "entity_mention_rev", "text_chunk"),
    ("question", "asks_about", "kg_entity"),
    ("question", "asks_about_text", "text_chunk"),
    ("question", "asks_about_table", "table_row"),
]
