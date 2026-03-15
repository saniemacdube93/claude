"""
Table Ingestion
---------------
Linearises Wikipedia HTML tables into row-level strings and
generates dense embeddings (same BAAI/bge model as text).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
from loguru import logger
from tqdm import tqdm

from configs.base_config import HeteroGraphRAGConfig
from data.loaders.base_loader import TableRecord
from ingestion.text_ingester import TextIngester


@dataclass
class TableRow:
    """A single table row with its embedding."""
    row_id: str
    table_id: str
    table_title: str
    row_text: str                           # linearised: "Title | col1: val1 | col2: val2"
    headers: List[str] = field(default_factory=list)
    values: List[str] = field(default_factory=list)
    embedding: Optional[np.ndarray] = field(default=None, repr=False)


class TableIngester:
    """
    Converts TableRecord objects into embeddable TableRow objects.

    Strategy
    --------
    1. Linearise each row as:
       "<Table Title> | <col1>: <val1> | <col2>: <val2> | ..."
    2. Embed each row using the shared SentenceTransformer model (BAAI/bge).
    3. Also embed the whole-table summary (header row) as a table anchor node.
    """

    def __init__(self, cfg: HeteroGraphRAGConfig):
        self.cfg = cfg
        self._text_ingester = TextIngester(cfg)   # reuse shared embedding model

    # ── Public API ────────────────────────────────────────────────────────────

    def ingest(self, tables: Dict[str, TableRecord]) -> List[TableRow]:
        """
        Convert all table records into embedded row objects.

        Parameters
        ----------
        tables : dict mapping table_id → TableRecord

        Returns
        -------
        list of TableRow objects with embeddings
        """
        rows: List[TableRow] = []
        for tid, table in tables.items():
            rows.extend(self._table_to_rows(table))

        logger.info(f"Linearised {len(rows)} rows from {len(tables)} tables")
        rows = self._embed_rows(rows)
        return rows

    def ingest_list(self, tables: List[TableRecord]) -> List[TableRow]:
        return self.ingest({t.table_id: t for t in tables})

    # ── Internal helpers ──────────────────────────────────────────────────────

    @staticmethod
    def _table_to_rows(table: TableRecord) -> List[TableRow]:
        """Linearise each data row in the table."""
        result = []
        for ridx, row_cells in enumerate(table.rows):
            pairs = []
            for h, v in zip(table.headers, row_cells):
                v_str = str(v).strip()
                if v_str and v_str.lower() not in {"", "none", "n/a", "-"}:
                    pairs.append(f"{h}: {v_str}")
            row_text = f"{table.title} | " + " | ".join(pairs) if pairs else table.title
            result.append(TableRow(
                row_id=f"{table.table_id}_r{ridx}",
                table_id=table.table_id,
                table_title=table.title,
                row_text=row_text,
                headers=table.headers[:],
                values=[str(c) for c in row_cells],
            ))

        # Also add a "header summary" row representing the whole table
        header_summary = f"{table.title} | Columns: {', '.join(table.headers)}"
        result.append(TableRow(
            row_id=f"{table.table_id}_header",
            table_id=table.table_id,
            table_title=table.title,
            row_text=header_summary,
            headers=table.headers[:],
            values=[],
        ))
        return result

    def _embed_rows(self, rows: List[TableRow]) -> List[TableRow]:
        """Batch-embed all rows using the shared text ingester model."""
        batch_size = self.cfg.embedding_batch_size
        texts = [r.row_text for r in rows]
        all_embeddings = []

        logger.info(f"Embedding {len(texts)} table rows…")
        for i in tqdm(range(0, len(texts), batch_size), desc="Embedding table rows"):
            batch = texts[i : i + batch_size]
            emb = self._text_ingester.model.encode(
                batch,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            all_embeddings.append(emb)

        if all_embeddings:
            emb_matrix = np.vstack(all_embeddings).astype(np.float32)
            for row, emb in zip(rows, emb_matrix):
                row.embedding = emb
        return rows
