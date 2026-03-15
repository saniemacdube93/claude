"""
Table Retriever
---------------
Hybrid table retrieval combining:
1. TF-IDF keyword matching (fast, handles exact entity names)
2. Dense similarity via FAISS (semantic matching)

For HybridQA: tables are pre-linked to questions via table_id.
For general use: both methods are used and scores are combined.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from loguru import logger

from ingestion.table_ingester import TableRow
from ingestion.index_builder import FAISSIndexBuilder


class TableRetriever:
    """
    Retrieves relevant table rows for a query using hybrid TF-IDF + dense retrieval.
    """

    def __init__(self, index: FAISSIndexBuilder, cfg):
        self.index = index
        self.cfg = cfg
        self._tfidf = None
        self._tfidf_matrix = None
        self._tfidf_rows: List[TableRow] = []

    # ── Public API ────────────────────────────────────────────────────────────

    def build_tfidf(self, rows: List[TableRow]):
        """Build TF-IDF index over table rows. Called once after ingestion."""
        from sklearn.feature_extraction.text import TfidfVectorizer
        self._tfidf_rows = rows
        texts = [r.row_text for r in rows]
        logger.info(f"Building TF-IDF index over {len(texts)} table rows…")
        self._tfidf = TfidfVectorizer(
            max_features=50_000, ngram_range=(1, 2), sublinear_tf=True
        )
        self._tfidf_matrix = self._tfidf.fit_transform(texts)
        logger.success("TF-IDF index built")

    def retrieve(
        self,
        query: str,
        query_emb: np.ndarray,
        top_k: int = None,
        linked_table_ids: Optional[List[str]] = None,
    ) -> List[Tuple[TableRow, float]]:
        """
        Retrieve top-k table rows for query.

        Parameters
        ----------
        query            : raw question string
        query_emb        : query embedding for dense retrieval
        top_k            : number of rows to return
        linked_table_ids : if provided (e.g. from HybridQA), prioritise these tables
        """
        top_k = top_k or self.cfg.top_k_table * 2

        dense_results = self.index.search_table(query_emb, top_k=top_k)
        sparse_results = self._tfidf_search(query, top_k=top_k)

        combined = self._fusion(dense_results, sparse_results, alpha=0.5)

        # Boost rows from linked tables (HybridQA provides table_id)
        if linked_table_ids:
            linked_ids_set = set(linked_table_ids)
            boosted = []
            for row, score in combined:
                boost = 0.3 if row.table_id in linked_ids_set else 0.0
                boosted.append((row, score + boost))
            combined = sorted(boosted, key=lambda x: -x[1])

        return combined[: self.cfg.top_k_table]

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _tfidf_search(self, query: str, top_k: int) -> List[Tuple[TableRow, float]]:
        if self._tfidf is None or self._tfidf_matrix is None:
            return []
        from sklearn.metrics.pairwise import cosine_similarity
        q_vec = self._tfidf.transform([query])
        scores = cosine_similarity(q_vec, self._tfidf_matrix).flatten()
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [
            (self._tfidf_rows[i], float(scores[i]))
            for i in top_indices
            if scores[i] > 0
        ]

    @staticmethod
    def _fusion(
        dense: List[Tuple[TableRow, float]],
        sparse: List[Tuple[TableRow, float]],
        alpha: float = 0.5,
    ) -> List[Tuple[TableRow, float]]:
        """Reciprocal Rank Fusion of dense and sparse results."""
        scores: Dict[str, float] = {}
        objects: Dict[str, TableRow] = {}

        for rank, (row, score) in enumerate(dense):
            rid = row.row_id
            scores[rid] = scores.get(rid, 0.0) + alpha * (1 / (rank + 60))
            objects[rid] = row

        for rank, (row, score) in enumerate(sparse):
            rid = row.row_id
            scores[rid] = scores.get(rid, 0.0) + (1 - alpha) * (1 / (rank + 60))
            objects[rid] = row

        return sorted(
            [(objects[rid], sc) for rid, sc in scores.items()],
            key=lambda x: -x[1],
        )
