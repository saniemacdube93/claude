"""
Dense Retriever
---------------
FAISS-based dense retrieval over text chunks and table rows.
Handles query encoding and score normalization.
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np

from ingestion.index_builder import FAISSIndexBuilder
from ingestion.text_ingester import TextChunk
from ingestion.table_ingester import TableRow
from models.query_encoder import QueryEncoder


class DenseRetriever:
    """
    Retrieves top-k text chunks and table rows for a query using FAISS.

    Usage
    -----
    retriever = DenseRetriever(index_builder, encoder, cfg)
    text_results = retriever.retrieve_text(question, top_k=5)
    table_results = retriever.retrieve_tables(question, top_k=3)
    """

    def __init__(self, index: FAISSIndexBuilder, encoder: QueryEncoder, cfg):
        self.index = index
        self.encoder = encoder
        self.cfg = cfg

    def retrieve_text(
        self, query: str, top_k: int = None, query_emb: np.ndarray = None
    ) -> List[Tuple[TextChunk, float]]:
        """Return top-k text chunks for query."""
        top_k = top_k or self.cfg.top_k_text
        emb = query_emb if query_emb is not None else self.encoder.encode_query(query)
        results = self.index.search_text(emb, top_k=top_k)
        return results

    def retrieve_tables(
        self, query: str, top_k: int = None, query_emb: np.ndarray = None
    ) -> List[Tuple[TableRow, float]]:
        """Return top-k table rows for query."""
        top_k = top_k or self.cfg.top_k_table
        emb = query_emb if query_emb is not None else self.encoder.encode_query(query)
        results = self.index.search_table(emb, top_k=top_k)
        return results

    def retrieve_seed_entities(
        self, query_emb: np.ndarray, top_k: int = None
    ) -> List[Tuple[str, float]]:
        """Return candidate KG entity names for traversal seeding."""
        top_k = top_k or self.cfg.top_k_kg
        return self.index.search_kg_entities(query_emb, top_k=top_k)
