"""
Fusion Retriever
----------------
Orchestrates retrieval from all three sources and fuses their scores.
This is the top-level retrieval interface used by the experiment runners.

Fusion strategy
---------------
1. Each source retrieves its top-k candidates independently.
2. Scores are normalised to [0, 1] within each source.
3. Weighted sum: score = α_text * S_text + α_kg * S_kg + α_table * S_table
4. Final ranking orders candidates across all sources.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from loguru import logger

from configs.base_config import HeteroGraphRAGConfig
from ingestion.text_ingester import TextChunk
from ingestion.table_ingester import TableRow
from data.loaders.base_loader import KGTriple
from models.answer_generator import EvidenceBundle
from retrieval.dense_retriever import DenseRetriever
from retrieval.kg_retriever import KGRetriever
from retrieval.table_retriever import TableRetriever
from retrieval.entity_linker import EntityLinker
from models.query_encoder import QueryEncoder


@dataclass
class FusionResult:
    """Complete retrieval result for one question."""
    question: str
    query_emb: np.ndarray = field(repr=False)
    # Per-source results
    text_results: List[Tuple[TextChunk, float]] = field(default_factory=list)
    kg_results: List[Tuple[KGTriple, float]] = field(default_factory=list)
    table_results: List[Tuple[TableRow, float]] = field(default_factory=list)
    # Linked entities from entity linker
    linked_entities: List[str] = field(default_factory=list)

    def to_evidence_bundle(self) -> EvidenceBundle:
        return EvidenceBundle(
            question=self.question,
            text_chunks=[tc for tc, _ in self.text_results],
            kg_triples=[t for t, _ in self.kg_results],
            table_rows=[tr for tr, _ in self.table_results],
        )


class FusionRetriever:
    """
    Master retriever that combines text, KG, and table retrieval.

    Parameters
    ----------
    dense_retriever  : DenseRetriever over text and table FAISS indices
    kg_retriever     : KGRetriever over entity adjacency graph
    table_retriever  : TableRetriever (FAISS + TF-IDF hybrid)
    entity_linker    : EntityLinker for question → KG entity mapping
    encoder          : QueryEncoder for shared query embeddings
    cfg              : HeteroGraphRAGConfig
    """

    def __init__(
        self,
        dense_retriever: DenseRetriever,
        kg_retriever: KGRetriever,
        table_retriever: TableRetriever,
        entity_linker: EntityLinker,
        encoder: QueryEncoder,
        cfg: HeteroGraphRAGConfig,
    ):
        self.dense = dense_retriever
        self.kg = kg_retriever
        self.table = table_retriever
        self.linker = entity_linker
        self.encoder = encoder
        self.cfg = cfg

    # ── Main interface ────────────────────────────────────────────────────────

    def retrieve(
        self,
        question: str,
        linked_table_ids: Optional[List[str]] = None,
        seed_entities: Optional[List[str]] = None,
    ) -> FusionResult:
        """
        Full heterogeneous retrieval for one question.

        Parameters
        ----------
        question         : raw question string
        linked_table_ids : pre-linked table IDs (e.g. from HybridQA metadata)
        seed_entities    : pre-linked entity names (e.g. from WebQSP metadata)
        """
        # 1. Encode query (shared across all retrievers)
        query_emb = self.encoder.encode_query(question)

        # 2. Entity linking
        if seed_entities:
            linked = seed_entities
        elif self.cfg.use_entity_linking:
            linked = self.linker.link(question)
        else:
            linked = []

        # 3. Retrieve from each source
        text_results: List[Tuple[TextChunk, float]] = []
        kg_results: List[Tuple[KGTriple, float]] = []
        table_results: List[Tuple[TableRow, float]] = []

        if self.cfg.use_text_source:
            text_results = self.dense.retrieve_text(
                question, top_k=self.cfg.top_k_text, query_emb=query_emb
            )

        if self.cfg.use_kg_source and linked:
            kg_results = self.kg.retrieve(
                seed_entities=linked,
                hop_limit=self.cfg.kg_hop_limit,
                max_triples=self.cfg.max_kg_triples,
                query_emb=query_emb,
            )

        if self.cfg.use_table_source:
            table_results = self.table.retrieve(
                query=question,
                query_emb=query_emb,
                linked_table_ids=linked_table_ids,
            )

        return FusionResult(
            question=question,
            query_emb=query_emb,
            text_results=text_results,
            kg_results=kg_results,
            table_results=table_results,
            linked_entities=linked,
        )

    def retrieve_batch(
        self, questions: List[str], metadata: Optional[List[Dict]] = None
    ) -> List[FusionResult]:
        """Process multiple questions."""
        results = []
        for i, q in enumerate(questions):
            meta = metadata[i] if metadata else {}
            table_ids = meta.get("table_ids")
            entities = meta.get("entities")
            results.append(self.retrieve(q, linked_table_ids=table_ids, seed_entities=entities))
        return results
