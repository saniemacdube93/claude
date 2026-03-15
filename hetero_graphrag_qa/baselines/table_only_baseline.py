"""
Baseline 5: Table-Only QA
--------------------------
Hybrid TF-IDF + dense table retrieval + Ollama reader.
No text passages. No KG. Represents table QA systems (e.g., TaPaS-style).
"""
from __future__ import annotations

from typing import Optional, List

from baselines.base_baseline import BaseBaseline
from configs.base_config import HeteroGraphRAGConfig
from data.loaders.base_loader import QASample
from retrieval.table_retriever import TableRetriever
from models.query_encoder import QueryEncoder
from models.answer_generator import OllamaAnswerGenerator, EvidenceBundle


class TableOnlyBaseline(BaseBaseline):
    """Table retrieval only — no text passages, no KG."""

    name = "Table-Only"

    def __init__(
        self,
        table_retriever: TableRetriever,
        encoder: QueryEncoder,
        generator: OllamaAnswerGenerator,
        cfg: HeteroGraphRAGConfig,
    ):
        self.table_retriever = table_retriever
        self.encoder = encoder
        self.generator = generator
        self.cfg = cfg

    def predict(self, sample: QASample) -> str:
        query_emb = self.encoder.encode_query(sample.question)
        # Extract linked table IDs from sample metadata
        table_ids = [t.get("table_id") for t in sample.tables if isinstance(t, dict)]

        table_results = self.table_retriever.retrieve(
            query=sample.question,
            query_emb=query_emb,
            linked_table_ids=table_ids if table_ids else None,
        )

        evidence = EvidenceBundle(
            question=sample.question,
            text_chunks=[],
            kg_triples=[],
            table_rows=[r for r, _ in table_results],
        )
        result = self.generator.generate(evidence)
        return result.answer
