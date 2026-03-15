"""
Baseline 2: DPR + FiD-style Answer Generation
----------------------------------------------
Dense Passage Retrieval (using shared BAAI/bge encoder) +
Fusion-in-Decoder style answer generation via Ollama.

Uses the same FAISS text index as HeteroGraphRAG but NO graph or table.
"""
from __future__ import annotations

from typing import List

from baselines.base_baseline import BaseBaseline
from configs.base_config import HeteroGraphRAGConfig
from data.loaders.base_loader import QASample
from ingestion.index_builder import FAISSIndexBuilder
from models.query_encoder import QueryEncoder
from models.answer_generator import OllamaAnswerGenerator, EvidenceBundle


class DPRFiDBaseline(BaseBaseline):
    """
    DPR-style dense retrieval + Ollama reader.
    No knowledge graph. No tables. Text only.
    """

    name = "DPR+FiD"

    def __init__(
        self,
        index: FAISSIndexBuilder,
        encoder: QueryEncoder,
        generator: OllamaAnswerGenerator,
        cfg: HeteroGraphRAGConfig,
    ):
        self.index = index
        self.encoder = encoder
        self.generator = generator
        self.cfg = cfg

    def predict(self, sample: QASample) -> str:
        # Dense retrieval: top-5 text chunks
        query_emb = self.encoder.encode_query(sample.question)
        text_results = self.index.search_text(query_emb, top_k=5)

        # Build evidence (text only, no KG, no tables)
        evidence = EvidenceBundle(
            question=sample.question,
            text_chunks=[chunk for chunk, _ in text_results],
            kg_triples=[],
            table_rows=[],
        )
        result = self.generator.generate(evidence)
        return result.answer
