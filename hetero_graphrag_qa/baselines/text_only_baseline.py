"""
Baseline 4: Text-Only RAG
--------------------------
Dense retrieval over text passages + Ollama answer generation.
No KG traversal. No tables. Represents vanilla RAG.
"""
from __future__ import annotations

from baselines.base_baseline import BaseBaseline
from configs.base_config import HeteroGraphRAGConfig
from data.loaders.base_loader import QASample
from ingestion.index_builder import FAISSIndexBuilder
from models.query_encoder import QueryEncoder
from models.answer_generator import OllamaAnswerGenerator, EvidenceBundle


class TextOnlyRAGBaseline(BaseBaseline):
    """Vanilla RAG: dense text retrieval only."""

    name = "Text-Only-RAG"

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
        query_emb = self.encoder.encode_query(sample.question)
        text_results = self.index.search_text(query_emb, top_k=self.cfg.top_k_text)

        evidence = EvidenceBundle(
            question=sample.question,
            text_chunks=[c for c, _ in text_results],
            kg_triples=[],
            table_rows=[],
        )
        result = self.generator.generate(evidence)
        return result.answer
