"""
Baseline 3: KG-Only KGQA
-------------------------
Entity linking + BFS KG traversal, no text or table sources.
Represents classic KGQA approaches.
"""
from __future__ import annotations

from baselines.base_baseline import BaseBaseline
from configs.base_config import HeteroGraphRAGConfig
from data.loaders.base_loader import QASample
from retrieval.entity_linker import EntityLinker
from retrieval.kg_retriever import KGRetriever
from models.answer_generator import OllamaAnswerGenerator, EvidenceBundle


class KGOnlyBaseline(BaseBaseline):
    """KG traversal only — no text passages, no tables."""

    name = "KG-Only"

    def __init__(
        self,
        kg_retriever: KGRetriever,
        entity_linker: EntityLinker,
        generator: OllamaAnswerGenerator,
        cfg: HeteroGraphRAGConfig,
    ):
        self.kg = kg_retriever
        self.linker = entity_linker
        self.generator = generator
        self.cfg = cfg

    def predict(self, sample: QASample) -> str:
        # Entity linking
        seeds = sample.kg_entities or self.linker.link(sample.question)

        # KG traversal
        kg_results = self.kg.retrieve(
            seed_entities=seeds,
            hop_limit=self.cfg.kg_hop_limit,
            max_triples=self.cfg.max_kg_triples,
        )

        evidence = EvidenceBundle(
            question=sample.question,
            text_chunks=[],
            kg_triples=[t for t, _ in kg_results],
            table_rows=[],
        )

        # Simple heuristic: if only 1-hop triples, return tail of first triple
        if kg_results and not self.generator.client:
            tails = [t.tail for t, _ in kg_results[:5]]
            return tails[0] if tails else "Unknown"

        result = self.generator.generate(evidence)
        return result.answer
