"""
Pipeline Orchestration
----------------------
Builds the complete HeteroGraphRAG pipeline from config:
  1. Load dataset
  2. Ingest all three sources (text, KG, tables)
  3. Build FAISS indices
  4. Initialise retrieval + generation components
  5. Return ready-to-use Evaluator

Usage:
  pipeline = Pipeline(cfg)
  pipeline.build(samples)
  evaluator = pipeline.get_evaluator()
"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, List, Optional

from loguru import logger

from configs.base_config import HeteroGraphRAGConfig
from data.loaders.base_loader import QASample, KGTriple
from ingestion.text_ingester import TextIngester, TextChunk
from ingestion.kg_ingester import KGIngester, KGEntity
from ingestion.table_ingester import TableIngester, TableRow
from ingestion.index_builder import FAISSIndexBuilder
from models.query_encoder import QueryEncoder
from models.answer_generator import OllamaAnswerGenerator
from retrieval.entity_linker import EntityLinker
from retrieval.dense_retriever import DenseRetriever
from retrieval.kg_retriever import KGRetriever
from retrieval.table_retriever import TableRetriever
from retrieval.fusion_retriever import FusionRetriever
from evaluation.evaluator import Evaluator


class Pipeline:
    """End-to-end HeteroGraphRAG pipeline."""

    def __init__(self, cfg: HeteroGraphRAGConfig):
        self.cfg = cfg
        self.encoder = QueryEncoder.get_instance(cfg.embedding_model, cfg.device)
        self.generator = OllamaAnswerGenerator(cfg)

        # Will be populated after build()
        self.text_chunks: List[TextChunk] = []
        self.entities: Dict[str, KGEntity] = {}
        self.table_rows: List[TableRow] = []
        self.index: Optional[FAISSIndexBuilder] = None

    def build(
        self,
        samples: List[QASample],
        force_rebuild: bool = False,
    ):
        """
        Ingest data and build all indices.
        If processed data exists on disk, loads from cache (unless force_rebuild=True).
        """
        cache_dir = self.cfg.processed_dir / self.cfg.dataset
        index_dir = self.cfg.index_dir / self.cfg.dataset
        cache_dir.mkdir(parents=True, exist_ok=True)

        if self._cache_exists(cache_dir) and not force_rebuild:
            logger.info("Loading cached ingested data…")
            self._load_cache(cache_dir)
        else:
            logger.info("Building pipeline from scratch…")
            self._ingest(samples)
            self._save_cache(cache_dir)

        # Build / load FAISS indices
        self.index = FAISSIndexBuilder(index_dir, dim=self.cfg.embedding_dim)
        if not (index_dir / "text.faiss").exists() or force_rebuild:
            if self.text_chunks:
                self.index.build_text_index(self.text_chunks)
            if self.table_rows:
                self.index.build_table_index(self.table_rows)
            if self.entities:
                self.index.build_kg_index(self.entities)
            self.index.save()
        else:
            self.index.load()

        logger.success("Pipeline ready.")

    def get_evaluator(self) -> Evaluator:
        """Return a ready-to-use Evaluator."""
        retriever = self._build_retriever()
        return Evaluator(retriever=retriever, generator=self.generator, cfg=self.cfg)

    def get_fusion_retriever(self) -> FusionRetriever:
        return self._build_retriever()

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _ingest(self, samples: List[QASample]):
        """Run full ingestion over samples."""
        # 1. Text ingestion
        logger.info("Ingesting text passages…")
        all_passages = []
        doc_ids = []
        seen_passages = set()
        for s in samples:
            for i, p in enumerate(s.passages):
                if p not in seen_passages and p.strip():
                    all_passages.append(p)
                    doc_ids.append(f"{s.question_id}_p{i}")
                    seen_passages.add(p)

        if all_passages:
            text_ingester = TextIngester(self.cfg)
            self.text_chunks = text_ingester.ingest(all_passages, doc_ids)

        # 2. KG ingestion
        logger.info("Ingesting KG triples…")
        all_triples = []
        for s in samples:
            if s.raw and "triples" in s.raw:
                for t in s.raw["triples"]:
                    all_triples.append(KGTriple(**t))

        if all_triples:
            kg_ingester = KGIngester(self.cfg)
            self.entities = kg_ingester.ingest(all_triples, train_transe=True)
        else:
            logger.warning("No KG triples found in dataset; KG retrieval disabled")

        # 3. Table ingestion (HybridQA)
        logger.info("Ingesting tables…")
        tables_seen = {}
        for s in samples:
            for t in s.tables:
                if isinstance(t, dict) and "table_id" in t:
                    tables_seen[t["table_id"]] = t

        if tables_seen:
            from data.loaders.base_loader import TableRecord
            records = {}
            for tid, tdata in tables_seen.items():
                if "headers" in tdata and "rows" in tdata:
                    records[tid] = TableRecord(
                        table_id=tid,
                        title=tdata.get("title", tid),
                        headers=tdata.get("headers", []),
                        rows=tdata.get("rows", []),
                    )
            if records:
                table_ingester = TableIngester(self.cfg)
                self.table_rows = table_ingester.ingest(records)

    def _build_retriever(self) -> FusionRetriever:
        assert self.index is not None, "Call pipeline.build() first"
        linker = EntityLinker(self.entities)
        dense = DenseRetriever(self.index, self.encoder, self.cfg)
        kg_ret = KGRetriever(self.entities, self.cfg)
        table_ret = TableRetriever(self.index, self.cfg)

        # Build TF-IDF for table retriever
        if self.table_rows:
            table_ret.build_tfidf(self.table_rows)

        return FusionRetriever(
            dense_retriever=dense,
            kg_retriever=kg_ret,
            table_retriever=table_ret,
            entity_linker=linker,
            encoder=self.encoder,
            cfg=self.cfg,
        )

    def _cache_exists(self, cache_dir: Path) -> bool:
        return (cache_dir / "text_chunks.pkl").exists()

    def _save_cache(self, cache_dir: Path):
        cache_dir.mkdir(parents=True, exist_ok=True)
        with open(cache_dir / "text_chunks.pkl", "wb") as f:
            pickle.dump(self.text_chunks, f)
        with open(cache_dir / "entities.pkl", "wb") as f:
            pickle.dump(self.entities, f)
        with open(cache_dir / "table_rows.pkl", "wb") as f:
            pickle.dump(self.table_rows, f)
        logger.success(f"Cache saved to {cache_dir}")

    def _load_cache(self, cache_dir: Path):
        with open(cache_dir / "text_chunks.pkl", "rb") as f:
            self.text_chunks = pickle.load(f)
        with open(cache_dir / "entities.pkl", "rb") as f:
            self.entities = pickle.load(f)
        with open(cache_dir / "table_rows.pkl", "rb") as f:
            self.table_rows = pickle.load(f)
        logger.success(f"Cache loaded from {cache_dir}: "
                       f"{len(self.text_chunks)} chunks, "
                       f"{len(self.entities)} entities, "
                       f"{len(self.table_rows)} table rows")
