"""
FAISS Index Builder
-------------------
Builds and persists separate FAISS indices for:
  - Text chunks
  - Table rows
  - KG entity embeddings (for initial seed entity retrieval)

Note: FAISS is CPU-only. Embeddings are computed on MPS/CUDA, then
      transferred to CPU for indexing. This is the standard workflow.
"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from loguru import logger

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    logger.warning("FAISS not installed. Run: pip install faiss-cpu")

from ingestion.text_ingester import TextChunk
from ingestion.table_ingester import TableRow
from ingestion.kg_ingester import KGEntity


class FAISSIndexBuilder:
    """
    Manages creation, persistence, and lookup of FAISS flat indices.

    Uses IndexFlatIP (inner product / cosine similarity) since embeddings
    are L2-normalised by BAAI/bge and TransE normalisation.
    """

    def __init__(self, index_dir: Path, dim: int = 1024):
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.dim = dim

        # In-memory indices and metadata
        self.text_index: Optional["faiss.Index"] = None
        self.table_index: Optional["faiss.Index"] = None
        self.kg_index: Optional["faiss.Index"] = None

        self.text_chunks: List[TextChunk] = []
        self.table_rows: List[TableRow] = []
        self.kg_entities_list: List[str] = []    # ordered entity names

    # ── Build ────────────────────────────────────────────────────────────────

    def build_text_index(self, chunks: List[TextChunk]):
        """Build FAISS index over text chunk embeddings."""
        if not FAISS_AVAILABLE:
            raise RuntimeError("FAISS not installed")
        self.text_chunks = chunks
        embeddings = np.vstack([c.embedding for c in chunks]).astype(np.float32)
        self.text_index = self._build_flat_ip(embeddings)
        logger.success(f"Text FAISS index: {self.text_index.ntotal} vectors, dim={self.dim}")

    def build_table_index(self, rows: List[TableRow]):
        """Build FAISS index over table row embeddings."""
        if not FAISS_AVAILABLE:
            raise RuntimeError("FAISS not installed")
        self.table_rows = rows
        embeddings = np.vstack([r.embedding for r in rows]).astype(np.float32)
        self.table_index = self._build_flat_ip(embeddings)
        logger.success(f"Table FAISS index: {self.table_index.ntotal} vectors")

    def build_kg_index(self, entities: Dict[str, KGEntity]):
        """Build FAISS index for initial entity retrieval by embedding similarity."""
        if not FAISS_AVAILABLE:
            raise RuntimeError("FAISS not installed")
        kg_dim = next(e.embedding.shape[0] for e in entities.values() if e.embedding is not None)
        valid = [(name, ent) for name, ent in entities.items() if ent.embedding is not None]
        self.kg_entities_list = [name for name, _ in valid]
        embeddings = np.vstack([ent.embedding for _, ent in valid]).astype(np.float32)
        self.kg_index = self._build_flat_ip(embeddings, dim=kg_dim)
        logger.success(f"KG FAISS index: {self.kg_index.ntotal} entity vectors")

    # ── Search ────────────────────────────────────────────────────────────────

    def search_text(self, query_emb: np.ndarray, top_k: int = 5) -> List[Tuple[TextChunk, float]]:
        """Return top-k text chunks for a query embedding."""
        return self._search(self.text_index, query_emb, self.text_chunks, top_k)

    def search_table(self, query_emb: np.ndarray, top_k: int = 3) -> List[Tuple[TableRow, float]]:
        """Return top-k table rows for a query embedding."""
        return self._search(self.table_index, query_emb, self.table_rows, top_k)

    def search_kg_entities(self, query_emb: np.ndarray, top_k: int = 10) -> List[Tuple[str, float]]:
        """Return top-k KG entity names closest to a query embedding."""
        if self.kg_index is None or self.kg_index.ntotal == 0:
            return []
        q = query_emb.reshape(1, -1).astype(np.float32)
        scores, indices = self.kg_index.search(q, min(top_k, self.kg_index.ntotal))
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0:
                results.append((self.kg_entities_list[idx], float(score)))
        return results

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self):
        """Persist all indices and metadata to disk."""
        if not FAISS_AVAILABLE:
            return
        if self.text_index:
            faiss.write_index(self.text_index, str(self.index_dir / "text.faiss"))
            with open(self.index_dir / "text_chunks.pkl", "wb") as f:
                pickle.dump(self.text_chunks, f)
        if self.table_index:
            faiss.write_index(self.table_index, str(self.index_dir / "table.faiss"))
            with open(self.index_dir / "table_rows.pkl", "wb") as f:
                pickle.dump(self.table_rows, f)
        if self.kg_index:
            faiss.write_index(self.kg_index, str(self.index_dir / "kg.faiss"))
            with open(self.index_dir / "kg_entities.pkl", "wb") as f:
                pickle.dump(self.kg_entities_list, f)
        logger.success(f"FAISS indices saved to {self.index_dir}")

    def load(self):
        """Load all indices and metadata from disk."""
        if not FAISS_AVAILABLE:
            raise RuntimeError("FAISS not installed")
        text_path = self.index_dir / "text.faiss"
        if text_path.exists():
            self.text_index = faiss.read_index(str(text_path))
            with open(self.index_dir / "text_chunks.pkl", "rb") as f:
                self.text_chunks = pickle.load(f)
            logger.info(f"Loaded text index: {self.text_index.ntotal} vectors")
        table_path = self.index_dir / "table.faiss"
        if table_path.exists():
            self.table_index = faiss.read_index(str(table_path))
            with open(self.index_dir / "table_rows.pkl", "rb") as f:
                self.table_rows = pickle.load(f)
            logger.info(f"Loaded table index: {self.table_index.ntotal} vectors")
        kg_path = self.index_dir / "kg.faiss"
        if kg_path.exists():
            self.kg_index = faiss.read_index(str(kg_path))
            with open(self.index_dir / "kg_entities.pkl", "rb") as f:
                self.kg_entities_list = pickle.load(f)
            logger.info(f"Loaded KG index: {self.kg_index.ntotal} vectors")

    # ── Internal ──────────────────────────────────────────────────────────────

    def _build_flat_ip(self, embeddings: np.ndarray, dim: Optional[int] = None) -> "faiss.Index":
        d = dim or self.dim
        index = faiss.IndexFlatIP(d)
        index.add(embeddings)
        return index

    @staticmethod
    def _search(index, query_emb: np.ndarray, items: list, top_k: int):
        if index is None or index.ntotal == 0:
            return []
        q = query_emb.reshape(1, -1).astype(np.float32)
        actual_k = min(top_k, index.ntotal)
        scores, indices = index.search(q, actual_k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0 and idx < len(items):
                results.append((items[idx], float(score)))
        return results
