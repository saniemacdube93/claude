"""
Text Ingestion
--------------
Chunks Wikipedia passages and builds dense embeddings using
BAAI/bge-large-en-v1.5 via sentence-transformers (MPS accelerated).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from loguru import logger
from tqdm import tqdm

from configs.base_config import HeteroGraphRAGConfig


@dataclass
class TextChunk:
    """A single text chunk with its embedding."""
    chunk_id: str
    text: str
    source_doc: str = ""
    passage_index: int = 0
    embedding: Optional[np.ndarray] = field(default=None, repr=False)


class TextIngester:
    """
    Splits passages into overlapping chunks and generates dense embeddings.

    Uses BAAI/bge-large-en-v1.5 (1024-dim) with MPS acceleration on Apple Silicon.
    Falls back to CPU if MPS is unavailable.
    """

    def __init__(self, cfg: HeteroGraphRAGConfig):
        self.cfg = cfg
        self.device = self._resolve_device(cfg.device)
        self._model = None  # lazy load

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            logger.info(f"Loading embedding model: {self.cfg.embedding_model} on {self.device}")
            self._model = SentenceTransformer(self.cfg.embedding_model, device=str(self.device))
        return self._model

    # ── Public API ────────────────────────────────────────────────────────────

    def ingest(self, passages: List[str], doc_ids: Optional[List[str]] = None) -> List[TextChunk]:
        """
        Chunk passages and embed them.

        Parameters
        ----------
        passages : list of raw text strings (each is a Wikipedia passage)
        doc_ids  : optional list of document IDs (one per passage)
        """
        if doc_ids is None:
            doc_ids = [f"doc_{i}" for i in range(len(passages))]

        all_chunks: List[TextChunk] = []
        for doc_id, passage in zip(doc_ids, passages):
            chunks = self._chunk_text(passage, doc_id)
            all_chunks.extend(chunks)

        logger.info(f"Generated {len(all_chunks)} chunks from {len(passages)} passages")
        all_chunks = self._embed_chunks(all_chunks)
        return all_chunks

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query string. Used for FAISS search at inference."""
        # BGE models benefit from this instruction prefix for retrieval
        prefixed = f"Represent this sentence for searching relevant passages: {query}"
        emb = self.model.encode(
            [prefixed],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return emb[0]

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _chunk_text(self, text: str, doc_id: str) -> List[TextChunk]:
        """Sliding-window word-token chunking."""
        words = text.split()
        chunk_size = self.cfg.chunk_size       # ~256 tokens ≈ 256 words (approx)
        overlap = self.cfg.chunk_overlap
        chunks = []
        start = 0
        idx = 0
        while start < len(words):
            end = min(start + chunk_size, len(words))
            chunk_words = words[start:end]
            chunk_text = " ".join(chunk_words)
            if chunk_text.strip():
                chunks.append(TextChunk(
                    chunk_id=f"{doc_id}_c{idx}",
                    text=chunk_text,
                    source_doc=doc_id,
                    passage_index=idx,
                ))
                idx += 1
            if end == len(words):
                break
            start = end - overlap
        return chunks

    def _embed_chunks(self, chunks: List[TextChunk]) -> List[TextChunk]:
        """Batch-embed all chunks, updating their embedding fields in-place."""
        batch_size = self.cfg.embedding_batch_size
        texts = [c.text for c in chunks]
        embeddings = []

        logger.info(f"Embedding {len(texts)} chunks (batch={batch_size})…")
        for i in tqdm(range(0, len(texts), batch_size), desc="Embedding text chunks"):
            batch = texts[i : i + batch_size]
            emb = self.model.encode(
                batch,
                normalize_embeddings=True,
                show_progress_bar=False,
                batch_size=batch_size,
            )
            embeddings.append(emb)

        all_emb = np.vstack(embeddings) if embeddings else np.empty((0, self.cfg.embedding_dim))
        for chunk, emb in zip(chunks, all_emb):
            chunk.embedding = emb.astype(np.float32)
        return chunks

    @staticmethod
    def _resolve_device(device_str: str) -> torch.device:
        if device_str == "mps":
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return torch.device("mps")
            logger.warning("MPS requested but unavailable; falling back to CPU")
        elif device_str == "cuda" and torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
