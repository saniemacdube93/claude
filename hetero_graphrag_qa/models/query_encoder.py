"""
Query Encoder
-------------
Shared SentenceTransformer-based encoder for all query and passage embeddings.
Uses BAAI/bge-large-en-v1.5 with MPS acceleration.
"""
from __future__ import annotations

from functools import lru_cache
from typing import List, Optional, Union

import numpy as np
import torch
from loguru import logger


class QueryEncoder:
    """
    Singleton-pattern encoder that loads the SentenceTransformer model once.

    Provides:
    - encode_query()   : encode question strings (with BGE retrieval prefix)
    - encode_passages(): encode passages/rows (without prefix)
    - encode()         : general-purpose encoding
    """

    _instance: Optional["QueryEncoder"] = None

    def __init__(self, model_name: str, device: str = "mps"):
        self.model_name = model_name
        self.device_str = device
        self._device = self._resolve_device(device)
        self._model = None

    @classmethod
    def get_instance(cls, model_name: str = "BAAI/bge-large-en-v1.5", device: str = "mps"):
        if cls._instance is None:
            cls._instance = cls(model_name, device)
        return cls._instance

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            logger.info(f"Loading encoder: {self.model_name} on {self._device}")
            self._model = SentenceTransformer(self.model_name, device=str(self._device))
        return self._model

    @property
    def dim(self) -> int:
        return self.model.get_sentence_embedding_dimension()

    def encode_query(self, query: str) -> np.ndarray:
        """
        Encode a question for retrieval.
        BGE models recommend this instruction prefix for query encoding.
        """
        prefixed = f"Represent this sentence for searching relevant passages: {query}"
        return self._encode_single(prefixed)

    def encode_passage(self, passage: str) -> np.ndarray:
        """Encode a passage/row/entity description (no prefix needed for passages)."""
        return self._encode_single(passage)

    def encode_batch(
        self, texts: List[str], batch_size: int = 64, show_progress: bool = False
    ) -> np.ndarray:
        """Batch encode texts. Returns (N, dim) float32 array."""
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
        )
        return embeddings.astype(np.float32)

    def _encode_single(self, text: str) -> np.ndarray:
        emb = self.model.encode(
            [text], normalize_embeddings=True, show_progress_bar=False
        )
        return emb[0].astype(np.float32)

    @staticmethod
    def _resolve_device(device_str: str) -> torch.device:
        if device_str == "mps":
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return torch.device("mps")
            logger.warning("MPS unavailable, using CPU")
        elif device_str == "cuda" and torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
