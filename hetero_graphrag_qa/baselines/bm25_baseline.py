"""
Baseline 1: BM25 + Extractive Reader
--------------------------------------
Classic sparse retrieval (BM25) + extractive span extraction.
No neural components. Uses rank_bm25.

For answer generation: returns the top retrieved passage sentence
that contains a named entity (as a proxy for extractive reading).
"""
from __future__ import annotations

import re
from typing import List

from loguru import logger

from baselines.base_baseline import BaseBaseline
from data.loaders.base_loader import QASample
from ingestion.text_ingester import TextChunk


class BM25Baseline(BaseBaseline):
    """BM25 sparse retrieval over text corpus with simple extractive answer."""

    name = "BM25+Reader"

    def __init__(self, text_chunks: List[TextChunk]):
        self.chunks = text_chunks
        self._bm25 = None
        self._corpus = [c.text for c in text_chunks]
        self._tokenised = None

    def _build_index(self):
        """Build BM25 index lazily."""
        if self._bm25 is not None:
            return
        try:
            from rank_bm25 import BM25Okapi
        except ImportError:
            raise ImportError("Install rank-bm25: pip install rank-bm25")
        logger.info("Building BM25 index…")
        self._tokenised = [text.lower().split() for text in self._corpus]
        self._bm25 = BM25Okapi(self._tokenised)
        logger.success(f"BM25 index built: {len(self._corpus)} documents")

    def predict(self, sample: QASample) -> str:
        self._build_index()
        query_tokens = sample.question.lower().split()
        scores = self._bm25.get_scores(query_tokens)

        # Get top-3 chunks
        import numpy as np
        top_indices = np.argsort(scores)[::-1][:3]
        top_texts = [self._corpus[i] for i in top_indices]

        # Extractive: return first capitalised multi-word span (entity-like)
        for text in top_texts:
            # Simple NER heuristic: first capitalised phrase
            matches = re.findall(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b", text)
            if matches:
                return matches[0]
            # Fallback: first noun-like word
            words = text.split()[:10]
            for w in words:
                if len(w) > 3 and w[0].isupper():
                    return w

        return top_texts[0].split(".")[0][:100] if top_texts else "Unknown"
