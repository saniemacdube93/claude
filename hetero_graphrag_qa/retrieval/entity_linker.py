"""
Entity Linker
-------------
Links question tokens to KG entities using:
1. Exact string match against entity vocabulary
2. spaCy NER for entity detection
3. Fuzzy matching for near-matches (via difflib)
"""
from __future__ import annotations

import re
from difflib import get_close_matches
from typing import Dict, List, Optional, Set

from loguru import logger

from ingestion.kg_ingester import KGEntity


class EntityLinker:
    """
    Links mentions in a question/passage to KG entities.

    Strategy:
    1. spaCy NER to find named entity spans
    2. Exact match against entity vocabulary
    3. Fuzzy match for partial matches (Levenshtein-based via difflib)
    4. Substring match as final fallback
    """

    def __init__(self, entities: Dict[str, KGEntity]):
        self.entities = entities
        self.entity_names: List[str] = list(entities.keys())
        self._entity_name_lower: Dict[str, str] = {
            name.lower(): name for name in self.entity_names
        }
        self._nlp = None  # lazy

    @property
    def nlp(self):
        if self._nlp is None:
            try:
                import spacy
                self._nlp = spacy.load("en_core_web_sm")
            except (ImportError, OSError):
                logger.warning(
                    "spaCy model not found. Run: python -m spacy download en_core_web_sm"
                )
                self._nlp = None
        return self._nlp

    # ── Public API ────────────────────────────────────────────────────────────

    def link(self, text: str, max_entities: int = 10) -> List[str]:
        """
        Return list of KG entity names mentioned in text.
        Sorted by confidence (exact > ner > fuzzy).
        """
        found: Set[str] = set()

        # 1. NER-based linking
        ner_mentions = self._ner_mentions(text)
        for mention in ner_mentions:
            linked = self._match_entity(mention)
            found.update(linked)

        # 2. Direct exact match on whole text
        text_lower = text.lower()
        for name_lower, original in self._entity_name_lower.items():
            if name_lower in text_lower:
                found.add(original)
                if len(found) >= max_entities:
                    break

        # 3. Fuzzy match if not enough entities
        if len(found) < 3:
            words = re.findall(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b", text)
            for word in words:
                fuzzy = self._fuzzy_match(word)
                found.update(fuzzy)
                if len(found) >= max_entities:
                    break

        return list(found)[:max_entities]

    def link_batch(self, texts: List[str]) -> List[List[str]]:
        return [self.link(t) for t in texts]

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _ner_mentions(self, text: str) -> List[str]:
        if self.nlp is None:
            # Fallback: capitalised n-grams
            return re.findall(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b", text)
        doc = self.nlp(text)
        return [ent.text for ent in doc.ents if ent.label_ in {
            "PERSON", "ORG", "GPE", "LOC", "WORK_OF_ART", "PRODUCT", "EVENT", "FAC"
        }]

    def _match_entity(self, mention: str) -> List[str]:
        ml = mention.lower().strip()
        # Exact
        if ml in self._entity_name_lower:
            return [self._entity_name_lower[ml]]
        # Fuzzy (cutoff 0.8)
        return self._fuzzy_match(mention, n=2)

    def _fuzzy_match(self, mention: str, n: int = 2) -> List[str]:
        matches = get_close_matches(
            mention.lower(),
            self._entity_name_lower.keys(),
            n=n,
            cutoff=0.80,
        )
        return [self._entity_name_lower[m] for m in matches]
