"""
Answer Generator
----------------
Generates answers using a local LLM via Ollama (llama3.1:8b).
Formats retrieved evidence from all three sources into a structured prompt
and parses the generated answer.

Ollama must be running locally: `ollama serve`
Model must be pulled: `ollama pull llama3.1:8b`
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional

from loguru import logger

from configs.base_config import HeteroGraphRAGConfig
from ingestion.text_ingester import TextChunk
from ingestion.table_ingester import TableRow
from data.loaders.base_loader import KGTriple


@dataclass
class EvidenceBundle:
    """Structured evidence from the three knowledge sources."""
    question: str
    text_chunks: List[TextChunk] = field(default_factory=list)
    kg_triples: List[KGTriple] = field(default_factory=list)
    table_rows: List[TableRow] = field(default_factory=list)
    # Source attribution tracking
    answer_sources: List[str] = field(default_factory=list)  # populated after generation


@dataclass
class GenerationResult:
    answer: str
    raw_response: str
    attributed_sources: List[str] = field(default_factory=list)
    confidence: float = 0.0


SYSTEM_PROMPT = """You are a precise question answering assistant. You are given evidence from three knowledge sources:
1. Text passages from Wikipedia
2. Knowledge graph triples (head → relation → tail)
3. Table rows from Wikipedia tables

Your task: Answer the question using ONLY the provided evidence.
Rules:
- Be concise. Answer in 1-3 words when possible (entity names, numbers, dates).
- If the answer comes from the KG, state the entity name exactly.
- If the answer requires combining multiple sources, explain briefly.
- If you cannot determine the answer from the evidence, say "Unknown".
- End your response with: [Source: text|kg|table|combined]
"""

EVIDENCE_TEMPLATE = """
## Question
{question}

## Evidence

### Text Passages
{text_evidence}

### Knowledge Graph Triples
{kg_evidence}

### Table Evidence
{table_evidence}

## Answer
"""


class OllamaAnswerGenerator:
    """
    Generates answers via Ollama (local LLM, no API key needed).

    Supports:
    - Ollama Python SDK (pip install ollama)
    - Source attribution parsing from model output
    """

    def __init__(self, cfg: HeteroGraphRAGConfig):
        self.cfg = cfg
        self._client = None

    @property
    def client(self):
        if self._client is None:
            try:
                import ollama
                self._client = ollama.Client(host=self.cfg.ollama_host)
                # Test connection
                self._client.list()
                logger.info(f"Ollama connected at {self.cfg.ollama_host}")
            except Exception as e:
                logger.warning(f"Ollama not available ({e}). Answers will be empty strings.")
                self._client = None
        return self._client

    def generate(self, evidence: EvidenceBundle) -> GenerationResult:
        """
        Generate an answer given an EvidenceBundle.
        Falls back to rule-based extraction if Ollama is unavailable.
        """
        prompt = self._format_prompt(evidence)
        client = self.client

        if client is None:
            return self._fallback_extract(evidence)

        try:
            response = client.chat(
                model=self.cfg.ollama_model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                options={
                    "temperature": self.cfg.generation_temperature,
                    "num_predict": self.cfg.generation_max_new_tokens,
                },
            )
            raw = response["message"]["content"].strip()
            answer, sources = self._parse_response(raw)
            return GenerationResult(
                answer=answer,
                raw_response=raw,
                attributed_sources=sources,
                confidence=1.0 if answer != "Unknown" else 0.0,
            )
        except Exception as e:
            logger.warning(f"Ollama generation failed: {e}")
            return self._fallback_extract(evidence)

    # ── Prompt formatting ─────────────────────────────────────────────────────

    def _format_prompt(self, evidence: EvidenceBundle) -> str:
        # Text evidence (cap tokens)
        text_parts = []
        token_budget = self.cfg.max_evidence_tokens
        for i, chunk in enumerate(evidence.text_chunks):
            text = chunk.text[:500]  # ~500 chars ≈ 125 tokens
            text_parts.append(f"[{i+1}] {text}")
        text_ev = "\n".join(text_parts) if text_parts else "(none)"

        # KG evidence
        kg_parts = []
        for triple in evidence.kg_triples[:30]:
            kg_parts.append(f"  • {triple.head} → {triple.relation} → {triple.tail}")
        kg_ev = "\n".join(kg_parts) if kg_parts else "(none)"

        # Table evidence
        tbl_parts = []
        for row in evidence.table_rows[:10]:
            tbl_parts.append(f"  • {row.row_text[:300]}")
        tbl_ev = "\n".join(tbl_parts) if tbl_parts else "(none)"

        return EVIDENCE_TEMPLATE.format(
            question=evidence.question,
            text_evidence=text_ev,
            kg_evidence=kg_ev,
            table_evidence=tbl_ev,
        )

    @staticmethod
    def _parse_response(raw: str) -> tuple[str, List[str]]:
        """Extract answer string and source attribution from model output."""
        # Extract [Source: ...] tag
        source_match = re.search(r"\[Source:\s*([^\]]+)\]", raw, re.IGNORECASE)
        sources = []
        if source_match:
            sources = [s.strip() for s in source_match.group(1).split("|")]
            answer_text = raw[: source_match.start()].strip()
        else:
            answer_text = raw.strip()

        # Clean up answer: remove markdown, keep first line if multi-line
        answer_text = re.sub(r"\*\*|__", "", answer_text)
        answer_text = answer_text.split("\n")[0].strip()
        answer_text = answer_text.rstrip(".")

        return answer_text or "Unknown", sources

    def _fallback_extract(self, evidence: EvidenceBundle) -> GenerationResult:
        """Rule-based fallback when Ollama is unavailable."""
        # Return the first KG entity tail as a heuristic answer
        if evidence.kg_triples:
            answer = evidence.kg_triples[0].tail
        elif evidence.text_chunks:
            answer = evidence.text_chunks[0].text[:50]
        else:
            answer = "Unknown"
        return GenerationResult(
            answer=answer,
            raw_response=f"[fallback] {answer}",
            attributed_sources=["fallback"],
            confidence=0.1,
        )
