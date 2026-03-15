"""
HeteroGraphRAG: Question Answering over Heterogeneous Knowledge Sources
=======================================================================
PhD Paper 1 — Implementation

Architecture:
  - Heterogeneous sources: Text (Wikipedia), KG (Freebase/Wikidata), Tables (Wikipedia)
  - Heterogeneous Graph Transformer (HGT) for cross-source reasoning
  - Ollama LLM (llama3.1:8b) for answer generation — runs locally on Apple M4 MAX (MPS)

Datasets: WebQSP, HybridQA, MetaQA
Baselines: BM25+Reader, DPR+FiD, KG-Only, Text-Only-RAG, Table-Only
"""
__version__ = "0.1.0"
__author__ = "PhD Research — Heterogeneous QA"
