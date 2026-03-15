"""
Base configuration for HeteroGraphRAG.
All hyperparameters are centralised here for reproducibility.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv

load_dotenv()

# ── Project root ──────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class HeteroGraphRAGConfig:
    # ── Device ────────────────────────────────────────────────────────────────
    device: str = "mps"                        # "mps" | "cpu" | "cuda"

    # ── Paths ─────────────────────────────────────────────────────────────────
    data_dir: Path = PROJECT_ROOT / "data" / "raw"
    processed_dir: Path = PROJECT_ROOT / "data" / "processed"
    index_dir: Path = PROJECT_ROOT / "data" / "indices"
    results_dir: Path = PROJECT_ROOT / "results"
    plots_dir: Path = PROJECT_ROOT / "plots"

    # ── Embedding Model ───────────────────────────────────────────────────────
    embedding_model: str = "BAAI/bge-large-en-v1.5"
    embedding_dim: int = 1024
    embedding_batch_size: int = 64

    # ── Text Chunking ─────────────────────────────────────────────────────────
    chunk_size: int = 256                       # tokens
    chunk_overlap: int = 32

    # ── FAISS Retrieval ───────────────────────────────────────────────────────
    top_k_text: int = 5
    top_k_table: int = 3
    top_k_kg: int = 50                          # candidate entities before traversal

    # ── KG Traversal ─────────────────────────────────────────────────────────
    kg_hop_limit: int = 2
    kg_beam_width: int = 10
    max_kg_triples: int = 100                   # triples per query to include

    # ── Heterogeneous Graph ───────────────────────────────────────────────────
    text_similarity_threshold: float = 0.80     # cosine for text–text edges
    table_text_link_threshold: float = 0.75
    max_nodes_per_type: int = 10_000            # cap for memory safety

    # ── HGT (Heterogeneous Graph Transformer) ─────────────────────────────────
    hgt_hidden_dim: int = 256
    hgt_num_heads: int = 4
    hgt_num_layers: int = 2
    hgt_dropout: float = 0.1

    # ── Fusion Weights ────────────────────────────────────────────────────────
    alpha_text: float = 0.40
    alpha_kg: float = 0.40
    alpha_table: float = 0.20

    # ── Local LLM via Ollama ─────────────────────────────────────────────────
    ollama_model: str = field(
        default_factory=lambda: os.getenv("OLLAMA_MODEL", "llama3.1:8b")
    )
    ollama_host: str = field(
        default_factory=lambda: os.getenv("OLLAMA_HOST", "http://localhost:11434")
    )
    max_evidence_tokens: int = 2048
    generation_temperature: float = 0.0        # greedy for reproducibility
    generation_max_new_tokens: int = 128

    # ── Training (HGT fine-tuning) ────────────────────────────────────────────
    hgt_lr: float = 1e-3
    hgt_weight_decay: float = 1e-4
    hgt_epochs: int = 50
    batch_size: int = 32
    seed: int = 42
    num_seeds: int = 5                          # for statistical significance

    # ── Dataset-specific ──────────────────────────────────────────────────────
    dataset: str = "hybridqa"                   # "webqsp" | "hybridqa" | "metaqa"
    metaqa_hop: int = 2                         # 1 | 2 | 3 for MetaQA

    # ── Ablation flags ────────────────────────────────────────────────────────
    use_text_source: bool = True
    use_kg_source: bool = True
    use_table_source: bool = True
    use_hgt: bool = True
    use_entity_linking: bool = True
    use_fusion: bool = True

    def __post_init__(self):
        # Ensure all directories exist
        for d in [self.data_dir, self.processed_dir, self.index_dir,
                  self.results_dir, self.plots_dir]:
            Path(d).mkdir(parents=True, exist_ok=True)


# ── Dataset-specific overrides ────────────────────────────────────────────────

@dataclass
class WebQSPConfig(HeteroGraphRAGConfig):
    dataset: str = "webqsp"
    top_k_text: int = 3
    top_k_kg: int = 100
    kg_hop_limit: int = 2
    alpha_text: float = 0.20
    alpha_kg: float = 0.60
    alpha_table: float = 0.20


@dataclass
class HybridQAConfig(HeteroGraphRAGConfig):
    dataset: str = "hybridqa"
    top_k_text: int = 5
    top_k_table: int = 5
    top_k_kg: int = 30
    alpha_text: float = 0.40
    alpha_kg: float = 0.25
    alpha_table: float = 0.35


@dataclass
class MetaQAConfig(HeteroGraphRAGConfig):
    dataset: str = "metaqa"
    metaqa_hop: int = 2
    top_k_kg: int = 200
    kg_hop_limit: int = 3
    alpha_text: float = 0.10
    alpha_kg: float = 0.80
    alpha_table: float = 0.10


def get_config(dataset: str = "hybridqa", **overrides) -> HeteroGraphRAGConfig:
    """Factory function returning the correct config for a given dataset."""
    configs = {
        "webqsp": WebQSPConfig,
        "hybridqa": HybridQAConfig,
        "metaqa": MetaQAConfig,
    }
    cfg_class = configs.get(dataset, HeteroGraphRAGConfig)
    cfg = cfg_class()
    for k, v in overrides.items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)
        else:
            raise ValueError(f"Unknown config key: {k}")
    return cfg
