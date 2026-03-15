"""
KG Ingestion
------------
Loads KG triples from WebQSP/MetaQA datasets and builds:
  - Entity and relation vocabularies
  - TransE-style entity embeddings (lightweight, no DGL dependency)
  - Entity→triple adjacency lists for graph traversal

For heavy GNN-based KG embeddings, we reuse the R-GCN layers
from the existing /rgcn/ module (imported conditionally).
"""
from __future__ import annotations

import json
import pickle
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
from loguru import logger
from tqdm import tqdm

from configs.base_config import HeteroGraphRAGConfig
from data.loaders.base_loader import KGTriple


@dataclass
class KGEntity:
    """A KG entity with its embedding."""
    entity_id: str
    name: str
    embedding: Optional[np.ndarray] = field(default=None, repr=False)
    # Adjacency: list of (relation, tail_id) tuples
    outgoing: List[Tuple[str, str]] = field(default_factory=list)
    incoming: List[Tuple[str, str]] = field(default_factory=list)


class KGIngester:
    """
    Processes raw KG triples into an entity dictionary with embeddings
    and an adjacency structure for graph traversal.

    Embedding strategy
    ------------------
    1.  TransE (default, fast): entity embeddings via PyTorch TransE training.
    2.  Random (fallback): random initialisation if training is skipped.
    """

    def __init__(self, cfg: HeteroGraphRAGConfig):
        self.cfg = cfg
        self.device = self._resolve_device(cfg.device)

        # Vocabularies
        self.entity2id: Dict[str, int] = {}
        self.id2entity: Dict[int, str] = {}
        self.rel2id: Dict[str, int] = {}
        self.id2rel: Dict[int, str] = {}

        # Storage
        self.entities: Dict[str, KGEntity] = {}
        self._triples: List[Tuple[int, int, int]] = []   # (h_id, r_id, t_id)

    # ── Public API ────────────────────────────────────────────────────────────

    def ingest(self, triples: List[KGTriple], train_transe: bool = True) -> Dict[str, KGEntity]:
        """
        Build entity dictionary and (optionally) train TransE embeddings.

        Parameters
        ----------
        triples : list of KGTriple from dataset loaders
        train_transe : whether to run TransE training (set False for quick tests)
        """
        logger.info(f"Ingesting {len(triples)} KG triples…")
        self._build_vocab(triples)
        self._build_adjacency(triples)

        dim = self.cfg.embedding_dim // 4   # 256-dim for KG (save memory)
        if train_transe and len(self._triples) > 0:
            embeddings = self._train_transe(dim=dim, epochs=100)
        else:
            n_ent = len(self.entity2id)
            embeddings = np.random.normal(0, 0.01, (n_ent, dim)).astype(np.float32)
            logger.info(f"Using random KG embeddings ({n_ent} entities, dim={dim})")

        # Attach embeddings to entity objects
        for ename, eid in self.entity2id.items():
            self.entities[ename].embedding = embeddings[eid]

        logger.success(
            f"KG ready: {len(self.entities)} entities, "
            f"{len(self.rel2id)} relations, "
            f"{len(self._triples)} triples"
        )
        return self.entities

    def get_neighbours(self, entity_name: str, hop: int = 1) -> List[KGTriple]:
        """Return all triples reachable within `hop` hops from entity_name."""
        visited: Set[str] = set()
        frontier = {entity_name}
        result: List[KGTriple] = []
        for _ in range(hop):
            next_frontier: Set[str] = set()
            for ename in frontier:
                if ename in visited:
                    continue
                visited.add(ename)
                entity = self.entities.get(ename)
                if entity is None:
                    continue
                for rel, tail in entity.outgoing:
                    result.append(KGTriple(head=ename, relation=rel, tail=tail))
                    next_frontier.add(tail)
            frontier = next_frontier - visited
        return result

    def save(self, path: Path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        with open(path / "entities.pkl", "wb") as f:
            pickle.dump(self.entities, f)
        with open(path / "vocab.json", "w") as f:
            json.dump({"entity2id": self.entity2id, "rel2id": self.rel2id}, f)
        logger.success(f"KG ingester saved to {path}")

    def load(self, path: Path) -> "KGIngester":
        path = Path(path)
        with open(path / "entities.pkl", "rb") as f:
            self.entities = pickle.load(f)
        with open(path / "vocab.json") as f:
            vocab = json.load(f)
        self.entity2id = vocab["entity2id"]
        self.rel2id = vocab["rel2id"]
        self.id2entity = {v: k for k, v in self.entity2id.items()}
        self.id2rel = {v: k for k, v in self.rel2id.items()}
        logger.success(f"KG ingester loaded from {path}")
        return self

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _build_vocab(self, triples: List[KGTriple]):
        for t in triples:
            for name in [t.head, t.tail]:
                if name not in self.entity2id:
                    eid = len(self.entity2id)
                    self.entity2id[name] = eid
                    self.id2entity[eid] = name
                    self.entities[name] = KGEntity(entity_id=str(eid), name=name)
            if t.relation not in self.rel2id:
                rid = len(self.rel2id)
                self.rel2id[t.relation] = rid
                self.id2rel[rid] = t.relation

    def _build_adjacency(self, triples: List[KGTriple]):
        for t in triples:
            h_id = self.entity2id[t.head]
            r_id = self.rel2id[t.relation]
            ta_id = self.entity2id[t.tail]
            self._triples.append((h_id, r_id, ta_id))
            self.entities[t.head].outgoing.append((t.relation, t.tail))
            self.entities[t.tail].incoming.append((t.relation, t.head))

    def _train_transe(self, dim: int = 256, epochs: int = 100) -> np.ndarray:
        """
        Lightweight TransE training on the ingested triples.
        L1 margin ranking loss, negative sampling via random tail corruption.
        """
        logger.info(f"Training TransE: {len(self.entity2id)} entities, dim={dim}, epochs={epochs}")
        n_ent = len(self.entity2id)
        n_rel = len(self.rel2id)

        ent_emb = nn.Embedding(n_ent, dim).to(self.device)
        rel_emb = nn.Embedding(n_rel, dim).to(self.device)
        nn.init.uniform_(ent_emb.weight, -6 / dim ** 0.5, 6 / dim ** 0.5)
        nn.init.uniform_(rel_emb.weight, -6 / dim ** 0.5, 6 / dim ** 0.5)

        optimizer = torch.optim.Adam(
            list(ent_emb.parameters()) + list(rel_emb.parameters()), lr=1e-3
        )
        triples_t = torch.tensor(self._triples, dtype=torch.long, device=self.device)

        margin = 1.0
        batch_size = min(512, len(self._triples))

        for epoch in tqdm(range(epochs), desc="TransE training"):
            idx = torch.randperm(len(triples_t), device=self.device)[:batch_size]
            batch = triples_t[idx]
            h, r, t = batch[:, 0], batch[:, 1], batch[:, 2]

            # Corrupt tail
            neg_t = torch.randint(0, n_ent, (batch_size,), device=self.device)

            h_e = nn.functional.normalize(ent_emb(h), dim=1)
            r_e = rel_emb(r)
            t_e = nn.functional.normalize(ent_emb(t), dim=1)
            nt_e = nn.functional.normalize(ent_emb(neg_t), dim=1)

            pos_score = (h_e + r_e - t_e).norm(p=1, dim=1)
            neg_score = (h_e + r_e - nt_e).norm(p=1, dim=1)
            loss = torch.clamp(margin + pos_score - neg_score, min=0).mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            emb = nn.functional.normalize(ent_emb.weight, dim=1).cpu().numpy()
        return emb.astype(np.float32)

    @staticmethod
    def _resolve_device(device_str: str) -> torch.device:
        if device_str == "mps":
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return torch.device("mps")
        elif device_str == "cuda" and torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
