"""
KG Retriever
------------
Extracts KG subgraphs via BFS traversal from seed entities.
Returns ranked KG triples for evidence.

Traversal strategy mirrors the existing hybrid_multivector_knowledge_graph_rag
BFS implementation, adapted for our KGEntity adjacency structure.
"""
from __future__ import annotations

from collections import deque
from typing import Dict, List, Set, Tuple

from data.loaders.base_loader import KGTriple
from ingestion.kg_ingester import KGEntity


class KGRetriever:
    """
    BFS-based KG subgraph retrieval from seed entity nodes.

    For each question:
    1. Entity linker provides seed entity names
    2. BFS traversal up to hop_limit hops collects triples
    3. Triples are scored by hop distance (closer = higher score)
    """

    def __init__(self, entities: Dict[str, KGEntity], cfg):
        self.entities = entities
        self.cfg = cfg

    def retrieve(
        self,
        seed_entities: List[str],
        hop_limit: int = None,
        max_triples: int = None,
        query_emb=None,     # optional: for embedding-guided beam expansion
    ) -> List[Tuple[KGTriple, float]]:
        """
        Retrieve KG triples via BFS from seed entities.

        Parameters
        ----------
        seed_entities : list of entity names to start BFS from
        hop_limit     : max BFS depth (default: cfg.kg_hop_limit)
        max_triples   : max triples to return (default: cfg.max_kg_triples)
        query_emb     : query embedding for re-ranking (optional)

        Returns
        -------
        List of (KGTriple, score) sorted by relevance (hop-based + optional re-rank)
        """
        hop_limit = hop_limit or self.cfg.kg_hop_limit
        max_triples = max_triples or self.cfg.max_kg_triples

        visited_entities: Set[str] = set()
        collected: List[Tuple[KGTriple, float]] = []  # (triple, score)

        queue: deque = deque()
        for seed in seed_entities:
            if seed in self.entities:
                queue.append((seed, 0))   # (entity_name, hop_depth)

        while queue and len(collected) < max_triples * 2:
            entity_name, depth = queue.popleft()

            if entity_name in visited_entities or depth > hop_limit:
                continue
            visited_entities.add(entity_name)

            entity = self.entities.get(entity_name)
            if entity is None:
                continue

            # Score = 1 / (depth + 1): seeds get score 1.0, 1-hop gets 0.5, etc.
            hop_score = 1.0 / (depth + 1.0)

            for rel, tail in entity.outgoing:
                triple = KGTriple(
                    head=entity_name, relation=rel, tail=tail
                )
                collected.append((triple, hop_score))
                if tail not in visited_entities:
                    queue.append((tail, depth + 1))

            for rel, head in entity.incoming:
                triple = KGTriple(
                    head=head, relation=rel, tail=entity_name
                )
                collected.append((triple, hop_score * 0.7))  # incoming slightly lower weight

        # Re-rank by embedding similarity if query_emb is provided
        if query_emb is not None and collected:
            collected = self._rerank_by_embedding(collected, query_emb)

        # Deduplicate and sort by score
        seen_triples: Set[str] = set()
        deduped = []
        for triple, score in sorted(collected, key=lambda x: -x[1]):
            key = f"{triple.head}|{triple.relation}|{triple.tail}"
            if key not in seen_triples:
                seen_triples.add(key)
                deduped.append((triple, score))
            if len(deduped) >= max_triples:
                break

        return deduped

    def _rerank_by_embedding(
        self,
        collected: List[Tuple[KGTriple, float]],
        query_emb,
    ) -> List[Tuple[KGTriple, float]]:
        """
        Re-rank triples by cosine similarity of entity embeddings to query.
        Combines hop score with embedding similarity.
        """
        import numpy as np

        reranked = []
        for triple, hop_score in collected:
            head_ent = self.entities.get(triple.head)
            tail_ent = self.entities.get(triple.tail)

            emb_score = 0.0
            if head_ent is not None and head_ent.embedding is not None:
                h_emb = head_ent.embedding.astype(np.float32)
                # Compute cosine sim (both normalised)
                q_small = query_emb[:len(h_emb)] if len(query_emb) > len(h_emb) else query_emb
                q_norm = q_small / (np.linalg.norm(q_small) + 1e-8)
                h_norm = h_emb / (np.linalg.norm(h_emb) + 1e-8)
                emb_score = float(np.dot(q_norm[:len(h_norm)], h_norm))

            combined = 0.5 * hop_score + 0.5 * max(emb_score, 0)
            reranked.append((triple, combined))

        return reranked
