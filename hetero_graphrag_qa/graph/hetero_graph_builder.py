"""
Heterogeneous Graph Builder
---------------------------
Combines text chunks, KG entities and table rows into a single
PyTorch Geometric HeteroData graph for HGT message passing.

Node types  : text_chunk | kg_entity | table_row | question
Edge types  : text_similar | kg_relation | table_text_link |
              entity_mention | asks_about*
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from loguru import logger

from graph.node_types import (
    TextChunkNode, KGEntityNode, TableRowNode, QuestionNode,
    EDGE_TYPES
)
from ingestion.text_ingester import TextChunk
from ingestion.table_ingester import TableRow
from ingestion.kg_ingester import KGEntity
from data.loaders.base_loader import KGTriple

try:
    from torch_geometric.data import HeteroData
    PYG_AVAILABLE = True
except ImportError:
    PYG_AVAILABLE = False
    logger.warning("PyTorch Geometric not installed; graph construction disabled.")


class HeteroGraphBuilder:
    """
    Builds a PyG HeteroData graph from the three knowledge sources.

    Usage
    -----
    builder = HeteroGraphBuilder(cfg)
    graph, node_maps = builder.build(
        text_chunks=chunks,
        entities=entities,
        table_rows=rows,
        kg_triples=triples,
        question_emb=q_emb,       # optional: embed the query as a node
        question_text=question,
    )
    """

    def __init__(self, cfg):
        self.cfg = cfg

    def build(
        self,
        text_chunks: List[TextChunk],
        entities: Dict[str, KGEntity],
        table_rows: List[TableRow],
        kg_triples: List[KGTriple],
        question_emb: Optional[np.ndarray] = None,
        question_text: str = "",
        entity_mentions: Optional[Dict[str, List[str]]] = None,
    ) -> Tuple["HeteroData", Dict]:
        """
        Build a HeteroData graph.

        Parameters
        ----------
        text_chunks       : embedded text chunks
        entities          : entity_name → KGEntity dict
        table_rows        : embedded table rows
        kg_triples        : raw KG triples for edge construction
        question_emb      : query embedding (adds Question node)
        question_text     : raw question string
        entity_mentions   : chunk_id → [entity_names] (for mention edges)

        Returns
        -------
        (HeteroData graph, node_maps dict)
        node_maps keys: 'text', 'kg', 'table', 'question'
        Each maps node index → original object
        """
        if not PYG_AVAILABLE:
            raise RuntimeError("Install torch-geometric: pip install torch-geometric")

        data = HeteroData()

        # ── 1. Add node feature tensors ───────────────────────────────────────
        text_nodes, kg_nodes, table_nodes = [], [], []

        # Text chunk nodes
        for idx, chunk in enumerate(text_chunks[: self.cfg.max_nodes_per_type]):
            text_nodes.append(TextChunkNode(
                node_id=chunk.chunk_id, text=chunk.text,
                source_doc=chunk.source_doc, embedding=chunk.embedding, graph_idx=idx,
            ))

        # KG entity nodes
        for idx, (name, entity) in enumerate(
            list(entities.items())[: self.cfg.max_nodes_per_type]
        ):
            if entity.embedding is not None:
                kg_nodes.append(KGEntityNode(
                    node_id=name, name=name,
                    embedding=entity.embedding, graph_idx=idx,
                ))

        # Table row nodes
        for idx, row in enumerate(table_rows[: self.cfg.max_nodes_per_type]):
            table_nodes.append(TableRowNode(
                node_id=row.row_id, table_id=row.table_id,
                table_title=row.table_title, row_text=row.row_text,
                embedding=row.embedding, graph_idx=idx,
            ))

        # Set node features
        if text_nodes:
            text_embs = np.stack([n.embedding for n in text_nodes])
            data["text_chunk"].x = torch.from_numpy(text_embs).float()
        else:
            data["text_chunk"].x = torch.zeros((1, self.cfg.embedding_dim))

        if kg_nodes:
            kg_dim = kg_nodes[0].embedding.shape[0]
            kg_embs = np.stack([n.embedding for n in kg_nodes])
            data["kg_entity"].x = torch.from_numpy(kg_embs).float()
        else:
            data["kg_entity"].x = torch.zeros((1, self.cfg.embedding_dim // 4))

        if table_nodes:
            tbl_embs = np.stack([n.embedding for n in table_nodes])
            data["table_row"].x = torch.from_numpy(tbl_embs).float()
        else:
            data["table_row"].x = torch.zeros((1, self.cfg.embedding_dim))

        # Question node
        if question_emb is not None:
            data["question"].x = torch.from_numpy(
                question_emb.reshape(1, -1)
            ).float()
            question_nodes = [QuestionNode(
                node_id="q0", question=question_text,
                embedding=question_emb, graph_idx=0,
            )]
        else:
            data["question"].x = torch.zeros((1, self.cfg.embedding_dim))
            question_nodes = []

        # ── 2. Build edge index tensors ───────────────────────────────────────
        # a) KG relation edges
        self._build_kg_edges(data, kg_nodes, kg_triples)

        # b) Text similarity edges (cosine threshold)
        if len(text_nodes) > 1:
            self._build_text_similarity_edges(data, text_nodes)

        # c) Table–text links (entity mention in table title vs text chunk)
        if table_nodes and text_nodes:
            self._build_table_text_links(data, table_nodes, text_nodes)

        # d) Entity mention edges (text chunk → KG entity)
        if entity_mentions and text_nodes and kg_nodes:
            self._build_entity_mention_edges(data, text_nodes, kg_nodes, entity_mentions)

        # e) Question → all node types (top-k by similarity, or all for small graphs)
        if question_emb is not None:
            self._build_question_edges(data, text_nodes, kg_nodes, table_nodes, question_emb)

        node_maps = {
            "text": text_nodes,
            "kg": kg_nodes,
            "table": table_nodes,
            "question": question_nodes,
        }
        return data, node_maps

    # ── Edge builders ─────────────────────────────────────────────────────────

    def _build_kg_edges(self, data: "HeteroData", kg_nodes: List[KGEntityNode],
                        triples: List[KGTriple]):
        """Add KG relation edges."""
        name2idx = {n.node_id: n.graph_idx for n in kg_nodes}
        src_list, dst_list = [], []
        for triple in triples:
            src = name2idx.get(triple.head)
            dst = name2idx.get(triple.tail)
            if src is not None and dst is not None:
                src_list.append(src)
                dst_list.append(dst)
        if src_list:
            edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long)
        data["kg_entity", "kg_relation", "kg_entity"].edge_index = edge_index

    def _build_text_similarity_edges(self, data: "HeteroData", text_nodes: List[TextChunkNode]):
        """Connect text chunks with cosine similarity > threshold."""
        embs = np.stack([n.embedding for n in text_nodes])
        # Compute cosine similarity matrix (embeddings already L2-normalised)
        sim_matrix = embs @ embs.T
        threshold = self.cfg.text_similarity_threshold
        src_list, dst_list = [], []
        n = len(text_nodes)
        for i in range(n):
            for j in range(i + 1, n):
                if sim_matrix[i, j] >= threshold:
                    src_list.extend([i, j])
                    dst_list.extend([j, i])
        if src_list:
            edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long)
        data["text_chunk", "text_similar", "text_chunk"].edge_index = edge_index

    def _build_table_text_links(self, data: "HeteroData",
                                table_nodes: List[TableRowNode],
                                text_nodes: List[TextChunkNode]):
        """Link table rows to text chunks with similar content."""
        tbl_embs = np.stack([n.embedding for n in table_nodes])
        txt_embs = np.stack([n.embedding for n in text_nodes])
        sim_matrix = tbl_embs @ txt_embs.T
        threshold = self.cfg.table_text_link_threshold
        src_list, dst_list = [], []
        for ti in range(len(table_nodes)):
            top_text = np.where(sim_matrix[ti] >= threshold)[0]
            for xi in top_text:
                src_list.append(ti)
                dst_list.append(int(xi))
        if src_list:
            edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long)
        data["table_row", "table_text_link", "text_chunk"].edge_index = edge_index
        # Reverse
        if src_list:
            rev_edge = torch.tensor([dst_list, src_list], dtype=torch.long)
        else:
            rev_edge = torch.zeros((2, 0), dtype=torch.long)
        data["text_chunk", "table_text_link_rev", "table_row"].edge_index = rev_edge

    def _build_entity_mention_edges(self, data: "HeteroData",
                                    text_nodes: List[TextChunkNode],
                                    kg_nodes: List[KGEntityNode],
                                    entity_mentions: Dict[str, List[str]]):
        """Add edges from text chunk nodes to mentioned KG entities."""
        chunk_id2idx = {n.node_id: n.graph_idx for n in text_nodes}
        entity_name2idx = {n.node_id: n.graph_idx for n in kg_nodes}
        src_list, dst_list = [], []
        for chunk_id, entity_names in entity_mentions.items():
            ci = chunk_id2idx.get(chunk_id)
            if ci is None:
                continue
            for ename in entity_names:
                ei = entity_name2idx.get(ename)
                if ei is not None:
                    src_list.append(ci)
                    dst_list.append(ei)
        if src_list:
            edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long)
        data["text_chunk", "entity_mention", "kg_entity"].edge_index = edge_index
        # Reverse
        if src_list:
            rev_edge = torch.tensor([dst_list, src_list], dtype=torch.long)
        else:
            rev_edge = torch.zeros((2, 0), dtype=torch.long)
        data["kg_entity", "entity_mention_rev", "text_chunk"].edge_index = rev_edge

    def _build_question_edges(self, data: "HeteroData",
                              text_nodes: List[TextChunkNode],
                              kg_nodes: List[KGEntityNode],
                              table_nodes: List[TableRowNode],
                              q_emb: np.ndarray):
        """Connect question node to top-k most similar nodes of each type."""
        top_k = 5

        def _top_k_edges(candidates, node_field):
            if not candidates:
                data["question", f"asks_about_{node_field}", node_field].edge_index = \
                    torch.zeros((2, 0), dtype=torch.long)
                return
            cand_embs = np.stack([n.embedding for n in candidates])
            scores = cand_embs @ q_emb.reshape(-1)
            top_indices = np.argsort(scores)[::-1][:top_k]
            src = [0] * len(top_indices)
            dst = [int(i) for i in top_indices]
            data["question", f"asks_about_{node_field}", node_field].edge_index = \
                torch.tensor([src, dst], dtype=torch.long)

        _top_k_edges(text_nodes, "text_chunk")
        _top_k_edges(kg_nodes, "kg_entity")
        _top_k_edges(table_nodes, "table_row")
