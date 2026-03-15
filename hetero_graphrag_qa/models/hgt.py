"""
Heterogeneous Graph Transformer (HGT)
--------------------------------------
Implements the HGT architecture (Hu et al., WWW 2020) for heterogeneous
graphs with multiple node and edge types.

Reference: "Heterogeneous Graph Transformer", Hu et al., WWW 2020.
           https://arxiv.org/abs/2003.01332

Implementation uses PyTorch Geometric's HGTConv as the core layer,
with learned type-specific linear projections and multi-head attention.

Node type projections handle dimension mismatches between:
  - Text/Table embeddings: 1024-dim (BAAI/bge)
  - KG entity embeddings:  256-dim  (TransE)
  - Question embedding:    1024-dim (BAAI/bge)

All are projected to hgt_hidden_dim (256) before message passing.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger

try:
    from torch_geometric.data import HeteroData
    from torch_geometric.nn import HGTConv, Linear
    PYG_AVAILABLE = True
except ImportError:
    PYG_AVAILABLE = False

from graph.node_types import NODE_TYPES, EDGE_TYPES


class HeteroGraphTransformer(nn.Module):
    """
    Two-layer HGT model for heterogeneous knowledge graph reasoning.

    Architecture
    ------------
    Input projection  →  HGTConv Layer 1  →  HGTConv Layer 2  →  Output projection
    (per node type)       (multi-head att)    (multi-head att)    (per node type)

    Parameters
    ----------
    in_channels_dict : dict mapping node_type → input embedding dimension
    hidden_dim       : dimension for HGT attention (default 256)
    out_dim          : output embedding dimension per node (default = hidden_dim)
    num_heads        : attention heads (default 4)
    num_layers       : number of HGT convolution layers (default 2)
    metadata         : (node_types, edge_types) from HeteroData.metadata()
    dropout          : dropout rate
    """

    def __init__(
        self,
        in_channels_dict: Dict[str, int],
        hidden_dim: int = 256,
        out_dim: Optional[int] = None,
        num_heads: int = 4,
        num_layers: int = 2,
        metadata: Optional[Tuple] = None,
        dropout: float = 0.1,
    ):
        super().__init__()
        if not PYG_AVAILABLE:
            raise RuntimeError("Install torch-geometric: pip install torch-geometric")

        self.hidden_dim = hidden_dim
        self.out_dim = out_dim or hidden_dim
        self.dropout = dropout

        # ── Input projections (one per node type) ─────────────────────────────
        self.input_projs = nn.ModuleDict()
        for node_type, in_dim in in_channels_dict.items():
            self.input_projs[node_type] = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
            )

        # ── HGT convolution layers ────────────────────────────────────────────
        node_types = list(in_channels_dict.keys())
        if metadata is None:
            metadata = (node_types, [et for et in EDGE_TYPES])

        self.convs = nn.ModuleList()
        for _ in range(num_layers):
            conv = HGTConv(
                in_channels=hidden_dim,
                out_channels=hidden_dim,
                metadata=metadata,
                heads=num_heads,
                dropout=dropout,
            )
            self.convs.append(conv)

        # ── Output projections ────────────────────────────────────────────────
        self.output_projs = nn.ModuleDict()
        for node_type in node_types:
            self.output_projs[node_type] = nn.Sequential(
                nn.Linear(hidden_dim, self.out_dim),
                nn.LayerNorm(self.out_dim),
            )

        self._init_weights()

    def forward(
        self, x_dict: Dict[str, torch.Tensor], edge_index_dict: Dict
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through HGT.

        Parameters
        ----------
        x_dict         : node_type → feature tensor (N, in_dim)
        edge_index_dict: edge_type → edge_index tensor (2, E)

        Returns
        -------
        dict node_type → updated embedding tensor (N, out_dim)
        """
        # Project each node type to hidden_dim
        h_dict: Dict[str, torch.Tensor] = {}
        for node_type, x in x_dict.items():
            if node_type in self.input_projs:
                h_dict[node_type] = self.input_projs[node_type](x)
            else:
                # Fallback: zero-pad or truncate
                h_dict[node_type] = F.pad(x, (0, self.hidden_dim - x.size(-1)))[:, :self.hidden_dim]

        # HGT message passing layers
        for conv in self.convs:
            h_dict_new = conv(h_dict, edge_index_dict)
            # Residual connection
            for node_type in h_dict:
                if node_type in h_dict_new and h_dict_new[node_type] is not None:
                    h_dict[node_type] = h_dict[node_type] + F.dropout(
                        h_dict_new[node_type], p=self.dropout, training=self.training
                    )

        # Project to output dimension
        out_dict: Dict[str, torch.Tensor] = {}
        for node_type, h in h_dict.items():
            if node_type in self.output_projs:
                out_dict[node_type] = self.output_projs[node_type](h)
            else:
                out_dict[node_type] = h
        return out_dict

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)


class HGTReranker(nn.Module):
    """
    Thin reranking head on top of HGT embeddings.
    Scores each retrieved node against the question representation.

    Used to re-rank retrieved evidence from all three sources jointly.
    """

    def __init__(self, hidden_dim: int = 256):
        super().__init__()
        self.scorer = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self, question_emb: torch.Tensor, candidate_embs: torch.Tensor
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        question_emb  : (1, hidden_dim)
        candidate_embs: (N, hidden_dim)

        Returns
        -------
        scores: (N,) relevance scores
        """
        q_expanded = question_emb.expand(candidate_embs.size(0), -1)
        pair = torch.cat([q_expanded, candidate_embs], dim=-1)
        scores = self.scorer(pair).squeeze(-1)
        return scores
