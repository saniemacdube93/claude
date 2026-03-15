"""
Heterogeneous Graph Visualizer
-------------------------------
Generates interactive and static visualizations of the heterogeneous knowledge graph.

Outputs:
  1. Static NetworkX matplotlib plot (for paper figures)
  2. Interactive PyVis HTML (for exploration/demo)
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx
from loguru import logger

from data.loaders.base_loader import KGTriple
from ingestion.text_ingester import TextChunk
from ingestion.table_ingester import TableRow
from ingestion.kg_ingester import KGEntity


# Node type colours for paper figures
NODE_COLORS = {
    "text_chunk": "#2196F3",     # Blue
    "kg_entity": "#FF9800",      # Orange
    "table_row": "#4CAF50",      # Green
    "question": "#F44336",       # Red
}

EDGE_COLORS = {
    "text_similar": "#90CAF9",
    "kg_relation": "#FFCC02",
    "table_text_link": "#A5D6A7",
    "entity_mention": "#FFAB40",
    "asks_about": "#EF9A9A",
}

NODE_SHAPES = {
    "text_chunk": "o",           # circle
    "kg_entity": "s",            # square
    "table_row": "D",            # diamond
    "question": "*",             # star
}


class GraphVisualizer:
    """
    Builds and visualizes small sample heterogeneous graphs.
    Used to generate the system architecture figure in the paper.
    """

    def __init__(self, plots_dir: Path):
        self.plots_dir = Path(plots_dir)
        self.plots_dir.mkdir(parents=True, exist_ok=True)

    def visualize_sample_graph(
        self,
        text_chunks: List[TextChunk],
        entities: Dict[str, KGEntity],
        table_rows: List[TableRow],
        kg_triples: List[KGTriple],
        question: str = "",
        max_nodes_per_type: int = 8,
        title: str = "Heterogeneous Knowledge Graph",
        filename: str = "hetero_graph_sample",
    ):
        """
        Static matplotlib visualization of a sample heterogeneous graph.
        Suitable for inclusion in the paper (Figure: System Architecture).
        """
        G = nx.MultiDiGraph()

        # Add nodes
        for i, chunk in enumerate(text_chunks[:max_nodes_per_type]):
            G.add_node(
                f"text_{i}",
                node_type="text_chunk",
                label=chunk.text[:30] + "…",
            )

        entity_list = list(entities.items())[:max_nodes_per_type]
        for name, entity in entity_list:
            G.add_node(
                f"kg_{name}",
                node_type="kg_entity",
                label=name[:20],
            )

        for i, row in enumerate(table_rows[:max_nodes_per_type]):
            G.add_node(
                f"table_{i}",
                node_type="table_row",
                label=row.table_title[:20] + f" r{i}",
            )

        if question:
            G.add_node("question_0", node_type="question", label=question[:40] + "…")

        # Add KG edges
        entity_nodes = {name for name, _ in entity_list}
        for triple in kg_triples[:20]:
            if triple.head in entity_nodes and triple.tail in entity_nodes:
                G.add_edge(
                    f"kg_{triple.head}", f"kg_{triple.tail}",
                    edge_type="kg_relation", label=triple.relation[:15],
                )

        # Add some text similarity edges (mock)
        text_nodes = [f"text_{i}" for i in range(min(3, len(text_chunks)))]
        for i in range(len(text_nodes) - 1):
            G.add_edge(text_nodes[i], text_nodes[i+1], edge_type="text_similar")

        # Add question → KG entity edges
        if question:
            for name, _ in entity_list[:3]:
                G.add_edge("question_0", f"kg_{name}", edge_type="asks_about")

        self._draw_static(G, title, filename)

    def _draw_static(self, G: nx.MultiDiGraph, title: str, filename: str):
        """Draw the graph with matplotlib using spring layout."""
        fig, ax = plt.subplots(figsize=(14, 10))
        ax.set_facecolor("#F8F9FA")

        pos = nx.spring_layout(G, k=2.5, iterations=50, seed=42)

        # Draw by node type (separate scatter for shape support)
        for node_type, color in NODE_COLORS.items():
            nodes = [n for n, d in G.nodes(data=True) if d.get("node_type") == node_type]
            if not nodes:
                continue
            nx.draw_networkx_nodes(
                G, pos, nodelist=nodes, ax=ax,
                node_color=color, node_size=500, alpha=0.9,
                node_shape=NODE_SHAPES.get(node_type, "o"),
            )

        # Draw edges coloured by type
        for edge_type, color in EDGE_COLORS.items():
            edges = [(u, v) for u, v, d in G.edges(data=True)
                     if d.get("edge_type") == edge_type]
            if edges:
                nx.draw_networkx_edges(
                    G, pos, edgelist=edges, ax=ax,
                    edge_color=color, alpha=0.6, width=1.5,
                    arrowsize=15, arrowstyle="->",
                    connectionstyle="arc3,rad=0.1",
                )

        # Labels
        labels = {n: d.get("label", n[:15]) for n, d in G.nodes(data=True)}
        nx.draw_networkx_labels(G, pos, labels, ax=ax, font_size=7, font_color="black")

        # Legend
        legend_elements = [
            mpatches.Patch(color=NODE_COLORS["text_chunk"], label="Text Chunk"),
            mpatches.Patch(color=NODE_COLORS["kg_entity"], label="KG Entity"),
            mpatches.Patch(color=NODE_COLORS["table_row"], label="Table Row"),
            mpatches.Patch(color=NODE_COLORS["question"], label="Question"),
        ]
        ax.legend(handles=legend_elements, loc="upper left", framealpha=0.9)

        ax.set_title(title, fontsize=15, fontweight="bold", pad=20)
        ax.axis("off")
        fig.tight_layout()

        pdf_path = self.plots_dir / f"{filename}.pdf"
        png_path = self.plots_dir / f"{filename}.png"
        fig.savefig(pdf_path, format="pdf", dpi=300, bbox_inches="tight")
        fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight")
        plt.close(fig)
        logger.success(f"Graph visualization saved: {pdf_path}")

    def create_interactive_html(
        self,
        G: nx.MultiDiGraph,
        filename: str = "hetero_graph_interactive",
    ):
        """Generate an interactive PyVis HTML visualization for exploration."""
        try:
            from pyvis.network import Network
        except ImportError:
            logger.warning("PyVis not installed. Skipping interactive graph. pip install pyvis")
            return

        net = Network(height="750px", width="100%", bgcolor="#222222", font_color="white")
        net.toggle_physics(True)

        type_colors = {
            "text_chunk": "#2196F3",
            "kg_entity": "#FF9800",
            "table_row": "#4CAF50",
            "question": "#F44336",
        }

        for node, data in G.nodes(data=True):
            ntype = data.get("node_type", "unknown")
            net.add_node(
                node,
                label=data.get("label", node[:20]),
                color=type_colors.get(ntype, "#AAAAAA"),
                title=f"Type: {ntype}\nID: {node}",
                size=20 if ntype == "question" else 12,
            )

        for u, v, data in G.edges(data=True):
            net.add_edge(u, v, title=data.get("label", data.get("edge_type", "")))

        out_path = self.plots_dir / f"{filename}.html"
        net.save_graph(str(out_path))
        logger.success(f"Interactive graph saved: {out_path}")
