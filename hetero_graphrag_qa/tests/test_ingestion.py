"""Unit tests for ingestion modules."""
import numpy as np
import pytest

from configs.base_config import HeteroGraphRAGConfig
from ingestion.text_ingester import TextIngester
from ingestion.kg_ingester import KGIngester
from ingestion.table_ingester import TableIngester
from data.loaders.base_loader import KGTriple, TableRecord


@pytest.fixture
def cfg():
    c = HeteroGraphRAGConfig(device="cpu")
    c.embedding_model = "sentence-transformers/all-MiniLM-L6-v2"  # tiny model for tests
    c.embedding_dim = 384
    c.embedding_batch_size = 4
    return c


def test_text_chunking(cfg):
    ingester = TextIngester(cfg)
    passages = ["This is a test passage. " * 50]
    chunks = ingester._chunk_text(passages[0], "doc_0")
    assert len(chunks) > 0
    assert all(c.chunk_id.startswith("doc_0") for c in chunks)


def test_kg_ingester_vocab():
    from configs.base_config import HeteroGraphRAGConfig
    cfg = HeteroGraphRAGConfig(device="cpu")
    ingester = KGIngester(cfg)
    triples = [
        KGTriple(head="Alice", relation="knows", tail="Bob"),
        KGTriple(head="Bob", relation="works_at", tail="Acme"),
    ]
    ingester._build_vocab(triples)
    assert "Alice" in ingester.entity2id
    assert "Bob" in ingester.entity2id
    assert "Acme" in ingester.entity2id
    assert "knows" in ingester.rel2id


def test_kg_adjacency():
    from configs.base_config import HeteroGraphRAGConfig
    cfg = HeteroGraphRAGConfig(device="cpu")
    ingester = KGIngester(cfg)
    triples = [KGTriple(head="A", relation="rel", tail="B")]
    ingester._build_vocab(triples)
    ingester._build_adjacency(triples)
    assert ("rel", "B") in ingester.entities["A"].outgoing
    assert ("rel", "A") in ingester.entities["B"].incoming


def test_table_linearization():
    table = TableRecord(
        table_id="t1",
        title="Movies",
        headers=["Title", "Director", "Year"],
        rows=[["The Dark Knight", "Christopher Nolan", "2008"]],
    )
    rows = TableIngester._table_to_rows(table)
    assert len(rows) >= 1
    assert "The Dark Knight" in rows[0].row_text
    assert "Christopher Nolan" in rows[0].row_text
