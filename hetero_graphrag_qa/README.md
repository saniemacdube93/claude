# HeteroGraphRAG: Question Answering over Heterogeneous Knowledge Sources

**PhD Paper 1** — Computer Science PhD, "Question Answering over Heterogeneous Sources"

> A GraphRAG system that jointly reasons over three heterogeneous knowledge sources —
> unstructured text (Wikipedia passages), structured knowledge graphs (Freebase/Wikidata),
> and semi-structured tables (Wikipedia tables) — using a Heterogeneous Graph Transformer (HGT)
> for cross-source evidence fusion.

---

## Architecture Overview

```
Question
   │
   ├─→ Entity Linker ──────────────→ KG Retriever (BFS, ≤2-hop)
   │                                      │
   ├─→ Dense Retriever (FAISS) ────→ Text Chunks (BAAI/bge-large)
   │                                      │
   └─→ Table Retriever (TF-IDF+Dense) → Table Rows (BAAI/bge-large)
                                          │
                          Heterogeneous Graph Construction (PyG HeteroData)
                          [TextChunk ↔ KGEntity ↔ TableRow ↔ Question]
                                          │
                          HGT: Heterogeneous Graph Transformer (2-layer)
                          [Multi-head cross-type attention]
                                          │
                          Fusion Retriever (weighted score combination)
                                          │
                          Ollama: llama3.1:8b (local, MPS-accelerated)
                                          │
                                     Answer + Source Attribution
```

---

## Datasets

| Dataset | Task | Size | Source |
|---------|------|------|--------|
| **WebQSP** | KG QA (1-2 hop) | 4,737 Q/A | Freebase subgraph |
| **HybridQA** | Table + Text QA | 69,611 Q/A | Wikipedia |
| **MetaQA** | KG QA (1/2/3 hop) | 400K Q/A | Movie KG |

---

## MacBook Pro M4 MAX Setup (PyCharm)

### Prerequisites

| Requirement | Version |
|-------------|---------|
| macOS | 14.0+ (Sonoma) |
| Python | 3.11 (recommended) |
| Ollama | Latest |
| PyCharm | Professional or Community |

---

### Step 1: Clone the Repository

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd hetero_graphrag_qa
```

---

### Step 2: Create Python Virtual Environment in PyCharm

1. Open PyCharm → **File → Open** → select the `hetero_graphrag_qa/` folder
2. Go to **PyCharm → Settings (⌘,) → Project → Python Interpreter**
3. Click **Add Interpreter → Add Local Interpreter → Virtualenv**
4. Set **Base interpreter** to Python 3.11 (from Homebrew or python.org)
5. Location: `hetero_graphrag_qa/.venv`
6. Click **OK**

Alternatively, from the Terminal tab inside PyCharm:
```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

---

### Step 3: Install Dependencies

In the PyCharm Terminal (ensure venv is active — you should see `(.venv)` in the prompt):

```bash
pip install --upgrade pip

# Install PyTorch with MPS support (Apple Silicon)
pip install torch torchvision torchaudio

# Install PyTorch Geometric
pip install torch-geometric
# Then install scatter/sparse for your torch version:
pip install torch-scatter torch-sparse -f https://data.pyg.org/whl/torch-2.1.0+cpu.html

# Install all other dependencies
pip install -r requirements.txt

# Install spaCy English model
python -m spacy download en_core_web_sm

# Install NLTK data
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"

# Install package in editable mode
pip install -e .
```

---

### Step 4: Install and Start Ollama

```bash
# Install Ollama (if not already installed)
brew install ollama

# Start the Ollama server (keep this terminal open)
ollama serve

# In a NEW terminal: pull the LLM model (~5GB download)
ollama pull llama3.1:8b

# Verify it works
ollama run llama3.1:8b "What is 2+2?"
```

---

### Step 5: Configure Environment Variables

```bash
cp .env.example .env
# Edit .env if you need to change OLLAMA_HOST or add your HuggingFace token
```

For HuggingFace token (needed for some datasets):
- Go to https://huggingface.co/settings/tokens
- Create a read token and paste it in `.env` as `HF_TOKEN=hf_...`

---

### Step 6: Download Datasets

```bash
python main.py download
```

This downloads WebQSP, HybridQA, and MetaQA from HuggingFace.
Data is saved to `data/raw/`.

Expected sizes:
- WebQSP: ~50MB
- HybridQA: ~200MB + tables (~2GB)
- MetaQA: ~500MB

---

### Step 7: Run a Smoke Test (Verify Setup)

```bash
python main.py smoke --dataset hybridqa --n_samples 50 --device mps
```

This runs 50 samples end-to-end. Should complete in ~5 minutes on M4 MAX.

**Expected output:**
```
✓ Smoke test passed. EM=0.XXXX
```

---

### Step 8: Configure PyCharm Run Configurations

In PyCharm, go to **Run → Edit Configurations → + → Python**:

**Configuration 1: Smoke Test**
- Script: `main.py`
- Parameters: `smoke --dataset hybridqa --n_samples 50 --device mps`
- Working dir: `hetero_graphrag_qa/`

**Configuration 2: Full HybridQA Evaluation**
- Script: `main.py`
- Parameters: `eval --dataset hybridqa --split validation --device mps --run_baselines`
- Working dir: `hetero_graphrag_qa/`

**Configuration 3: Ablation Study**
- Script: `main.py`
- Parameters: `ablation --dataset hybridqa --max_samples 500 --device mps`
- Working dir: `hetero_graphrag_qa/`

**Configuration 4: Generate Paper Outputs**
- Script: `main.py`
- Parameters: `paper_outputs --results_dir results --plots_dir plots`
- Working dir: `hetero_graphrag_qa/`

**Configuration 5: Tests**
- Script: Use PyCharm's pytest runner
- Test path: `tests/`

---

### Step 9: Run Full Experiments

**For the paper — run in this order:**

```bash
# 1. WebQSP evaluation (KG-heavy dataset)
python main.py eval --dataset webqsp --split test --device mps --run_baselines

# 2. HybridQA evaluation (primary heterogeneous benchmark)
python main.py eval --dataset hybridqa --split validation --device mps --run_baselines

# 3. Ablation study (HybridQA)
python main.py ablation --dataset hybridqa --max_samples 500

# 4. Hop analysis (MetaQA)
python main.py hop_analysis --max_samples 1000

# 5. Generate all tables and plots
python main.py paper_outputs
```

---

## Project Structure

```
hetero_graphrag_qa/
├── main.py                    ← CLI entry point
├── requirements.txt
├── setup.py
├── .env.example
│
├── configs/
│   └── base_config.py         ← All hyperparameters (HeteroGraphRAGConfig)
│
├── data/
│   ├── loaders/               ← Dataset loaders (WebQSP, HybridQA, MetaQA)
│   ├── preprocessors/
│   └── downloaders/
│       └── download_datasets.py
│
├── ingestion/
│   ├── text_ingester.py       ← BAAI/bge-large + chunking
│   ├── kg_ingester.py         ← TransE KG embeddings
│   ├── table_ingester.py      ← Table linearization + embeddings
│   └── index_builder.py       ← FAISS index management
│
├── graph/
│   ├── hetero_graph_builder.py ← PyG HeteroData construction
│   └── node_types.py
│
├── models/
│   ├── hgt.py                 ← Heterogeneous Graph Transformer (HGT)
│   ├── query_encoder.py       ← Shared BAAI/bge encoder (MPS)
│   └── answer_generator.py   ← Ollama llama3.1:8b
│
├── retrieval/
│   ├── entity_linker.py
│   ├── dense_retriever.py
│   ├── kg_retriever.py        ← BFS graph traversal
│   ├── table_retriever.py
│   └── fusion_retriever.py   ← Weighted multi-source fusion
│
├── evaluation/
│   ├── metrics.py             ← EM, F1, Hits@K, MRR, BLEU, ROUGE, attribution
│   └── evaluator.py
│
├── baselines/
│   ├── bm25_baseline.py       ← BM25 + extractive reader
│   ├── dpr_fid_baseline.py    ← DPR + FiD-style
│   ├── kg_only_baseline.py    ← KG traversal only
│   ├── text_only_baseline.py  ← Dense RAG only
│   └── table_only_baseline.py ← Table QA only
│
├── experiments/
│   ├── pipeline.py            ← End-to-end pipeline orchestration
│   ├── run_main_experiments.py ← Table 1: main results
│   ├── run_ablation.py        ← Table 2: ablation
│   ├── run_hop_analysis.py    ← Table 3: hop analysis
│   └── generate_paper_tables.py ← LaTeX table generator
│
├── visualization/
│   ├── result_plots.py        ← 8 paper figures (PDF + PNG)
│   └── graph_visualizer.py   ← Static + interactive graph plots
│
└── tests/
    ├── test_metrics.py
    └── test_ingestion.py
```

---

## Expected Results

Based on the literature, expected ranges for this system:

| Dataset | Metric | Expected Range |
|---------|--------|---------------|
| WebQSP | EM | 65–75% |
| WebQSP | F1 | 70–80% |
| HybridQA | EM | 40–55% |
| HybridQA | F1 | 48–62% |
| MetaQA 1-hop | EM | 85–95% |
| MetaQA 2-hop | EM | 70–85% |
| MetaQA 3-hop | EM | 55–75% |

*Exact numbers depend on the Ollama model quality and FAISS index size.*

---

## Paper Outputs

After running all experiments, `python main.py paper_outputs` generates:

**Paper Tables** (`paper_tables/`):
- `table1_main_results.tex` + `.md`
- `table2_ablation.tex` + `.md`
- `table3_hop_analysis.tex` + `.md`

**Paper Figures** (`plots/`):
- `fig1_main_results_em.pdf` — Bar chart: Model comparison (EM)
- `fig1_main_results_f1.pdf` — Bar chart: Model comparison (F1)
- `fig2_radar_chart.pdf` — Radar: Multi-metric model comparison
- `fig3_ablation_f1.pdf` — Component ablation
- `fig4_hop_analysis.pdf` — Performance vs reasoning depth
- `fig5_source_attribution.pdf` — Source attribution pie chart
- `fig6_latency_accuracy_f1.pdf` — Efficiency vs performance trade-off
- `fig7_score_distribution_f1.pdf` — Per-sample F1 distribution (violin)
- `fig8_source_heatmap.pdf` — Source contribution by question type

---

## Troubleshooting

**MPS not available:**
```python
import torch
print(torch.backends.mps.is_available())  # Should be True on M4 MAX
```
If False: update PyTorch to ≥2.1.0 with `pip install --upgrade torch`

**Ollama connection error:**
- Ensure `ollama serve` is running in a separate terminal
- Check `OLLAMA_HOST` in your `.env` file
- Test: `curl http://localhost:11434/api/tags`

**FAISS out of memory:**
- Reduce `max_nodes_per_type` in `configs/base_config.py`
- Reduce `embedding_batch_size` to 32

**Dataset not found:**
- Run `python main.py download` first
- Check your `HF_TOKEN` in `.env` for gated datasets

**HGT / PyG issues:**
```bash
pip install torch-geometric --upgrade
pip install torch-scatter torch-sparse -f https://data.pyg.org/whl/torch-2.1.0+cpu.html
```

---

## Citation (for your paper)

When the paper is published, cite as:
```bibtex
@article{hetero_graphrag_2025,
  title={HeteroGraphRAG: Question Answering over Heterogeneous Knowledge Sources},
  author={Your Name},
  journal={MDPI Applied Sciences},
  year={2025}
}
```

---

## PhD Research Arc

| # | Paper | Focus |
|---|-------|-------|
| **1 (this)** | HeteroGraphRAG | Multi-source heterogeneous QA |
| 2 | Temporal HeteroGraphRAG | Dynamic KG maintenance |
| 3 | Cross-lingual HeteroGraphRAG | Multilingual entity alignment |
| 4 | Efficient HeteroGraphRAG | Scalability for massive KGs |
| 5 | Domain-Adaptive HeteroGraphRAG | LLM-driven KG construction |
