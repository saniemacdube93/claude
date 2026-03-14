N# CL-TiRGN: Continual-Learning Temporal Knowledge Graph Reasoning Network

> **PhD Extension of TiRGN (IJCAI 2022)** — adds continual learning to Temporal KG reasoning.

---

## What's New (CL-TiRGN)

| Component | Description |
|---|---|
| **TEWC** | Temporal Elastic Weight Consolidation — prevents catastrophic forgetting with exponential time decay |
| **Dynamic Entity Expansion** | Inductively initialises embeddings for new entities appearing in streaming snapshots |
| **Continual Evaluation Protocol** | Forward-MRR, Backward-MRR, Plasticity and Stability metrics |
| **Auto Plots** | Every run saves publication-quality plots to `plots/<dataset>/` |

---

## Installation

```bash
conda create -n tirgn python=3.10
conda init
conda activate tirgn
pip install -r requirement.txt
pip install matplotlib  # for plots
```

---

## How to Run

> Device note: on Apple Silicon use `--device mps`. For NVIDIA GPUs use `--device cuda --gpu 0`.

### Process data (required first):
```bash
cd src
python get_history.py --dataset ICEWS14
```

---

### Standard TiRGN training (unchanged from original)
```bash
python main.py -d ICEWS14 --history-rate 0.3 --train-history-len 9 --test-history-len 9 \
  --dilate-len 1 --lr 0.001 --n-layers 2 --evaluate-every 1 --n-hidden 200 --self-loop \
  --decoder timeconvtranse --encoder convgcn --layer-norm --weight 0.5 \
  --entity-prediction --relation-prediction --add-static-graph \
  --angle 14 --discount 1 --task-weight 0.7 --device mps --save checkpoint
```

### Standard TiRGN test:
```bash
python main.py -d ICEWS14 --history-rate 0.3 --train-history-len 9 --test-history-len 9 \
  --dilate-len 1 --lr 0.001 --n-layers 2 --evaluate-every 1 --n-hidden 200 --self-loop \
  --decoder timeconvtranse --encoder convgcn --layer-norm --weight 0.5 \
  --entity-prediction --relation-prediction --add-static-graph \
  --angle 14 --discount 1 --task-weight 0.7 --device mps --save checkpoint --test
```

---

### CL-TiRGN Continual Training (loads TiRGN checkpoint, then streams)
```bash
# Step 1: Train standard TiRGN first (or use existing checkpoint)
python main.py -d ICEWS14 ... --save checkpoint   # (see above)

# Step 2: CL-TiRGN continual training
python main.py -d ICEWS14 --history-rate 0.3 --train-history-len 9 --test-history-len 9 \
  --dilate-len 1 --lr 0.001 --n-layers 2 --n-hidden 200 --self-loop \
  --decoder timeconvtranse --encoder convgcn --layer-norm --weight 0.5 \
  --entity-prediction --relation-prediction --add-static-graph \
  --angle 14 --discount 1 --task-weight 0.7 --device mps --save checkpoint \
  --continual --ewc-lambda 5000 --tewc-tau 10 --fisher-update-freq 5
```

Plots are saved automatically to `../plots/ICEWS14/` after completion.

---

### 5-Seed Evaluation (publication-quality results)
```bash
# Standard TiRGN (5 seeds):
python run_5seed.py -d ICEWS14 --mode tirgn --device mps

# CL-TiRGN (5 seeds):
python run_5seed.py -d ICEWS14 --mode continual --device mps \
  --ewc-lambda 5000 --tewc-tau 10

# Test-only (skip training, load existing checkpoints):
python run_5seed.py -d ICEWS14 --mode tirgn --test
```

Results: `../plots/ICEWS14/results_ICEWS14_continual.json`
Plots: `../plots/ICEWS14/comparison_ICEWS14.png`

---

### Plot from existing results (standalone)
```bash
# From JSON:
python plot_results.py --json ../plots/ICEWS14/results_ICEWS14_continual.json

# From manual values:
python plot_results.py -d ICEWS14 --mrr 0.4400 --h1 0.3450 --h3 0.4780 --h10 0.6250
```

---

## TEWC Hyperparameters

| Arg | Default | Description |
|---|---|---|
| `--ewc-lambda` | `5000.0` | Regularisation strength (0 = disabled, pure TiRGN) |
| `--tewc-tau` | `10.0` | Temporal decay temperature (larger = slower forgetting) |
| `--fisher-update-freq` | `5` | Update Fisher every N streaming snapshots |

> Setting `--ewc-lambda 0` reduces CL-TiRGN to standard TiRGN fine-tuning (ablation baseline).

---

## Output Files

After each run, the following are generated in `../plots/<dataset>/`:

| File | Description |
|---|---|
| `mrr_comparison.png` | MRR raw vs filtered bar chart |
| `hits_at_k.png` | Hits@1/3/10 bar chart |
| `fmrr_stream.png` | Forward-MRR over streaming snapshots |
| `cep_summary.png` | F-MRR / B-MRR / Plasticity / Stability summary |
| `hits_stream.png` | Hits@k over streaming snapshots |
| `comparison_<dataset>.png` | Full baseline comparison chart |
| `continual_eval_<dataset>.csv` | Per-snapshot CEP metrics |
| `results_<dataset>_<mode>.json` | 5-seed aggregated results |

---

## Baselines Used

| Model | Notes |
|---|---|
| RE-GCN | Direct ancestor of TiRGN |
| TiRGN | Published IJCAI 2022 results |
| CL-TiRGN (ours) | This work |

---

## Cite Original TiRGN
```
@inproceedings{DBLP:conf/ijcai/LiS022,
  author    = {Yujia Li and Shiliang Sun and Jing Zhao},
  title     = {TiRGN: Time-Guided Recurrent Graph Network with Local-Global Historical Patterns for Temporal Knowledge Graph Reasoning},
  booktitle = {IJCAI 2022},
  pages     = {2152--2158},
  year      = {2022},
}
```
