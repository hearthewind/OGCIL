# Towards Effective Open-set Graph Class-incremental Learning

**Jiazhen Chen** · **Zheng Ma** · **Sichao Fu**\* · **Mingbin Feng** · **Tony S. Wirjanto** · **Weihua Ou**\*

University of Waterloo · Huazhong University of Science and Technology · Guizhou Normal University

**MM '25** — Proceedings of the 33rd ACM International Conference on Multimedia, Dublin, Ireland, October 2025

[[Paper (ACM)](https://doi.org/10.1145/3746027.3754822)] · [[arXiv](https://arxiv.org/abs/2507.17687)]

---

## Overview

Graph class-incremental learning (GCIL) enables graph neural networks to learn new classes over time while retaining knowledge of old ones. Most existing GCIL methods assume a **closed-set** test regime: every test node belongs to a class seen during training. In practice, **unknown classes** often appear at inference time, which makes closed-set GCIL methods prone to overconfident misclassification.

**OGCIL** addresses **open-set graph class-incremental learning (OGCIL)**—a unified setting that must handle both **catastrophic forgetting** and **open-set recognition**. The framework operates in the **embedding space** (rather than generating raw graphs) and combines:

1. **Prototypical conditional VAE (PCVAE)** — synthesizes pseudo in-distribution (ID) embeddings for old classes to replay knowledge without storing raw graph data.
2. **Mixing-based OOD generation** — interpolates pseudo-ID and current-task embeddings to create out-of-distribution (OOD) pseudo samples.
3. **Prototypical hypersphere classification loss** — pulls ID embeddings toward class prototypes while treating OOD and off-class samples as outliers via prototype-aware rejection regions (instead of collapsing all unknowns into a single cluster).
4. **Knowledge distillation** — stabilizes less task-invariant embeddings across incremental tasks while the GNN encoder adapts to new classes.

<!-- TODO: Paste your method figure (e.g., Figure 1 from the paper) -->
![OGCIL framework](assets/method.svg)

---

## Installation

This project uses [uv](https://github.com/astral-sh/uv) for dependency management.

```bash
git clone <repo-url>
cd OGCIL

# Optional: set PyTorch CUDA index in pyproject.toml to match your GPU (e.g. cu128, cu130)

uv sync
```

**Requirements:** Python ≥ 3.13 · PyTorch ≥ 2.9 · PyTorch Geometric ≥ 2.7

---

## Datasets

Data is downloaded automatically on first run and cached under `data/`.

---

## Usage

Example command (hyperparameters in `train.py` / `config/OGCIL/main.yml`):

```bash
uv run python train.py \
    --datasets CoraFull,Photo,Computer,CS,Arxiv \
    --seeds 123,124,125,126,127 \
    --gnn_type GCN \
    --examplar_type CM-plus \
    --num_examplars 5 \
    --device cuda:0
```

Results are written to `outputs/<dataset>_<gnn>_<budget>_<examplar_type>_results.csv`.

### Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--datasets` | `CoraFull,Photo,Computer,CS,Arxiv` | Comma-separated dataset names |
| `--seeds` | `123,124,125,126,127` | Random seeds |
| `--gnn_type` | `GCN` | Backbone: `GCN`, `GAT`, or `GraphTransformer` |
| `--examplar_type` | `CM-plus` | Exemplar selection: `CM` or `CM-plus` |
| `--num_examplars` | `5` | Exemplar budget per class |
| `--device` | `cuda:0` | `cuda:0`, `cpu`, etc. |

### Configuration

- Shared training settings: `config/OGCIL/main.yml`
- Per-dataset hyperparameters: `PARAMS` in `train.py`

---

## Project Structure

```
OGCIL/
├── train.py                  # Main entry point
├── config/OGCIL/main.yml     # Model & training configuration
├── task_utils/
│   ├── main_task.py          # Training / evaluation loop
│   ├── base_task.py          # Incremental learning framework
│   └── evaluation.py         # OSCR, AUC-ROC, AUC-PR, ...
├── backbones/                # GNN encoders (GCN, GAT, GraphTransformer)
├── classifiers/              # Prototype-based open-set classifiers + PCVAE
└── data_utils/               # Dataset loaders
```

---

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{chen2025ogcil,
  author    = {Chen, Jiazhen and Ma, Zheng and Fu, Sichao and Feng, Mingbin and Wirjanto, Tony S. and Ou, Weihua},
  title     = {Towards Effective Open-set Graph Class-incremental Learning},
  booktitle = {Proceedings of the 33rd ACM International Conference on Multimedia (MM '25)},
  year      = {2025},
  address   = {Dublin, Ireland},
  month     = {October},
  doi       = {10.1145/3746027.3754822},
  url       = {https://doi.org/10.1145/3746027.3754822}
}
```
