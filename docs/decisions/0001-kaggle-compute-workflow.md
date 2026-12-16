# ADR 0001: Hybrid Local + Kaggle Compute Workflow

- **Date:** 2026-12-17
- **Status:** Accepted
- **Stage:** S0

## Context
Local GPU compute is an RTX 4060 with 6 GB VRAM, which is tight for training deep self-supervised encoders (FT-Transformer, packet-sequence models, GNNs) on multi-million-row NF-v2/v3 datasets. Kaggle provides free 16 GB P100 / 2× 16 GB T4 GPUs, 30 GB RAM, and fast local disk mounting for Parquet datasets.

## Decision
Use a hybrid workflow:
1. **GitHub (`src/nids/`, `configs/`)** is the single source of truth for all reusable code.
2. **Kaggle** runs full-scale EDA, baseline leaderboards, and deep learning training by cloning the GitHub repo (`pip install --no-deps -e .`) and attaching versioned Parquet datasets hosted on Kaggle Datasets.
3. **Local (Windows / WSL2)** handles code authoring, unit tests, small-sample iteration, and the live toy network + response harness (S9–S12).

## Consequences
- Kaggle notebooks stay thin (orchestration + visualization) while logic lives in `src/nids/`.
- `pyproject.toml` keeps heavy DL/CUDA dependencies in optional groups so Kaggle installs never overwrite Kaggle's native PyTorch/CUDA build.
- Datasets should be stored as typed **Parquet** on Kaggle (and ideally pre-sampled 10% stratified variants alongside full splits) to minimize load time and fit within Kaggle's 20 GB working disk and RAM limits.
