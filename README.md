# Advanced NIDS

Unsupervised / self-supervised **Network Intrusion Detection System (NIDS)** with cross-dataset generalization, explainable cluster discovery, live deployment on an attack-dense toy network, and a **shielded autonomous response harness**.

See [PROJECT_GUIDE.md](PROJECT_GUIDE.md) for the full living guideline, paper list, EDA plan, tiered architecture, and evaluation protocol.

---

## Compute & Development Workflow (Local + Kaggle)

Because deep learning training on multi-million-flow datasets exceeds 6 GB local VRAM, this project uses a **hybrid workflow**:

- **Local (Windows / WSL2 + RTX 4060 6 GB):** Code authoring, Git, unit tests, small-sample EDA/prototyping, and running the live toy network + response harness.
- **Kaggle (2× T4 / P100 GPUs + 30 GB RAM):** Heavy EDA on full NF datasets, baseline leaderboards, self-supervised encoder training, graph/context models, and cross-dataset / LOAO experiments.

Inside a Kaggle notebook, pull this repo and install it cleanly without clobbering Kaggle's preinstalled PyTorch/CUDA:

```bash
!git clone https://github.com/KD-git-code/advanced-nids.git
%cd advanced-nids
!pip install -q --no-deps -e .
```

---

## Repository Structure

```text
├── PROJECT_GUIDE.md     # Living project guideline
├── pyproject.toml       # Package definition & optional dependency groups
├── configs/             # YAML configs (data, features, taxonomy, models, harness)
├── data/                # Local data cache (gitignored)
├── docs/                # ADRs (decisions/), data cards, literature notes
├── harness/             # Decoupled autonomous response harness & safety shield
├── lab/                 # Toy attack-dense network (topologies, benign bots, scenarios)
├── models/              # Saved checkpoints & ONNX exports (gitignored)
├── notebooks/           # Exploratory & Kaggle notebooks (logic moves to src/)
├── reports/             # EDA summaries, figures, and benchmark tables
├── scripts/             # CLI helpers (data prep, Kaggle upload, sampling)
├── src/nids/            # Core installable Python package
└── tests/               # Unit tests (transforms, splits, alert schema, shield)
```

## Quickstart (Local)

```bash
# Create virtual environment and install base + dev tools with uv
uv sync --extra dev

# Run smoke tests
uv run pytest
```
