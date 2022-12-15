# Tiny Vision Transformer Project (package-style, fixed for Python 3.12)

This is a small but structured project that trains a **tiny Vision Transformer**
on CIFAR-10, with a **CNN baseline** for comparison. It is organized almost
like a Python package and now works cleanly with Python 3.12.

## Layout

```text
vit_tiny_project_fixed/
├─ vit_tiny/
│  ├─ __init__.py
│  ├─ config.py          # dataclasses for data/model/train configs
│  ├─ data.py            # CIFAR-10 dataloaders
│  ├─ train.py           # training loop + experiment runner
│  ├─ eval.py            # load a checkpoint and evaluate
│  ├─ models/
│  │  ├─ __init__.py
│  │  ├─ vit.py          # Tiny ViT implementation
│  │  └─ cnn_baseline.py # CNN comparison model
│  └─ utils/
│     ├─ __init__.py
│     ├─ seed.py         # set_seed helper
│     └─ logging.py      # MetricHistory for metrics
├─ scripts/
│  ├─ train_vit.py           # run tiny ViT on CIFAR-10
│  └─ train_cnn_baseline.py  # run CNN baseline
├─ experiments/          # training runs get logged here
├─ vit_tiny_example_config.json
└─ setup.py
```

## Install dependencies

From inside this folder:

```bash
pip install torch torchvision matplotlib
```

Optionally, you can install the package itself in editable mode:

```bash
pip install -e .
```

## Run tiny ViT

From inside `vit_tiny_project_fixed/`:

```bash
python scripts/train_vit.py
```

The script automatically adds the project root to `PYTHONPATH`, so you
don't need to export anything manually.

This will:
- download CIFAR-10 into `data/` (if missing)
- train tiny ViT for 10 epochs
- save weights + `metrics.json` under `experiments/vit_tiny_cifar10_YYYYMMDD-HHMMSS/`

## Run CNN baseline

```bash
python scripts/train_cnn_baseline.py
```

This trains the CNN baseline with the same data pipeline, so you can compare
test accuracy and show understanding of both convolutional and transformer
architectures.


## Results on CIFAR-10

Both models were trained for 10 epochs on CPU using the same data pipeline
(random crop + horizontal flip + normalization) and the default configs
in `scripts/train_vit.py` and `scripts/train_cnn_baseline.py`.

### Tiny Vision Transformer

Run: `experiments/vit_tiny_cifar10_20251114-031128`

| Epoch | Train Acc | Test Acc |
|-------|-----------|----------|
| 1     | 0.305     | 0.385    |
| 2     | 0.419     | 0.466    |
| 3     | 0.489     | 0.526    |
| 4     | 0.525     | 0.556    |
| 5     | 0.550     | 0.590    |
| 6     | 0.574     | 0.601    |
| 7     | 0.588     | 0.628    |
| 8     | 0.601     | 0.642    |
| 9     | 0.621     | **0.652** |
| 10    | 0.629     | 0.647    |

Peak test accuracy: **65.2%**

### CNN Baseline

Run: `experiments/cnn_baseline_cifar10_20251114-033739`

| Epoch | Train Acc | Test Acc |
|-------|-----------|----------|
| 1     | 0.429     | 0.580    |
| 2     | 0.555     | 0.607    |
| 3     | 0.606     | 0.687    |
| 4     | 0.636     | 0.708    |
| 5     | 0.654     | 0.710    |
| 6     | 0.670     | 0.721    |
| 7     | 0.684     | 0.707    |
| 8     | 0.695     | 0.756    |
| 9     | 0.707     | 0.749    |
| 10    | 0.717     | **0.763** |

Peak test accuracy: **76.3%**

### Short observation

On CIFAR-10, the small CNN still performs better than the tiny ViT under the
same training budget. This matches the intuition that transformers usually
need more data, stronger regularization, or longer training to close the gap
with convolutional baselines on small images. This project is mainly about
showing the full pipeline: clean configs, separate modules for data and
models, and reproducible experiments with both architectures.
