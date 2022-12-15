"""
Train tiny ViT on CIFAR-10 using the vit_tiny package structure.
"""

import os
import sys

# Ensure parent directory (project root) is on PYTHONPATH
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from vit_tiny.config import ExperimentConfig, DataConfig, ModelConfig, TrainConfig
from vit_tiny.train import run_experiment


def main():
    cfg = ExperimentConfig(
        data=DataConfig(
            dataset="cifar10",
            data_root="data",
            batch_size=128,
            num_workers=4,
            augment=True,
        ),
        model=ModelConfig(
            model_type="vit",
            img_size=32,
            patch_size=4,
            in_chans=3,
            num_classes=10,
            embed_dim=128,
            depth=4,
            num_heads=4,
            mlp_ratio=2.0,
            dropout=0.1,
        ),
        train=TrainConfig(
            epochs=10,
            lr=3e-4,
            weight_decay=1e-4,
            device="auto",
            out_dir="experiments",
            run_name="vit_tiny_cifar10",
            seed=42,
            save_every=0,
        ),
    )

    run_experiment(cfg)


if __name__ == "__main__":
    main()
