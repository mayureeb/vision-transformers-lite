from dataclasses import dataclass, asdict, field
import json
from pathlib import Path


@dataclass
class DataConfig:
    dataset: str = "cifar10"
    data_root: str = "data"
    batch_size: int = 128
    num_workers: int = 4
    augment: bool = True


@dataclass
class ModelConfig:
    model_type: str = "vit"  # or "cnn"
    img_size: int = 32
    patch_size: int = 4
    in_chans: int = 3
    num_classes: int = 10
    embed_dim: int = 128
    depth: int = 4
    num_heads: int = 4
    mlp_ratio: float = 2.0
    dropout: float = 0.1


@dataclass
class TrainConfig:
    epochs: int = 10
    lr: float = 3e-4
    weight_decay: float = 1e-4
    device: str = "auto"  # "auto", "cpu", "cuda"
    out_dir: str = "experiments"
    run_name: str = "vit_tiny_cifar10"
    seed: int = 42
    save_every: int = 0  # 0 means save only final


@dataclass
class ExperimentConfig:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    @staticmethod
    def from_json(path: str) -> "ExperimentConfig":
        p = Path(path)
        with p.open("r") as f:
            raw = json.load(f)
        data = DataConfig(**raw.get("data", {}))
        model = ModelConfig(**raw.get("model", {}))
        train = TrainConfig(**raw.get("train", {}))
        return ExperimentConfig(data=data, model=model, train=train)

    def to_json(self, path: str):
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w") as f:
            json.dump(
                {
                    "data": asdict(self.data),
                    "model": asdict(self.model),
                    "train": asdict(self.train),
                },
                f,
                indent=2,
            )
