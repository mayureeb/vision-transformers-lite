from typing import Tuple
from pathlib import Path

import torch
from torch import nn, optim

from .config import ExperimentConfig
from .data import get_loaders
from .models import ViT, CnnBaseline
from .utils import set_seed, MetricHistory


def select_device(cfg_device: str) -> torch.device:
    if cfg_device == "cpu":
        return torch.device("cpu")
    if cfg_device == "cuda":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # auto
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_model(cfg: ExperimentConfig) -> nn.Module:
    mc = cfg.model
    if mc.model_type.lower() == "vit":
        return ViT(
            img_size=mc.img_size,
            patch_size=mc.patch_size,
            in_chans=mc.in_chans,
            num_classes=mc.num_classes,
            embed_dim=mc.embed_dim,
            depth=mc.depth,
            num_heads=mc.num_heads,
            mlp_ratio=mc.mlp_ratio,
            dropout=mc.dropout,
        )
    elif mc.model_type.lower() == "cnn":
        return CnnBaseline(num_classes=mc.num_classes)
    else:
        raise ValueError(f"Unknown model_type: {mc.model_type}")


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
) -> Tuple[float, float]:
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * x.size(0)
        preds = logits.argmax(1)
        correct += (preds == y).sum().item()
        total += y.size(0)
    return running_loss / total, correct / total


def eval_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)

            running_loss += loss.item() * x.size(0)
            preds = logits.argmax(1)
            correct += (preds == y).sum().item()
            total += y.size(0)
    return running_loss / total, correct / total


def run_experiment(cfg: ExperimentConfig):
    import time

    set_seed(cfg.train.seed)
    device = select_device(cfg.train.device)
    print(f"Using device: {device}")

    train_loader, test_loader = get_loaders(cfg.data)
    model = build_model(cfg).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(
        model.parameters(),
        lr=cfg.train.lr,
        weight_decay=cfg.train.weight_decay,
    )

    history = MetricHistory()
    out_root = Path(cfg.train.out_dir)
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    run_dir = out_root / f"{cfg.train.run_name}_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"Saving run outputs to: {run_dir}")

    for epoch in range(1, cfg.train.epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        test_loss, test_acc = eval_one_epoch(model, test_loader, criterion, device)

        history.log("train_loss", train_loss)
        history.log("train_acc", train_acc)
        history.log("test_loss", test_loss)
        history.log("test_acc", test_acc)

        print(
            f"Epoch {epoch:02d} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.3f} | "
            f"test_loss={test_loss:.4f} test_acc={test_acc:.3f}"
        )

        if cfg.train.save_every > 0 and epoch % cfg.train.save_every == 0:
            ckpt_path = run_dir / f"model_epoch{epoch:03d}.pt"
            torch.save(model.state_dict(), ckpt_path)

    # final save
    torch.save(model.state_dict(), run_dir / "model_final.pt")
    history.to_json(run_dir / "metrics.json")

    print("Training complete.")
    print(f"Final model and metrics saved in {run_dir}")
