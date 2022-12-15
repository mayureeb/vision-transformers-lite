import torch
from torch import nn

from .config import ExperimentConfig
from .data import get_loaders
from .models import ViT, CnnBaseline
from .utils import set_seed


def select_device(cfg_device: str) -> torch.device:
    if cfg_device == "cpu":
        return torch.device("cpu")
    if cfg_device == "cuda":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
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


def eval_checkpoint(cfg: ExperimentConfig, ckpt_path: str):
    set_seed(cfg.train.seed)
    device = select_device(cfg.train.device)
    print(f"Using device: {device}")

    _, test_loader = get_loaders(cfg.data)
    model = build_model(cfg).to(device)

    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt)

    criterion = nn.CrossEntropyLoss()

    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            running_loss += loss.item() * x.size(0)
            preds = logits.argmax(1)
            correct += (preds == y).sum().item()
            total += y.size(0)

    test_loss = running_loss / total
    test_acc = correct / total
    print(f"Test loss={test_loss:.4f} | test_acc={test_acc:.4f}")
    return {"test_loss": test_loss, "test_acc": test_acc}
