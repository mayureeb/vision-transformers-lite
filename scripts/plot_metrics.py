# scripts/plot_metrics.py

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt


def load_metrics(run_dir: Path):
    metrics_path = run_dir / "metrics.json"
    if not metrics_path.exists():
        raise FileNotFoundError(f"No metrics.json found in {run_dir}")
    with metrics_path.open("r") as f:
        metrics = json.load(f)
    return metrics


def plot_curves(run_dir: Path):
    metrics = load_metrics(run_dir)

    epochs = list(range(1, len(metrics["train_loss"]) + 1))
    train_loss = metrics["train_loss"]
    test_loss = metrics["test_loss"]
    train_acc = metrics["train_acc"]
    test_acc = metrics["test_acc"]

    # Loss curve
    plt.figure()
    plt.plot(epochs, train_loss, label="train_loss")
    plt.plot(epochs, test_loss, label="test_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"Loss curves – {run_dir.name}")
    plt.legend()
    (run_dir / "loss_curve.png").unlink(missing_ok=True)
    plt.savefig(run_dir / "loss_curve.png", bbox_inches="tight")
    plt.close()

    # Accuracy curve
    plt.figure()
    plt.plot(epochs, train_acc, label="train_acc")
    plt.plot(epochs, test_acc, label="test_acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title(f"Accuracy curves – {run_dir.name}")
    plt.legend()
    (run_dir / "accuracy_curve.png").unlink(missing_ok=True)
    plt.savefig(run_dir / "accuracy_curve.png", bbox_inches="tight")
    plt.close()

    print(f"Saved plots to {run_dir}")


def main():
    if len(sys.argv) != 2:
        print("Usage: python scripts/plot_metrics.py <run_dir>")
        print("Example:")
        print("  python scripts/plot_metrics.py experiments/vit_tiny_cifar10_20251114-031128")
        sys.exit(1)

    run_dir = Path(sys.argv[1])
    plot_curves(run_dir)


if __name__ == "__main__":
    main()
