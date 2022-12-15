from typing import Tuple
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from .config import DataConfig


def get_cifar10_loaders(cfg: DataConfig) -> Tuple[DataLoader, DataLoader]:
    if cfg.augment:
        train_tf = transforms.Compose(
            [
                transforms.RandomHorizontalFlip(),
                transforms.RandomCrop(32, padding=4),
                transforms.ToTensor(),
                transforms.Normalize(
                    (0.4914, 0.4822, 0.4465),
                    (0.2023, 0.1994, 0.2010),
                ),
            ]
        )
    else:
        train_tf = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(
                    (0.4914, 0.4822, 0.4465),
                    (0.2023, 0.1994, 0.2010),
                ),
            ]
        )

    test_tf = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(
                (0.4914, 0.4822, 0.4465),
                (0.2023, 0.1994, 0.2010),
            ),
        ]
    )

    train_ds = datasets.CIFAR10(cfg.data_root, train=True, download=True, transform=train_tf)
    test_ds = datasets.CIFAR10(cfg.data_root, train=False, download=True, transform=test_tf)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )
    return train_loader, test_loader


def get_loaders(cfg: DataConfig):
    if cfg.dataset.lower() == "cifar10":
        return get_cifar10_loaders(cfg)
    else:
        raise ValueError(f"Unsupported dataset: {cfg.dataset}")
