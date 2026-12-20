"""MNIST dataset and DataLoader utilities for DDPM training."""

from pathlib import Path
from typing import Any, Literal

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT / "artifacts" / "data"
IMAGE_SIZE = 32


def build_mnist_transform() -> transforms.Compose:
    """Convert MNIST to float32 in [-1, 1] and zero-pad 28x28 to 32x32."""
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5,), std=(0.5,)),
            transforms.Pad(padding=2, fill=0),
        ]
    )


def create_mnist_dataset(
    split: Literal["train", "test"],
    data_dir: str | Path = DEFAULT_DATA_DIR,
    *,
    download: bool = True,
) -> datasets.MNIST:
    """Create one transformed MNIST split."""
    if split not in {"train", "test"}:
        raise ValueError("split must be either 'train' or 'test'")

    root = Path(data_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    return datasets.MNIST(
        root=str(root),
        train=split == "train",
        download=download,
        transform=build_mnist_transform(),
    )


def create_data_loader(
    dataset: Dataset[Any],
    *,
    batch_size: int,
    num_workers: int,
    seed: int,
    shuffle: bool,
    drop_last: bool = False,
    pin_memory: bool = False,
) -> DataLoader:
    """Build a CPU/Windows-safe loader with a local deterministic generator."""
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")
    if not isinstance(num_workers, int) or isinstance(num_workers, bool) or num_workers < 0:
        raise ValueError(f"num_workers must be a non-negative integer, got {num_workers!r}")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise TypeError(f"seed must be an integer, got {type(seed).__name__}")

    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        generator=generator,
        persistent_workers=num_workers > 0,
    )


def get_mnist_dataloaders(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    *,
    batch_size: int = 64,
    num_workers: int = 0,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader]:
    """Return deterministic training and test MNIST loaders."""
    train_dataset = create_mnist_dataset("train", data_dir)
    test_dataset = create_mnist_dataset("test", data_dir)

    train_loader = create_data_loader(
        train_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        seed=seed,
        shuffle=True,
    )
    test_loader = create_data_loader(
        test_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        seed=seed,
        shuffle=False,
    )
    return train_loader, test_loader
