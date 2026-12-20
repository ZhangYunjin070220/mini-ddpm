"""An independent CPU-friendly MNIST classifier for generated-sample evaluation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import random
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from src.data import (
    DEFAULT_DATA_DIR,
    create_data_loader,
    create_mnist_dataset,
)


CLASS_COUNT = 10
IMAGE_SHAPE = (1, 32, 32)


@dataclass
class ClassificationOutput:
    """Outputs from an eval-only classifier inference pass."""

    logits: Tensor
    probabilities: Tensor
    predicted_labels: Tensor
    confidence: Tensor


class MNISTClassifier(nn.Module):
    """Small independent CNN classifier for normalized 32x32 MNIST images."""

    def __init__(self, dropout: float = 0.1) -> None:
        super().__init__()
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        self.dropout = dropout
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.GroupNorm(8, 32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.GroupNorm(8, 64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.GroupNorm(8, 128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(128, CLASS_COUNT),
        )

    def forward(self, images: Tensor) -> Tensor:
        if not isinstance(images, Tensor):
            raise TypeError("images must be a torch.Tensor")
        if images.ndim != 4 or tuple(images.shape[1:]) != IMAGE_SHAPE:
            raise ValueError(
                "images must have shape [B, 1, 32, 32]; "
                f"got {tuple(images.shape)}"
            )
        if not images.is_floating_point():
            raise TypeError(
                f"images must use a floating dtype, got {images.dtype}"
            )
        if not torch.isfinite(images).all().item():
            raise ValueError("images must contain only finite values")
        if images.min().item() < -1.0001 or images.max().item() > 1.0001:
            raise ValueError(
                "images must be normalized to the range [-1, 1]"
            )
        expected_dtype = self.features[0].weight.dtype
        if images.dtype != expected_dtype:
            raise TypeError(
                f"images dtype must match classifier dtype {expected_dtype}; "
                f"got {images.dtype}"
            )
        return self.head(self.features(images))


def count_classifier_parameters(
    model: nn.Module,
    *,
    trainable_only: bool = True,
) -> int:
    parameters = model.parameters()
    return sum(
        parameter.numel()
        for parameter in parameters
        if not trainable_only or parameter.requires_grad
    )


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def model_weights_sha256(model: nn.Module) -> str:
    """Hash parameter names, shapes, dtypes, and bytes deterministically."""
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        contiguous = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(contiguous.dtype).encode("ascii"))
        digest.update(str(tuple(contiguous.shape)).encode("ascii"))
        digest.update(contiguous.numpy().tobytes())
    return digest.hexdigest()


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def classify_images(
    model: MNISTClassifier,
    images: Tensor,
    *,
    batch_size: int = 256,
) -> ClassificationOutput:
    """Classify images in eval mode without gradients or target labels."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if not isinstance(images, Tensor):
        raise TypeError("images must be a torch.Tensor")
    if images.ndim != 4 or tuple(images.shape[1:]) != IMAGE_SHAPE:
        raise ValueError(
            "images must have shape [B, 1, 32, 32]; "
            f"got {tuple(images.shape)}"
        )

    parameter = next(model.parameters())
    device = parameter.device
    was_training = model.training
    model.eval()
    logits_parts = []
    try:
        with torch.inference_mode():
            for start in range(0, images.shape[0], batch_size):
                batch = images[start : start + batch_size].to(device)
                logits_parts.append(model(batch).cpu())
    finally:
        model.train(was_training)

    logits = torch.cat(logits_parts, dim=0)
    probabilities = torch.softmax(logits, dim=1)
    confidence, predicted_labels = probabilities.max(dim=1)
    return ClassificationOutput(
        logits=logits,
        probabilities=probabilities,
        predicted_labels=predicted_labels,
        confidence=confidence,
    )


def train_one_epoch(
    model: MNISTClassifier,
    loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float, float]:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_examples = 0
    started = time.perf_counter()
    for images, labels in loader:
        images = images.to(device=device, dtype=torch.float32, non_blocking=True)
        labels = labels.to(device=device, dtype=torch.long, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = F.cross_entropy(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.shape[0]
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_examples += images.shape[0]
    return (
        total_loss / total_examples,
        total_correct / total_examples,
        time.perf_counter() - started,
    )


def evaluate_classifier(
    model: MNISTClassifier,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> tuple[float, float, Tensor]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_examples = 0
    confusion = torch.zeros(
        CLASS_COUNT,
        CLASS_COUNT,
        dtype=torch.long,
    )
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device=device, dtype=torch.float32)
            labels = labels.to(device=device, dtype=torch.long)
            logits = model(images)
            loss = F.cross_entropy(logits, labels)
            predictions = logits.argmax(dim=1)

            total_loss += loss.item() * images.shape[0]
            total_correct += (predictions == labels).sum().item()
            total_examples += images.shape[0]
            indices = labels.cpu() * CLASS_COUNT + predictions.cpu()
            confusion += torch.bincount(
                indices,
                minlength=CLASS_COUNT * CLASS_COUNT,
            ).reshape(CLASS_COUNT, CLASS_COUNT)
    return (
        total_loss / total_examples,
        total_correct / total_examples,
        confusion,
    )


def assess_conditional_samples(
    model: MNISTClassifier,
    images: Tensor,
    target_labels: Tensor,
    *,
    batch_size: int = 256,
) -> dict[str, Any]:
    """Score generated images; target labels are used only after prediction."""
    if not isinstance(target_labels, Tensor):
        raise TypeError("target_labels must be a torch.Tensor")
    if target_labels.ndim != 1 or target_labels.shape[0] != images.shape[0]:
        raise ValueError(
            "target_labels must have shape [B] matching images; "
            f"got {tuple(target_labels.shape)}"
        )
    target_labels = target_labels.detach().cpu().long()
    if torch.any(target_labels < 0).item() or torch.any(
        target_labels >= CLASS_COUNT
    ).item():
        raise ValueError("target_labels must be in [0, 9]")

    output = classify_images(model, images, batch_size=batch_size)
    correct = output.predicted_labels == target_labels
    confusion = torch.bincount(
        target_labels * CLASS_COUNT + output.predicted_labels,
        minlength=CLASS_COUNT * CLASS_COUNT,
    ).reshape(CLASS_COUNT, CLASS_COUNT)
    counts = confusion.sum(dim=1)
    correct_per_class = confusion.diag()
    per_class_accuracy = [
        (
            (correct_per_class[index] / counts[index]).item()
            if counts[index].item() > 0
            else None
        )
        for index in range(CLASS_COUNT)
    ]
    return {
        "classification": output,
        "accuracy": correct.float().mean().item(),
        "correct_count": correct.sum().item(),
        "sample_count": images.shape[0],
        "target_count_per_class": counts.tolist(),
        "per_class_accuracy": per_class_accuracy,
        "confusion_matrix": confusion,
    }


def save_classifier_checkpoint(
    path: str | Path,
    model: MNISTClassifier,
    *,
    config: dict[str, Any],
    test_accuracy: float,
    confusion_matrix: Tensor,
) -> Path:
    checkpoint_path = Path(path).expanduser().resolve()
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": config,
            "class_count": CLASS_COUNT,
            "input_shape": list(IMAGE_SHAPE),
            "test_accuracy": test_accuracy,
            "confusion_matrix": confusion_matrix.cpu(),
        },
        checkpoint_path,
    )
    return checkpoint_path


def load_classifier_checkpoint(
    path: str | Path,
    device: torch.device | str = "cpu",
) -> tuple[MNISTClassifier, dict[str, Any]]:
    checkpoint_path = Path(path).expanduser().resolve()
    payload = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )
    required = {"model_state_dict", "config", "class_count", "input_shape"}
    missing = required.difference(payload)
    if missing:
        raise ValueError(
            "classifier checkpoint is missing fields: "
            + ", ".join(sorted(missing))
        )
    if payload["class_count"] != CLASS_COUNT:
        raise ValueError("classifier checkpoint does not have 10 classes")
    if tuple(payload["input_shape"]) != IMAGE_SHAPE:
        raise ValueError("classifier checkpoint input shape is incompatible")
    dropout = float(payload["config"]["model"].get("dropout", 0.0))
    model = MNISTClassifier(dropout=dropout).to(torch.device(device))
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval()
    return model, payload


def save_confusion_matrix(confusion: Tensor, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matrix = confusion.detach().cpu().numpy()
    figure, axis = plt.subplots(figsize=(7, 6))
    image = axis.imshow(matrix, cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set_xlabel("Predicted label")
    axis.set_ylabel("True label")
    axis.set_xticks(range(CLASS_COUNT))
    axis.set_yticks(range(CLASS_COUNT))
    for row in range(CLASS_COUNT):
        for column in range(CLASS_COUNT):
            axis.text(
                column,
                row,
                str(int(matrix[row, column])),
                ha="center",
                va="center",
                fontsize=7,
            )
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def save_training_curve(records: list[dict[str, float | int]], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [int(record["epoch"]) for record in records]
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, [float(r["train_loss"]) for r in records], label="train")
    axes[0].plot(epochs, [float(r["test_loss"]) for r in records], label="test")
    axes[0].set_title("Cross-entropy loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].plot(epochs, [float(r["train_accuracy"]) for r in records], label="train")
    axes[1].plot(epochs, [float(r["test_accuracy"]) for r in records], label="test")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].grid(alpha=0.25)
    axes[1].legend()
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def select_device(requested: str) -> torch.device:
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested, but CUDA is unavailable")
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/classifier_mnist"),
    )
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.epochs <= 0 or args.batch_size <= 0 or args.learning_rate <= 0:
        raise ValueError("epochs, batch-size, and learning-rate must be positive")
    if args.num_workers < 0:
        raise ValueError("--num-workers must be non-negative")

    set_random_seed(args.seed)
    device = select_device(args.device)
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    train_dataset = create_mnist_dataset("train", args.data_dir)
    test_dataset = create_mnist_dataset("test", args.data_dir)
    train_loader = create_data_loader(
        train_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        shuffle=True,
        pin_memory=device.type == "cuda",
    )
    test_loader = create_data_loader(
        test_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        shuffle=False,
        pin_memory=device.type == "cuda",
    )

    model = MNISTClassifier(dropout=0.1).to(device)
    parameter_count = count_classifier_parameters(model)
    initial_weight_sha256 = model_weights_sha256(model)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=1e-4,
    )
    config = {
        "experiment": "independent_mnist_classifier",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "device": str(device),
        "data": {
            "name": "MNIST",
            "data_dir": str(Path(args.data_dir).resolve()),
            "train_size": len(train_dataset),
            "test_size": len(test_dataset),
            "preprocessing": "ToTensor, Normalize(0.5,0.5), zero-pad 28x28 to 32x32",
            "input_shape": list(IMAGE_SHAPE),
            "value_range": [-1.0, 1.0],
            "pretrained_weights": False,
        },
        "model": {
            "name": "MNISTClassifier",
            "architecture": "Conv32-ReLU-Conv64-ReLU-Pool-Conv128-ReLU-Pool-GAP-Linear10",
            "parameters": parameter_count,
            "dropout": 0.1,
            "class_count": CLASS_COUNT,
        },
        "training": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "weight_decay": 1e-4,
            "optimizer": "AdamW",
            "loss": "cross_entropy",
            "num_workers": args.num_workers,
        },
        "environment": {
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "cpu_threads": torch.get_num_threads(),
        },
        "initial_weights_sha256": initial_weight_sha256,
    }
    config_path = output_dir / "classifier_config.json"
    config_path.write_text(
        json.dumps(config, indent=2) + "\n",
        encoding="utf-8",
    )

    metrics_path = output_dir / "classifier_metrics.csv"
    records: list[dict[str, float | int]] = []
    run_started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        train_loss, train_accuracy, train_seconds = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
        )
        test_loss, test_accuracy, confusion = evaluate_classifier(
            model,
            test_loader,
            device,
        )
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "test_loss": test_loss,
            "test_accuracy": test_accuracy,
            "train_seconds": train_seconds,
            "elapsed_seconds": time.perf_counter() - run_started,
        }
        records.append(record)
        print(
            f"epoch={epoch}/{args.epochs} "
            f"train_loss={train_loss:.6f} train_acc={train_accuracy:.4%} "
            f"test_loss={test_loss:.6f} test_acc={test_accuracy:.4%}"
        )

    with metrics_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    final_weight_sha256 = model_weights_sha256(model)
    checkpoint_path = output_dir / "mnist_classifier.pt"
    save_classifier_checkpoint(
        checkpoint_path,
        model,
        config=config,
        test_accuracy=float(records[-1]["test_accuracy"]),
        confusion_matrix=confusion,
    )
    checkpoint_sha256 = file_sha256(checkpoint_path)
    weight_sha256_path = output_dir / "final_weights.sha256"
    weight_sha256_path.write_text(
        f"{final_weight_sha256}  mnist_classifier.pt\n",
        encoding="ascii",
    )
    checkpoint_sha256_path = output_dir / "checkpoint_file.sha256"
    checkpoint_sha256_path.write_text(
        f"{checkpoint_sha256}  mnist_classifier.pt\n",
        encoding="ascii",
    )
    confusion_csv = output_dir / "test_confusion_matrix.csv"
    with confusion_csv.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["true\\predicted", *range(CLASS_COUNT)])
        for label, row in enumerate(confusion.tolist()):
            writer.writerow([label, *row])

    confusion_path = output_dir / "test_confusion_matrix.png"
    save_confusion_matrix(confusion, confusion_path)
    curve_path = output_dir / "training_curve.png"
    save_training_curve(records, curve_path)

    totals = confusion.sum(dim=1)
    per_class_accuracy = [
        (
            confusion[index, index].item() / totals[index].item()
            if totals[index].item() > 0
            else None
        )
        for index in range(CLASS_COUNT)
    ]
    summary = {
        "experiment": "independent_mnist_classifier",
        "status": "completed",
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": checkpoint_sha256,
        "final_weights_sha256_path": str(weight_sha256_path),
        "checkpoint_sha256_path": str(checkpoint_sha256_path),
        "initial_weights_sha256": initial_weight_sha256,
        "final_weights_sha256": final_weight_sha256,
        "parameters": parameter_count,
        "epochs": args.epochs,
        "train_samples": len(train_dataset),
        "test_samples": len(test_dataset),
        "final_train_accuracy": records[-1]["train_accuracy"],
        "final_test_accuracy": records[-1]["test_accuracy"],
        "final_test_loss": records[-1]["test_loss"],
        "per_class_accuracy": per_class_accuracy,
        "elapsed_seconds": time.perf_counter() - run_started,
        "config_path": str(config_path),
        "metrics_path": str(metrics_path),
        "confusion_matrix_csv": str(confusion_csv),
        "confusion_matrix_png": str(confusion_path),
        "training_curve": str(curve_path),
        "pretrained_weights_loaded": False,
        "diffusion_weights_reused": False,
    }
    summary_path = output_dir / "classifier_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"parameters={parameter_count}")
    print(f"test_accuracy={records[-1]['test_accuracy']:.6f}")
    print(f"checkpoint={checkpoint_path}")
    print(f"checkpoint_sha256={checkpoint_sha256}")
    print(f"confusion_matrix={confusion_path}")
    print(f"training_curve={curve_path}")
    print(f"summary={summary_path}")


if __name__ == "__main__":
    main()
