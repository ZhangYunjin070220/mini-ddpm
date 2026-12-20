"""Train the mini DDPM noise predictor on MNIST."""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import random
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import Subset

from src.data import (
    DEFAULT_DATA_DIR,
    create_data_loader,
    create_mnist_dataset,
)
from src.diffusion import DiffusionSchedule
from src.sample import save_sample_grid, spaced_sample
from src.unet import (
    IMAGE_SHAPE,
    MAX_TRAINABLE_PARAMETERS,
    UNet,
    count_trainable_parameters,
    validate_parameter_budget,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SAVE_DIR = PROJECT_ROOT / "artifacts"
METRIC_FIELDS = [
    "timestamp_utc",
    "epoch",
    "batch",
    "global_step",
    "samples_seen",
    "loss",
    "learning_rate",
    "batch_seconds",
    "elapsed_seconds",
]


@dataclass
class TrainingStep:
    """Values produced by one optimization step."""

    loss: Tensor
    x_t: Tensor
    predicted_noise: Tensor
    target_noise: Tensor
    timesteps: Tensor
    used_class_labels: Tensor | None = None


def set_random_seed(seed: int) -> None:
    """Seed Python and all available PyTorch devices."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_step(
    model: UNet,
    schedule: DiffusionSchedule,
    optimizer: torch.optim.Optimizer,
    x_0: Tensor,
    class_labels: Tensor | None = None,
    label_dropout: float = 0.0,
) -> TrainingStep:
    """Run one DDPM noise-prediction forward, loss, backward, and update."""
    if x_0.ndim != 4 or tuple(x_0.shape[1:]) != IMAGE_SHAPE:
        raise ValueError(
            f"x_0 must have shape [B, 1, 32, 32], got {tuple(x_0.shape)}"
        )
    if not 0.0 <= label_dropout <= 1.0:
        raise ValueError(f"label_dropout must be in [0, 1], got {label_dropout}")
    if label_dropout > 0.0 and model.num_classes == 0:
        raise ValueError("label_dropout requires a class-conditional model")

    device = next(model.parameters()).device
    x_0 = x_0.to(device=device, dtype=torch.float32, non_blocking=True)
    used_class_labels = None
    if model.num_classes > 0:
        if class_labels is None:
            raise ValueError("class_labels are required for conditional training")
        used_class_labels = class_labels.to(device=device, dtype=torch.long)
        if used_class_labels.ndim != 1 or used_class_labels.shape[0] != x_0.shape[0]:
            raise ValueError(
                "class_labels must have shape [B] matching x_0; "
                f"got {tuple(used_class_labels.shape)}"
            )
        if torch.any(used_class_labels < 0).item() or torch.any(
            used_class_labels >= model.num_classes
        ).item():
            raise ValueError(
                f"class_labels must be in [0, {model.num_classes - 1}]"
            )
        if label_dropout > 0.0:
            dropped = torch.rand(x_0.shape[0], device=device) < label_dropout
            used_class_labels = torch.where(
                dropped,
                torch.full_like(used_class_labels, model.null_class_index),
                used_class_labels,
            )
    noise = torch.randn_like(x_0)
    timesteps = torch.randint(
        0,
        schedule.num_timesteps,
        (x_0.shape[0],),
        device=device,
        dtype=torch.long,
    )
    noisy_images = schedule.q_sample(x_0, timesteps, noise)

    optimizer.zero_grad(set_to_none=True)
    if model.num_classes > 0:
        predicted_noise = model(
            noisy_images,
            timesteps,
            class_labels=used_class_labels,
        )
    else:
        predicted_noise = model(noisy_images, timesteps)
    loss = F.mse_loss(predicted_noise, noise)
    if not torch.isfinite(loss):
        raise RuntimeError(f"non-finite training loss: {loss.item()}")
    loss.backward()
    optimizer.step()

    return TrainingStep(
        loss=loss.detach(),
        x_t=noisy_images.detach(),
        predicted_noise=predicted_noise.detach(),
        target_noise=noise.detach(),
        timesteps=timesteps.detach(),
        used_class_labels=(
            used_class_labels.detach()
            if used_class_labels is not None
            else None
        ),
    )


def save_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    schedule: DiffusionSchedule,
    config: dict[str, Any],
    epoch: int,
    resume_epoch: int,
    global_step: int,
    samples_seen: int,
    best_loss: float,
) -> Path:
    """Atomically save a complete resumable training checkpoint."""
    checkpoint_path = Path(path).expanduser().resolve()
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": 1,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "schedule_state_dict": schedule.state_dict(),
        "config": config,
        "seed": config["seed"],
        "epoch": epoch,
        "resume_epoch": resume_epoch,
        "global_step": global_step,
        "samples_seen": samples_seen,
        "best_loss": best_loss,
        "rng_state": {
            "python": random.getstate(),
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": (
                torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            ),
        },
        "environment": {
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
        },
    }
    temporary_path = checkpoint_path.with_name(checkpoint_path.name + ".tmp")
    torch.save(payload, temporary_path)
    temporary_path.replace(checkpoint_path)
    return checkpoint_path


def load_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    schedule: DiffusionSchedule,
    map_location: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Restore model, optimizer, schedule, counters, and RNG state."""
    checkpoint_path = Path(path).expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint_path}")
    payload = torch.load(
        checkpoint_path,
        map_location=map_location,
        weights_only=False,
    )
    required_keys = {
        "model_state_dict",
        "optimizer_state_dict",
        "schedule_state_dict",
        "config",
        "resume_epoch",
        "global_step",
        "samples_seen",
        "best_loss",
    }
    missing = required_keys.difference(payload)
    if missing:
        raise ValueError(
            "checkpoint is missing required fields: " + ", ".join(sorted(missing))
        )

    model.load_state_dict(payload["model_state_dict"], strict=True)
    optimizer.load_state_dict(payload["optimizer_state_dict"])
    schedule.load_state_dict(payload["schedule_state_dict"], strict=True)

    rng_state = payload.get("rng_state", {})
    if "python" in rng_state:
        random.setstate(rng_state["python"])
    if "torch_cpu" in rng_state:
        torch.set_rng_state(rng_state["torch_cpu"])
    if torch.cuda.is_available() and rng_state.get("torch_cuda") is not None:
        torch.cuda.set_rng_state_all(rng_state["torch_cuda"])
    return payload


def initialize_model_from_checkpoint(
    model: UNet,
    checkpoint_path: str | Path,
) -> None:
    """Initialize common weights while allowing new class-conditioning layers."""
    path = Path(checkpoint_path).expanduser().resolve()
    payload = torch.load(path, map_location="cpu", weights_only=False)
    state_dict = payload.get("model_state_dict", payload)
    incompatible = model.load_state_dict(state_dict, strict=False)
    allowed_missing = {
        "class_embedding.weight",
        "class_projection.weight",
        "class_projection.bias",
    }
    unexpected_missing = set(incompatible.missing_keys) - allowed_missing
    if incompatible.unexpected_keys or unexpected_missing:
        raise RuntimeError(
            "checkpoint is incompatible with target model: "
            f"missing={sorted(unexpected_missing)}, "
            f"unexpected={sorted(incompatible.unexpected_keys)}"
        )


def write_csv_header(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        csv.DictWriter(file, fieldnames=METRIC_FIELDS).writeheader()


def append_metric(path: Path, values: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=METRIC_FIELDS)
        writer.writerow(values)


def read_metrics(path: Path) -> list[dict[str, float | int | str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def plot_loss_curve(metrics_path: Path, output_path: Path) -> Path | None:
    rows = read_metrics(metrics_path)
    if not rows:
        return None

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = [int(row["global_step"]) for row in rows]
    losses = [float(row["loss"]) for row in rows]
    output_path.parent.mkdir(parents=True, exist_ok=True)

    figure, axis = plt.subplots(figsize=(7.5, 4.5))
    axis.plot(steps, losses, color="#1f77b4", linewidth=1.5)
    axis.set_title("DDPM training loss")
    axis.set_xlabel("Optimizer step")
    axis.set_ylabel("MSE noise-prediction loss")
    axis.grid(alpha=0.25)
    if all(loss > 0 for loss in losses):
        axis.set_yscale("log")
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)
    return output_path


def save_training_preview(
    *,
    model: UNet,
    schedule: DiffusionSchedule,
    device: torch.device,
    preview_dir: Path,
    metrics_path: Path,
    global_step: int,
    loss: float,
    grid_size: int,
    sampling_steps: int,
    seed: int,
    class_labels: Tensor | None = None,
) -> tuple[Path, float]:
    """Save a deterministic sample grid and preview metadata."""
    result = spaced_sample(
        model,
        schedule,
        batch_size=grid_size * grid_size,
        num_steps=sampling_steps,
        seed=seed,
        device=device,
        stochastic=True,
        class_labels=class_labels,
    )
    output_path = preview_dir / f"preview_step_{global_step:06d}.png"
    save_sample_grid(
        result.samples,
        grid_size=grid_size,
        steps=sampling_steps,
        elapsed_seconds=result.elapsed_seconds,
        seed=seed,
        output_path=output_path,
        label=f"Training preview | optimizer step {global_step} | loss {loss:.6f}",
    )
    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "global_step": global_step,
        "training_loss": loss,
        "grid_size": grid_size,
        "sampling_steps": sampling_steps,
        "sampling_seed": seed,
        "sampling_seconds": result.elapsed_seconds,
        "class_labels": (
            class_labels.detach().cpu().tolist()
            if class_labels is not None
            else None
        ),
        "device": str(device),
        "image": str(output_path),
    }
    with metrics_path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(metadata) + "\n")
    return output_path, result.elapsed_seconds


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--data-limit",
        type=int,
        default=None,
        help="randomly select at most this many training samples",
    )
    parser.add_argument("--save-dir", type=Path, default=DEFAULT_SAVE_DIR)
    parser.add_argument("--checkpoint-every", type=int, default=1000)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument(
        "--preview-every",
        type=int,
        default=0,
        help="save a sample grid and versioned checkpoint every N optimizer steps",
    )
    parser.add_argument("--preview-grid", type=int, default=4)
    parser.add_argument("--preview-steps", type=int, default=50)
    parser.add_argument("--preview-seed", type=int, default=123)
    parser.add_argument(
        "--conditional",
        action="store_true",
        help="train a 10-class MNIST conditional U-Net",
    )
    parser.add_argument("--class-embedding-dim", type=int, default=64)
    parser.add_argument("--label-dropout", type=float, default=0.0)
    parser.add_argument(
        "--init-from",
        type=Path,
        default=None,
        help="optional unconditional checkpoint from which to initialize",
    )
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="checkpoint path to restore before training",
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.epochs <= 0:
        raise ValueError("--epochs must be positive")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    if args.learning_rate <= 0:
        raise ValueError("--learning-rate must be positive")
    if args.checkpoint_every <= 0:
        raise ValueError("--checkpoint-every must be positive")
    if args.log_every <= 0:
        raise ValueError("--log-every must be positive")
    if args.preview_every < 0:
        raise ValueError("--preview-every must be non-negative")
    if args.preview_grid <= 0:
        raise ValueError("--preview-grid must be positive")
    if args.preview_steps <= 0:
        raise ValueError("--preview-steps must be positive")
    if args.class_embedding_dim <= 0:
        raise ValueError("--class-embedding-dim must be positive")
    if not 0.0 <= args.label_dropout <= 1.0:
        raise ValueError("--label-dropout must be in [0, 1]")
    if args.label_dropout > 0.0 and not args.conditional:
        raise ValueError("--label-dropout requires --conditional")
    if args.num_workers < 0:
        raise ValueError("--num-workers must be non-negative")
    if args.data_limit is not None and args.data_limit <= 0:
        raise ValueError("--data-limit must be positive or omitted")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested, but CUDA is unavailable")


def select_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def build_training_dataset(args: argparse.Namespace, device: torch.device):
    dataset = create_mnist_dataset("train", args.data_dir)
    selected_dataset = dataset
    if args.data_limit is not None and args.data_limit < len(dataset):
        generator = torch.Generator().manual_seed(args.seed)
        indices = torch.randperm(len(dataset), generator=generator)[
            : args.data_limit
        ].tolist()
        selected_dataset = Subset(dataset, indices)

    loader = create_data_loader(
        selected_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        shuffle=True,
        pin_memory=device.type == "cuda",
    )
    return selected_dataset, loader


def collect_git_state() -> dict[str, Any]:
    """Record repository identity and working-tree state without modifying Git."""
    root = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if root.returncode != 0:
        return {"is_repository": False}

    status = subprocess.run(
        ["git", "status", "--short", "--branch"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return {
        "is_repository": True,
        "root": root.stdout.strip(),
        "head": head.stdout.strip() if head.returncode == 0 else None,
        "status": status.stdout.strip(),
    }


def build_run_config(
    args: argparse.Namespace,
    device: torch.device,
    datasets: int,
    parameter_count: int,
) -> dict[str, Any]:
    return {
        "experiment": "mini-ddpm-mnist",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "command_line": [sys.executable, *sys.argv],
        "seed": args.seed,
        "device": str(device),
        "datasets": datasets,
        "data": {
            "name": "MNIST",
            "split": "train",
            "data_dir": str(Path(args.data_dir).resolve()),
            "data_limit": args.data_limit,
            "image_shape": list(IMAGE_SHAPE),
            "normalization": "[-1, 1], zero-padded from 28x28 to 32x32",
        },
        "training": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "optimizer": "AdamW",
            "weight_decay": 1e-4,
            "loss": "MSE(predicted_noise, sampled_noise)",
            "checkpoint_every_optimizer_steps": args.checkpoint_every,
            "log_every_optimizer_steps": args.log_every,
            "preview_every_optimizer_steps": args.preview_every,
            "preview_grid": args.preview_grid,
            "preview_sampling_steps": args.preview_steps,
            "preview_seed": args.preview_seed,
            "conditional": args.conditional,
            "label_dropout": args.label_dropout,
            "num_workers": args.num_workers,
        },
        "model": {
            "name": "UNet",
            "base_channels": 32,
            "time_embedding_dim": 128,
            "downsamples": 2,
            "low_resolution_attention": True,
            "num_classes": 10 if args.conditional else 0,
            "class_embedding_dim": args.class_embedding_dim,
            "null_class_index": 10 if args.conditional else None,
            "initialized_from": (
                str(args.init_from.resolve())
                if args.init_from is not None
                else None
            ),
            "trainable_parameters": parameter_count,
            "parameter_limit": MAX_TRAINABLE_PARAMETERS,
        },
        "diffusion": {
            "schedule": "linear",
            "num_timesteps": 1000,
            "beta_start": 1e-4,
            "beta_end": 0.02,
        },
        "environment": {
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "torch_num_threads": torch.get_num_threads(),
            "processor": platform.processor(),
            "git": collect_git_state(),
        },
    }


def main() -> None:
    args = parse_args()
    validate_args(args)
    set_random_seed(args.seed)
    device = select_device(args.device)

    save_dir = args.save_dir.expanduser().resolve()
    checkpoint_dir = save_dir / "checkpoints"
    log_dir = save_dir / "logs"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    latest_path = checkpoint_dir / "latest.pt"
    best_path = checkpoint_dir / "best.pt"
    metrics_path = log_dir / "train_metrics.csv"
    preview_metrics_path = log_dir / "preview_metrics.jsonl"
    preview_dir = save_dir / "samples" / "previews"
    config_path = log_dir / "train_config.json"
    loss_curve_path = log_dir / "loss_curve.png"

    dataset, train_loader = build_training_dataset(args, device)
    model = UNet(
        num_classes=10 if args.conditional else 0,
        class_embedding_dim=args.class_embedding_dim,
    ).to(device)
    if args.init_from is not None:
        if not args.conditional:
            raise ValueError("--init-from is only supported with --conditional")
        initialize_model_from_checkpoint(model, args.init_from)
    schedule = DiffusionSchedule().to(device)
    parameter_count = validate_parameter_budget(model)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=1e-4,
    )
    config = build_run_config(args, device, len(dataset), parameter_count)

    global_step = 0
    samples_seen = 0
    best_loss = math.inf
    start_epoch = 0
    if args.resume is not None:
        payload = load_checkpoint(
            args.resume,
            model=model,
            optimizer=optimizer,
            schedule=schedule,
            map_location=device,
        )
        global_step = int(payload["global_step"])
        samples_seen = int(payload["samples_seen"])
        best_loss = float(payload["best_loss"])
        start_epoch = int(payload["resume_epoch"])
        config["resume"] = {
            "checkpoint": str(Path(args.resume).resolve()),
            "resume_epoch": start_epoch,
            "previous_global_step": global_step,
        }

    config_path.write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    if args.resume is None:
        write_csv_header(metrics_path)
        preview_metrics_path.parent.mkdir(parents=True, exist_ok=True)
        preview_metrics_path.write_text("", encoding="utf-8")
    elif not metrics_path.exists():
        write_csv_header(metrics_path)

    print(f"device={device}")
    print(f"samples={len(dataset)} batches_per_epoch={len(train_loader)}")
    print(f"trainable_parameters={parameter_count:,}")
    print(f"start_epoch={start_epoch + 1 if start_epoch < args.epochs else args.epochs}")
    print(f"checkpoint_dir={checkpoint_dir}")
    print(f"log_dir={log_dir}")

    run_started = time.perf_counter()
    current_epoch = start_epoch
    try:
        for epoch in range(start_epoch, args.epochs):
            current_epoch = epoch
            train_loader.generator.manual_seed(args.seed + epoch)
            print(f"epoch {epoch + 1}/{args.epochs}")

            for batch_index, (images, batch_labels) in enumerate(train_loader):
                batch_started = time.perf_counter()
                step = train_step(
                    model,
                    schedule,
                    optimizer,
                    images,
                    class_labels=(
                        batch_labels if args.conditional else None
                    ),
                    label_dropout=args.label_dropout,
                )
                batch_seconds = time.perf_counter() - batch_started
                global_step += 1
                samples_seen += images.shape[0]
                loss_value = float(step.loss.item())

                is_last_batch = batch_index + 1 == len(train_loader)
                should_log = (
                    global_step % args.log_every == 0
                    or is_last_batch
                )
                if should_log:
                    record = {
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                        "epoch": epoch + 1,
                        "batch": batch_index + 1,
                        "global_step": global_step,
                        "samples_seen": samples_seen,
                        "loss": loss_value,
                        "learning_rate": optimizer.param_groups[0]["lr"],
                        "batch_seconds": batch_seconds,
                        "elapsed_seconds": time.perf_counter() - run_started,
                    }
                    append_metric(metrics_path, record)
                    print(
                        f"step={global_step} epoch={epoch + 1} "
                        f"batch={batch_index + 1}/{len(train_loader)} "
                        f"loss={loss_value:.6f} "
                        f"batch_seconds={batch_seconds:.4f}"
                    )
                    if loss_value < best_loss:
                        best_loss = loss_value
                        save_checkpoint(
                            best_path,
                            model=model,
                            optimizer=optimizer,
                            schedule=schedule,
                            config=config,
                            epoch=epoch,
                            resume_epoch=epoch,
                            global_step=global_step,
                            samples_seen=samples_seen,
                            best_loss=best_loss,
                        )

                if global_step % args.checkpoint_every == 0:
                    save_checkpoint(
                        latest_path,
                        model=model,
                        optimizer=optimizer,
                        schedule=schedule,
                        config=config,
                        epoch=epoch,
                        resume_epoch=epoch,
                        global_step=global_step,
                        samples_seen=samples_seen,
                        best_loss=best_loss,
                    )

                is_final_step = is_last_batch and epoch == args.epochs - 1
                should_preview = (
                    args.preview_every > 0
                    and (
                        global_step % args.preview_every == 0
                        or is_final_step
                    )
                )
                if should_preview:
                    preview_path, preview_seconds = save_training_preview(
                        model=model,
                        schedule=schedule,
                        device=device,
                        preview_dir=preview_dir,
                        metrics_path=preview_metrics_path,
                        global_step=global_step,
                        loss=loss_value,
                        grid_size=args.preview_grid,
                        sampling_steps=args.preview_steps,
                        seed=args.preview_seed,
                        class_labels=(
                            (
                                torch.arange(
                                    args.preview_grid**2,
                                    device=device,
                                )
                                % model.num_classes
                            )
                            if model.num_classes > 0
                            else None
                        ),
                    )
                    save_checkpoint(
                        checkpoint_dir / f"step_{global_step:06d}.pt",
                        model=model,
                        optimizer=optimizer,
                        schedule=schedule,
                        config=config,
                        epoch=epoch,
                        resume_epoch=epoch,
                        global_step=global_step,
                        samples_seen=samples_seen,
                        best_loss=best_loss,
                    )
                    print(
                        f"preview step={global_step} "
                        f"sampling_seconds={preview_seconds:.4f} "
                        f"image={preview_path}"
                    )

            save_checkpoint(
                latest_path,
                model=model,
                optimizer=optimizer,
                schedule=schedule,
                config=config,
                epoch=epoch,
                resume_epoch=epoch + 1,
                global_step=global_step,
                samples_seen=samples_seen,
                best_loss=best_loss,
            )
    except KeyboardInterrupt:
        save_checkpoint(
            latest_path,
            model=model,
            optimizer=optimizer,
            schedule=schedule,
            config=config,
            epoch=current_epoch,
            resume_epoch=current_epoch,
            global_step=global_step,
            samples_seen=samples_seen,
            best_loss=best_loss,
        )
        plot_loss_curve(metrics_path, loss_curve_path)
        print(f"Interrupted. Resume from {latest_path}", file=sys.stderr)
        raise

    save_checkpoint(
        latest_path,
        model=model,
        optimizer=optimizer,
        schedule=schedule,
        config=config,
        epoch=max(args.epochs - 1, 0),
        resume_epoch=args.epochs,
        global_step=global_step,
        samples_seen=samples_seen,
        best_loss=best_loss,
    )
    curve = plot_loss_curve(metrics_path, loss_curve_path)
    print(f"latest_checkpoint={latest_path}")
    print(f"best_checkpoint={best_path if best_path.exists() else 'not created'}")
    print(f"metrics_csv={metrics_path}")
    print(f"loss_curve={curve}")
    print(f"elapsed_seconds={time.perf_counter() - run_started:.3f}")


if __name__ == "__main__":
    main()
