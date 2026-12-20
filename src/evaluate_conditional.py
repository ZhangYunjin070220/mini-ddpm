"""Batch DDIM sampling for class-conditional MNIST evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from src.diffusion import DiffusionSchedule
from src.sample import ddim_sample, load_model_checkpoint, make_sampling_timesteps
from src.unet import count_trainable_parameters


CLASS_COUNT = 10
IMAGE_SHAPE = (1, 32, 32)


@dataclass
class ConditionalSampleSet:
    """All unfiltered samples generated for one DDIM step count."""

    steps: int
    samples: Tensor
    labels: Tensor
    initial_noise_sha256: str
    elapsed_seconds: float
    schedule_first: int
    schedule_last: int
    transition_count: int


def build_balanced_labels(samples_per_class: int) -> Tensor:
    """Return a fixed interleaved 0..9 label order with equal class counts."""
    if (
        isinstance(samples_per_class, bool)
        or not isinstance(samples_per_class, int)
        or samples_per_class <= 0
    ):
        raise ValueError("samples_per_class must be a positive integer")
    return torch.arange(CLASS_COUNT, dtype=torch.long).repeat(samples_per_class)


def validate_requested_labels(
    labels: Tensor,
    *,
    class_count: int = CLASS_COUNT,
) -> None:
    """Validate public evaluation labels; internal null labels are not allowed."""
    if not isinstance(labels, Tensor):
        raise TypeError("labels must be a torch.Tensor")
    if labels.ndim != 1:
        raise ValueError("labels must have shape [N]")
    if labels.dtype not in {
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
    }:
        raise TypeError("labels must use an integer dtype")
    if torch.any(labels < 0).item() or torch.any(labels >= class_count).item():
        raise ValueError(f"labels must be in [0, {class_count - 1}]")


def validate_conditional_model(model: nn.Module) -> None:
    if not hasattr(model, "num_classes") or model.num_classes != CLASS_COUNT:
        raise ValueError(
            "conditional-checkpoint must contain a 10-class conditional model"
        )


def state_dict_sha256(model: nn.Module) -> str:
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


def _initial_noise_sha256(noise: Tensor) -> str:
    return hashlib.sha256(
        noise.detach().cpu().contiguous().numpy().tobytes()
    ).hexdigest()


def generate_conditional_sets(
    model: nn.Module,
    schedule: DiffusionSchedule,
    *,
    samples_per_class: int,
    batch_size: int,
    step_counts: list[int],
    eta: float,
    seed: int,
    device: torch.device,
    cpu_threads: int = 16,
) -> tuple[Tensor, list[ConditionalSampleSet]]:
    """Generate equal samples for every requested step count.

    The model, labels, full initial-noise tensor, batch size, thread count and
    eta are shared across all step counts. Target labels are supplied to the
    conditional model but are not used to filter samples.
    """
    validate_conditional_model(model)
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if not 0.0 <= eta <= 1.0:
        raise ValueError("eta must be in [0, 1]")
    if cpu_threads <= 0:
        raise ValueError("cpu_threads must be positive")
    if not step_counts:
        raise ValueError("at least one step count is required")
    if len(set(step_counts)) != len(step_counts):
        raise ValueError("step_counts must not contain duplicates")
    if any(steps <= 0 or steps > schedule.num_timesteps for steps in step_counts):
        raise ValueError(
            f"all step counts must be in [1, {schedule.num_timesteps}]"
        )

    labels_cpu = build_balanced_labels(samples_per_class)
    validate_requested_labels(labels_cpu)
    total_samples = labels_cpu.numel()
    torch.set_num_threads(cpu_threads)
    model.to(device)
    model.eval()
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    initial_noise = torch.randn(
        (total_samples, *IMAGE_SHAPE),
        generator=generator,
        device=device,
        dtype=torch.float32,
    )
    noise_digest = _initial_noise_sha256(initial_noise)
    results: list[ConditionalSampleSet] = []

    with torch.inference_mode():
        for steps in step_counts:
            timesteps = make_sampling_timesteps(
                steps,
                schedule.num_timesteps,
            )
            parts = []
            elapsed = 0.0
            transition_count = 0
            for start in range(0, total_samples, batch_size):
                end = min(start + batch_size, total_samples)
                chunk_labels = labels_cpu[start:end].to(device)
                result = ddim_sample(
                    model,
                    schedule,
                    batch_size=end - start,
                    num_steps=steps,
                    eta=eta,
                    seed=seed + start,
                    device=device,
                    initial_noise=initial_noise[start:end],
                    class_labels=chunk_labels,
                )
                parts.append(result.samples.detach().cpu())
                elapsed += result.elapsed_seconds
                transition_count = int(result.timesteps.numel() - 1)

            results.append(
                ConditionalSampleSet(
                    steps=steps,
                    samples=torch.cat(parts, dim=0),
                    labels=labels_cpu,
                    initial_noise_sha256=noise_digest,
                    elapsed_seconds=elapsed,
                    schedule_first=int(timesteps[0]),
                    schedule_last=int(timesteps[-1]),
                    transition_count=transition_count,
                )
            )

    return initial_noise.detach().cpu(), results


def save_first_batch_grid(
    samples: Tensor,
    labels: Tensor,
    *,
    batch_size: int,
    steps: int,
    output_path: Path,
) -> tuple[Path, int]:
    """Plot the first batch only, grouped by requested class without filtering."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    first_count = min(batch_size, samples.shape[0])
    first_samples = samples[:first_count]
    first_labels = labels[:first_count]
    samples_per_class = max(
        1,
        min(
            (first_labels == class_index).sum().item()
            for class_index in range(CLASS_COUNT)
        ),
    )
    columns = min(10, samples_per_class)
    figure, axes = plt.subplots(
        CLASS_COUNT,
        columns,
        figsize=(columns * 1.25, CLASS_COUNT * 1.25),
        squeeze=False,
    )
    for class_index in range(CLASS_COUNT):
        positions = torch.where(first_labels == class_index)[0][:columns]
        for column in range(columns):
            axis = axes[class_index, column]
            if column < positions.numel():
                axis.imshow(
                    first_samples[positions[column], 0].numpy(),
                    cmap="gray",
                    vmin=-1.0,
                    vmax=1.0,
                )
            axis.axis("off")
        axes[class_index, 0].set_ylabel(str(class_index), rotation=0)
        axes[class_index, 0].text(
            -0.12,
            0.5,
            str(class_index),
            transform=axes[class_index, 0].transAxes,
            ha="right",
            va="center",
            fontsize=10,
        )
    figure.suptitle(
        f"First batch, no filtering | DDIM {steps} steps | seed fixed",
        fontsize=12,
    )
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return output_path, columns


def save_sample_archive(
    sample_set: ConditionalSampleSet,
    *,
    seed: int,
    eta: float,
    output_path: Path,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        images=sample_set.samples.numpy(),
        requested_labels=sample_set.labels.numpy(),
        sample_order=np.arange(sample_set.samples.shape[0], dtype=np.int64),
        seed=np.asarray(seed, dtype=np.int64),
        steps=np.asarray(sample_set.steps, dtype=np.int64),
        eta=np.asarray(eta, dtype=np.float32),
        preprocessing=np.asarray(
            "float32, single channel, 32x32, range [-1,1], zero-padded MNIST"
        ),
    )
    return output_path


def save_step_metadata(
    output_dir: Path,
    metadata: dict[str, Any],
    step_record: dict[str, Any],
) -> Path:
    """Write a self-contained metadata sidecar for one DDIM step count."""
    step_payload = {
        key: value
        for key, value in metadata.items()
        if key not in {"steps", "step_metadata_files"}
    }
    step_payload["step_result"] = step_record
    path = output_dir / (
        f"conditional_evaluation_steps_{int(step_record['steps']):03d}.json"
    )
    path.write_text(
        json.dumps(step_payload, indent=2) + "\n",
        encoding="utf-8",
    )
    return path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conditional-checkpoint", type=Path, required=True)
    parser.add_argument("--samples-per-class", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--steps", type=int, nargs="+", default=[10, 20, 50, 200])
    parser.add_argument("--eta", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=321)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/conditional_eval"),
    )
    parser.add_argument("--cpu-threads", type=int, default=16)
    return parser.parse_args()


def select_device(requested: str) -> torch.device:
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested, but CUDA is unavailable")
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def main() -> None:
    args = parse_args()
    checkpoint = args.conditional_checkpoint.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    device = select_device(args.device)

    checkpoint_sha_before = file_sha256(checkpoint)
    model, checkpoint_config = load_model_checkpoint(checkpoint, device)
    validate_conditional_model(model)
    model.eval()
    requires_grad_state = {
        name: parameter.requires_grad
        for name, parameter in model.named_parameters()
    }
    parameter_count = count_trainable_parameters(model)
    weights_sha_before = state_dict_sha256(model)
    schedule = DiffusionSchedule(
        num_timesteps=model.num_timesteps
    ).to(device)

    run_started = time.perf_counter()
    initial_noise, results = generate_conditional_sets(
        model,
        schedule,
        samples_per_class=args.samples_per_class,
        batch_size=args.batch_size,
        step_counts=args.steps,
        eta=args.eta,
        seed=args.seed,
        device=device,
        cpu_threads=args.cpu_threads,
    )
    checkpoint_sha_after = file_sha256(checkpoint)
    weights_sha_after = state_dict_sha256(model)

    run_timestamp = datetime.now(timezone.utc).isoformat()
    step_records = []
    for result in results:
        archive_path = save_sample_archive(
            result,
            seed=args.seed,
            eta=args.eta,
            output_path=output_dir
            / f"conditional_samples_steps_{result.steps:03d}.npz",
        )
        expected_grid_columns = max(
            1,
            min(10, args.samples_per_class, args.batch_size // CLASS_COUNT),
        )
        grid_path, grid_columns = save_first_batch_grid(
            result.samples,
            result.labels,
            batch_size=args.batch_size,
            steps=result.steps,
            output_path=output_dir
            / f"first_batch_steps_{result.steps:03d}_"
            f"10x{expected_grid_columns}.png",
        )
        step_records.append(
            {
                "steps": result.steps,
                "sample_count": result.samples.shape[0],
                "samples_per_class": args.samples_per_class,
                "requested_labels": result.labels.tolist(),
                "sample_order": list(range(result.samples.shape[0])),
                "sampling_seconds": result.elapsed_seconds,
                "schedule_first": result.schedule_first,
                "schedule_last": result.schedule_last,
                "transition_count": result.transition_count,
                "initial_noise_sha256": result.initial_noise_sha256,
                "archive": str(archive_path),
                "archive_sha256": file_sha256(archive_path),
                "first_batch_grid": str(grid_path),
                "first_batch_grid_columns": grid_columns,
            }
        )

    checkpoint_payload = torch.load(
        checkpoint,
        map_location="cpu",
        weights_only=False,
    )
    metadata = {
        "created_at_utc": run_timestamp,
        "conditional_checkpoint": str(checkpoint),
        "checkpoint_step": checkpoint_payload.get("global_step"),
        "checkpoint_config": checkpoint_config,
        "checkpoint_sha256_before": checkpoint_sha_before,
        "checkpoint_sha256_after": checkpoint_sha_after,
        "weights_sha256_before": weights_sha_before,
        "weights_sha256_after": weights_sha_after,
        "weights_unchanged": (
            checkpoint_sha_before == checkpoint_sha_after
            and weights_sha_before == weights_sha_after
        ),
        "model_in_eval_mode": not model.training,
        "grad_enabled_during_sampling": False,
        "parameter_count": parameter_count,
        "parameter_requires_grad": requires_grad_state,
        "samples_per_class": args.samples_per_class,
        "total_samples_per_step": args.samples_per_class * CLASS_COUNT,
        "batch_size": args.batch_size,
        "eta": args.eta,
        "seed": args.seed,
        "device": str(device),
        "cpu_threads": torch.get_num_threads(),
        "label_order": "0..9 repeated cyclically",
        "initial_noise_sha256": _initial_noise_sha256(initial_noise),
        "preprocessing": "float32, 1x32x32, zero-padded MNIST, range [-1,1]",
        "timing_scope": "sum of DDIM reverse loops over batches; excludes model loading, saving, and plotting",
        "validation_or_filtering": "none; requested classes and original sample order retained",
        "steps": step_records,
        "total_wall_seconds": time.perf_counter() - run_started,
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
    }
    metadata["step_metadata_files"] = [
        str(
            save_step_metadata(
                output_dir,
                metadata,
                record,
            ).resolve()
        )
        for record in step_records
    ]
    metadata_path = output_dir / "conditional_evaluation.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"metadata={metadata_path}")
    for record in step_records:
        print(
            f"steps={record['steps']} samples={record['sample_count']} "
            f"seconds={record['sampling_seconds']:.6f} "
            f"archive={record['archive']}"
        )
    print(f"weights_unchanged={metadata['weights_unchanged']}")


if __name__ == "__main__":
    main()
