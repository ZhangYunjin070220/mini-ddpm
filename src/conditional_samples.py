"""Generate class-specific MNIST samples and an unconditional comparison."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from src.diffusion import DiffusionSchedule
from src.sample import ddim_sample, load_model_checkpoint, sample_statistics


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def build_class_montage(samples: torch.Tensor, samples_per_class: int) -> np.ndarray:
    """Stack ten labeled classes vertically in one grayscale image."""
    pixels = samples[:, 0].detach().cpu().numpy()
    rows = []
    for class_index in range(10):
        start = class_index * samples_per_class
        items = [
            np.pad(pixels[index], 1, constant_values=1.0)
            for index in range(start, start + samples_per_class)
        ]
        rows.append(np.concatenate(items, axis=1))
    return np.concatenate(rows, axis=0)


def save_grid(
    samples: torch.Tensor,
    samples_per_class: int,
    output_path: Path,
    title: str,
    show_class_labels: bool = True,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(7, 10))
    axis.imshow(
        build_class_montage(samples, samples_per_class),
        cmap="gray",
        vmin=-1.0,
        vmax=1.0,
    )
    if show_class_labels:
        axis.set_yticks(
            [
                row * 34 + 17
                for row in range(10)
            ]
        )
        axis.set_yticklabels([str(label) for label in range(10)])
        axis.set_ylabel("Requested class")
    else:
        axis.set_yticks([])
    axis.set_xticks([])
    axis.set_title(title, fontsize=11)
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def save_side_by_side(
    conditional_samples: torch.Tensor,
    unconditional_samples: torch.Tensor,
    samples_per_class: int,
    output_path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(14, 10))
    axes[0].imshow(
        build_class_montage(conditional_samples, samples_per_class),
        cmap="gray",
        vmin=-1.0,
        vmax=1.0,
    )
    axes[0].set_title("Conditional: requested class")
    axes[1].imshow(
        build_class_montage(unconditional_samples, samples_per_class),
        cmap="gray",
        vmin=-1.0,
        vmax=1.0,
    )
    axes[1].set_title("Null class: labels ignored")
    for axis in axes:
        axis.set_xticks([])
        axis.set_yticks([])
    figure.suptitle(
        "Class-conditional vs unconditional DDIM | same initial noise",
        fontsize=14,
    )
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=170, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    output_dir = PROJECT_ROOT / "artifacts" / "conditional_cpu_b32_8ep"
    conditional_checkpoint = output_dir / "checkpoints" / "best.pt"
    seed = 321
    samples_per_class = 8
    batch_size = 10 * samples_per_class
    device = torch.device("cpu")
    torch.set_num_threads(16)

    conditional_model, checkpoint_config = load_model_checkpoint(
        conditional_checkpoint,
        device,
    )
    if conditional_model.num_classes != 10:
        raise RuntimeError("checkpoint is not a 10-class MNIST model")
    schedule = DiffusionSchedule(
        num_timesteps=conditional_model.num_timesteps
    ).to(device)
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    initial_noise = torch.randn(
        (batch_size, 1, 32, 32),
        generator=generator,
        device=device,
        dtype=torch.float32,
    )
    labels = torch.arange(10, device=device).repeat_interleave(
        samples_per_class
    )

    conditional_result = ddim_sample(
        conditional_model,
        schedule,
        batch_size=batch_size,
        num_steps=50,
        eta=0.0,
        seed=seed,
        device=device,
        initial_noise=initial_noise,
        class_labels=labels,
    )
    unconditional_result = ddim_sample(
        conditional_model,
        schedule,
        batch_size=batch_size,
        num_steps=50,
        eta=0.0,
        seed=seed,
        device=device,
        initial_noise=initial_noise,
        class_labels=None,
    )

    conditional_path = output_dir / "conditional_samples_by_class.png"
    unconditional_path = output_dir / "conditional_model_unlabeled.png"
    save_grid(
        conditional_result.samples,
        samples_per_class,
        conditional_path,
        "Class-conditional DDIM samples | 50 steps | eta=0",
    )
    save_grid(
        unconditional_result.samples,
        samples_per_class,
        unconditional_path,
        "Null-class unconditional samples | same initial noise",
        show_class_labels=False,
    )
    comparison_path = PROJECT_ROOT / "report" / "conditional_vs_unconditional.png"
    save_side_by_side(
        conditional_result.samples,
        unconditional_result.samples,
        samples_per_class,
        comparison_path,
    )

    noise_digest = hashlib.sha256(
        initial_noise.cpu().numpy().tobytes()
    ).hexdigest()
    conditional_vs_unconditional_mae = (
        conditional_result.samples - unconditional_result.samples
    ).abs().mean().item()
    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(conditional_checkpoint.resolve()),
        "checkpoint_step": torch.load(
            conditional_checkpoint,
            map_location="cpu",
            weights_only=False,
        ).get("global_step"),
        "checkpoint_config": checkpoint_config,
        "seed": seed,
        "initial_noise_sha256": noise_digest,
        "samples_per_class": samples_per_class,
        "labels": labels.cpu().tolist(),
        "sampling_steps": 50,
        "ddim_eta": 0.0,
        "conditional_seconds": conditional_result.elapsed_seconds,
        "unconditional_seconds": unconditional_result.elapsed_seconds,
        "conditional_statistics": sample_statistics(
            conditional_result.samples
        ),
        "unconditional_statistics": sample_statistics(
            unconditional_result.samples
        ),
        "conditional_vs_unconditional_mean_abs_difference": (
            conditional_vs_unconditional_mae
        ),
        "conditional_image": str(conditional_path.resolve()),
        "unconditional_image": str(unconditional_path.resolve()),
        "comparison_image": str(comparison_path.resolve()),
        "classifier_free_guidance": False,
        "note": "Label dropout is enabled in training; guidance is not applied in this sampling run.",
    }
    json_path = output_dir / "conditional_samples.json"
    json_path.write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"conditional_image={conditional_path}")
    print(f"unconditional_image={unconditional_path}")
    print(f"comparison_image={comparison_path}")
    print(f"metadata={json_path}")
    print(
        f"conditional_seconds={conditional_result.elapsed_seconds:.6f} "
        f"unconditional_seconds={unconditional_result.elapsed_seconds:.6f}"
    )


if __name__ == "__main__":
    main()
