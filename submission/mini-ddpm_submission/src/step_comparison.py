"""Compare standard and spaced reverse sampling at 1000, 200, and 50 steps."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.diffusion import DiffusionSchedule
from src.sample import (
    ancestral_sample,
    load_model_checkpoint,
    sample_statistics,
    save_sample_grid,
    spaced_sample,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT
        / "artifacts"
        / "formal_cpu_b32_16ep"
        / "checkpoints"
        / "best.pt",
    )
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--grid", type=int, default=8)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    return parser.parse_args()


def make_montage(samples: torch.Tensor, grid_size: int) -> np.ndarray:
    """Place one 8x8 sample batch in a padded grayscale montage."""
    pixels = samples[:, 0].detach().cpu().numpy()
    rows = []
    for row_index in range(grid_size):
        row = []
        for column_index in range(grid_size):
            index = row_index * grid_size + column_index
            row.append(np.pad(pixels[index], 1, constant_values=1.0))
        rows.append(np.concatenate(row, axis=1))
    return np.concatenate(rows, axis=0)


def save_combined_figure(results: dict[int, dict], output_path: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 3, figsize=(18, 6.6))
    for axis, (steps, result) in zip(axes, results.items()):
        axis.imshow(
            make_montage(result["samples"], 8),
            cmap="gray",
            vmin=-1.0,
            vmax=1.0,
        )
        method = "ancestral" if steps == 1000 else "spaced posterior"
        axis.set_title(
            f"steps={steps} ({method})\n"
            f"sampling={result['sampling_seconds']:.3f} s",
            fontsize=11,
        )
        axis.axis("off")
    figure.suptitle(
        "DDPM sampling comparison | best checkpoint | seed=123",
        fontsize=14,
        y=0.98,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.88))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return output_path


def main() -> None:
    args = parse_args()
    if args.grid <= 0:
        raise ValueError("--grid must be positive")
    if args.threads <= 0:
        raise ValueError("--threads must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    checkpoint = args.checkpoint.expanduser().resolve()
    checkpoint_payload = torch.load(
        checkpoint,
        map_location="cpu",
        weights_only=False,
    )
    model, _ = load_model_checkpoint(checkpoint, device)
    schedule = DiffusionSchedule(
        num_timesteps=model.num_timesteps
    ).to(device)
    batch_size = args.grid * args.grid
    generator = torch.Generator(device=device)
    generator.manual_seed(args.seed)
    initial_noise = torch.randn(
        (batch_size, 1, 32, 32),
        generator=generator,
        device=device,
        dtype=torch.float32,
    )
    noise_digest = hashlib.sha256(
        initial_noise.detach().cpu().numpy().tobytes()
    ).hexdigest()

    run_timestamp = datetime.now(timezone.utc).isoformat()
    results: dict[int, dict] = {}
    for steps in (1000, 200, 50):
        if steps == 1000:
            sampling_result = ancestral_sample(
                model,
                schedule,
                batch_size=batch_size,
                seed=args.seed,
                device=device,
                initial_noise=initial_noise,
            )
            method = "standard_ddpm_ancestral"
        else:
            sampling_result = spaced_sample(
                model,
                schedule,
                batch_size=batch_size,
                num_steps=steps,
                seed=args.seed,
                device=device,
                initial_noise=initial_noise,
            )
            method = "generalized_random_posterior"

        output_path = (
            PROJECT_ROOT / "artifacts" / "samples" / f"sample_steps_{steps}.png"
        )
        save_sample_grid(
            sampling_result.samples,
            grid_size=args.grid,
            steps=steps,
            elapsed_seconds=sampling_result.elapsed_seconds,
            seed=args.seed,
            output_path=output_path,
            label=f"BEST CHECKPOINT | {method}",
        )
        with Image.open(output_path) as image:
            image_pixels = list(image.size)
        results[steps] = {
            "steps": steps,
            "method": method,
            "sampling_seconds": sampling_result.elapsed_seconds,
            "samples": sampling_result.samples.detach().cpu(),
            "grid_size": [args.grid, args.grid],
            "image_pixels": image_pixels,
            "schedule_first": int(sampling_result.timesteps[0]),
            "schedule_last": int(sampling_result.timesteps[-1]),
            "sampling_transitions": int(sampling_result.timesteps.numel() - 1),
            "image": str(output_path.resolve()),
            "statistics": sample_statistics(sampling_result.samples),
        }
        print(
            f"steps={steps} method={method} "
            f"seconds={sampling_result.elapsed_seconds:.6f} "
            f"image={output_path}"
        )

    rerun = spaced_sample(
        model,
        schedule,
        batch_size=batch_size,
        num_steps=200,
        seed=args.seed,
        device=device,
        initial_noise=initial_noise,
    )
    rerun_difference = (rerun.samples - results[200]["samples"]).abs()
    reproducibility = {
        "steps": 200,
        "same_initial_noise": True,
        "torch_equal": torch.equal(rerun.samples, results[200]["samples"]),
        "max_abs_difference": rerun_difference.max().item(),
        "mean_abs_difference": rerun_difference.mean().item(),
        "rerun_sampling_seconds": rerun.elapsed_seconds,
    }

    combined_path = PROJECT_ROOT / "report" / "step_comparison.png"
    save_combined_figure(results, combined_path)
    json_results = {}
    for steps, result in results.items():
        json_results[str(steps)] = {
            key: value
            for key, value in result.items()
            if key != "samples"
        }

    payload = {
        "run_timestamp_utc": run_timestamp,
        "checkpoint": str(checkpoint),
        "checkpoint_step": checkpoint_payload.get("global_step"),
        "seed": args.seed,
        "initial_noise_sha256": noise_digest,
        "same_initial_noise_across_steps": True,
        "batch_size": batch_size,
        "grid_size": [args.grid, args.grid],
        "raw_sample_shape": [batch_size, 1, 32, 32],
        "device": str(device),
        "cpu_threads": torch.get_num_threads(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "processor": platform.processor(),
        "timing_scope": "reverse sampling loop only; excludes model loading, image saving, and montage rendering",
        "interpolation": "not_applicable_to_pixel_diffusion",
        "results": json_results,
        "reproducibility": reproducibility,
        "combined_figure": str(combined_path.resolve()),
    }
    json_path = (
        PROJECT_ROOT / "artifacts" / "logs" / "step_comparison.json"
    )
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"combined_figure={combined_path}")
    print(f"comparison_json={json_path}")
    print(
        f"reproducibility_200_torch_equal="
        f"{reproducibility['torch_equal']} "
        f"max_abs_diff={reproducibility['max_abs_difference']:.8g}"
    )


if __name__ == "__main__":
    main()
