"""Compare fixed-step DDPM, generalized random sampling, and DDIM."""

from __future__ import annotations

import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from src.diffusion import DiffusionSchedule
from src.sample import (
    ancestral_sample,
    ddim_sample,
    load_model_checkpoint,
    sample_statistics,
    save_sample_grid,
    spaced_sample,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def make_montage(samples: torch.Tensor, grid_size: int) -> np.ndarray:
    pixels = samples[:, 0].detach().cpu().numpy()
    rows = []
    for row_index in range(grid_size):
        items = []
        for column_index in range(grid_size):
            index = row_index * grid_size + column_index
            items.append(np.pad(pixels[index], 1, constant_values=1.0))
        rows.append(np.concatenate(items, axis=1))
    return np.concatenate(rows, axis=0)


def save_comparison_figure(results: dict[str, dict], output_path: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 3, figsize=(18, 12.5))
    for axis, (key, result) in zip(axes.flat, results.items()):
        axis.imshow(
            make_montage(result["samples"], 8),
            cmap="gray",
            vmin=-1.0,
            vmax=1.0,
        )
        axis.set_title(
            f"{result['display_name']}\n"
            f"sampling={result['sampling_seconds']:.3f} s"
        )
        axis.axis("off")
    figure.suptitle(
        "DDPM vs DDIM | same best checkpoint, seed and initial noise",
        fontsize=15,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=170, bbox_inches="tight")
    plt.close(figure)
    return output_path


def main() -> None:
    checkpoint = (
        PROJECT_ROOT
        / "artifacts"
        / "formal_cpu_b32_16ep"
        / "checkpoints"
        / "best.pt"
    ).resolve()
    output_dir = PROJECT_ROOT / "artifacts" / "ddim_comparison"
    output_dir.mkdir(parents=True, exist_ok=True)
    seed = 123
    batch_size = 64
    grid_size = 8
    threads = 16
    device = torch.device("cpu")
    torch.set_num_threads(threads)

    checkpoint_payload = torch.load(
        checkpoint,
        map_location="cpu",
        weights_only=False,
    )
    model, _ = load_model_checkpoint(checkpoint, device)
    schedule = DiffusionSchedule(
        num_timesteps=model.num_timesteps
    ).to(device)
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    initial_noise = torch.randn(
        (batch_size, 1, 32, 32),
        generator=generator,
        device=device,
        dtype=torch.float32,
    )
    noise_digest = hashlib.sha256(
        initial_noise.cpu().numpy().tobytes()
    ).hexdigest()

    run_timestamp = datetime.now(timezone.utc).isoformat()
    experiments = [
        ("ddpm_1000", "DDPM 1000-step ancestral", "ddpm", 1000, None),
        ("random_200", "DDPM 200-step random", "random", 200, None),
        ("random_50", "DDPM 50-step random", "random", 50, None),
        ("ddim_50", "DDIM 50-step eta=0", "ddim", 50, 0.0),
        ("ddim_20", "DDIM 20-step eta=0", "ddim", 20, 0.0),
        ("ddim_10", "DDIM 10-step eta=0", "ddim", 10, 0.0),
    ]
    results = {}
    for name, display_name, method, steps, eta in experiments:
        if method == "ddpm":
            sampling_result = ancestral_sample(
                model,
                schedule,
                batch_size=batch_size,
                seed=seed,
                device=device,
                initial_noise=initial_noise,
            )
        elif method == "random":
            sampling_result = spaced_sample(
                model,
                schedule,
                batch_size=batch_size,
                num_steps=steps,
                seed=seed,
                device=device,
                initial_noise=initial_noise,
            )
        else:
            sampling_result = ddim_sample(
                model,
                schedule,
                batch_size=batch_size,
                num_steps=steps,
                eta=eta,
                seed=seed,
                device=device,
                initial_noise=initial_noise,
            )

        output_path = output_dir / f"{name}.png"
        save_sample_grid(
            sampling_result.samples,
            grid_size=grid_size,
            steps=steps,
            elapsed_seconds=sampling_result.elapsed_seconds,
            seed=seed,
            output_path=output_path,
            label=display_name,
            method_name="DDIM" if method == "ddim" else "DDPM",
        )
        results[name] = {
            "display_name": display_name,
            "method": method,
            "steps": steps,
            "eta": eta,
            "sampling_seconds": sampling_result.elapsed_seconds,
            "sampling_transitions": int(sampling_result.timesteps.numel() - 1),
            "schedule_first": int(sampling_result.timesteps[0]),
            "schedule_last": int(sampling_result.timesteps[-1]),
            "image": str(output_path.resolve()),
            "statistics": sample_statistics(sampling_result.samples),
            "samples": sampling_result.samples.detach().cpu(),
        }
        print(
            f"{name}: seconds={sampling_result.elapsed_seconds:.6f} "
            f"image={output_path}"
        )

    # Verify that the eta=0 DDIM path has no hidden sampling randomness.
    ddim_repeat = ddim_sample(
        model,
        schedule,
        batch_size=batch_size,
        num_steps=20,
        eta=0.0,
        seed=seed,
        device=device,
        initial_noise=initial_noise,
    )
    repeat_difference = (
        ddim_repeat.samples - results["ddim_20"]["samples"]
    ).abs()
    reproducibility = {
        "method": "DDIM",
        "steps": 20,
        "eta": 0.0,
        "torch_equal": torch.equal(
            ddim_repeat.samples,
            results["ddim_20"]["samples"],
        ),
        "max_abs_difference": repeat_difference.max().item(),
        "mean_abs_difference": repeat_difference.mean().item(),
    }

    montage_path = PROJECT_ROOT / "report" / "ddim_step_comparison.png"
    save_comparison_figure(results, montage_path)
    serializable_results = {
        name: {
            key: value
            for key, value in result.items()
            if key != "samples"
        }
        for name, result in results.items()
    }
    payload = {
        "run_timestamp_utc": run_timestamp,
        "checkpoint": str(checkpoint),
        "checkpoint_step": checkpoint_payload.get("global_step"),
        "seed": seed,
        "initial_noise_sha256": noise_digest,
        "same_initial_noise_across_experiments": True,
        "batch_size": batch_size,
        "grid_size": [grid_size, grid_size],
        "raw_sample_shape": [batch_size, 1, 32, 32],
        "device": str(device),
        "cpu_threads": torch.get_num_threads(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "processor": platform.processor(),
        "timing_scope": "reverse sampling loop only",
        "results": serializable_results,
        "ddim_reproducibility": reproducibility,
        "combined_figure": str(montage_path.resolve()),
    }
    json_path = output_dir / "comparison.json"
    json_path.write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"combined_figure={montage_path}")
    print(f"comparison_json={json_path}")
    print(
        f"ddim_reproducibility_torch_equal="
        f"{reproducibility['torch_equal']} "
        f"max_abs_diff={reproducibility['max_abs_difference']:.8g}"
    )


if __name__ == "__main__":
    main()
