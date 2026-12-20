"""Diagnose whether the DDPM pipeline can overfit one fixed MNIST batch."""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.nn import functional as F

from src.data import DEFAULT_DATA_DIR, create_mnist_dataset
from src.diffusion import DiffusionSchedule
from src.sample import (
    load_model_checkpoint,
    save_sample_grid,
    spaced_sample,
)
from src.train import save_checkpoint, set_random_seed, train_step
from src.unet import UNet, validate_parameter_budget


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--probe-every", type=int, default=25)
    parser.add_argument("--checkpoint-step", type=int, default=500)
    parser.add_argument("--sample-steps", type=int, default=50)
    parser.add_argument("--sample-seed", type=int, default=456)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument(
        "--save-dir",
        type=Path,
        default=Path("artifacts/debug/diagnostics/overfit_16"),
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cpu",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.steps <= 0:
        raise ValueError("--steps must be positive")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    if args.learning_rate <= 0:
        raise ValueError("--learning-rate must be positive")
    if args.probe_every <= 0:
        raise ValueError("--probe-every must be positive")
    if not 0 < args.checkpoint_step <= args.steps:
        raise ValueError("--checkpoint-step must be in [1, steps]")
    if args.sample_steps <= 0:
        raise ValueError("--sample-steps must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested, but CUDA is unavailable")


def build_fixed_batch(
    data_dir: Path,
    batch_size: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    dataset = create_mnist_dataset("train", data_dir)
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=generator)[
        :batch_size
    ].tolist()
    images = torch.stack([dataset[index][0] for index in indices])
    labels = torch.tensor([int(dataset[index][1]) for index in indices])
    return images, labels, indices


def probe_loss(
    model: UNet,
    schedule: DiffusionSchedule,
    images: torch.Tensor,
    noise: torch.Tensor,
    timesteps: torch.Tensor,
) -> tuple[float, torch.Tensor]:
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            noisy_images = schedule.q_sample(images, timesteps, noise)
            predicted_noise = model(noisy_images, timesteps)
            loss = F.mse_loss(predicted_noise, noise)
            x_0_pred = (
                noisy_images
                - torch.sqrt(1.0 - schedule.alpha_bars[timesteps])[:, None, None, None]
                * predicted_noise
            ) / torch.sqrt(
                schedule.alpha_bars[timesteps]
            )[:, None, None, None]
    finally:
        model.train(was_training)
    return float(loss.item()), x_0_pred.detach().cpu()


def save_prediction_comparison(
    targets: torch.Tensor,
    predictions: torch.Tensor,
    output_path: Path,
    title: str,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(4, 8, figsize=(11, 5.8))
    for index in range(16):
        row = index // 4
        column = index % 4
        axes[row, column].imshow(
            targets[index, 0].numpy(),
            cmap="gray",
            vmin=-1,
            vmax=1,
        )
        axes[row, column + 4].imshow(
            predictions[index, 0].numpy(),
            cmap="gray",
            vmin=-1,
            vmax=1,
        )
        axes[row, column].axis("off")
        axes[row, column + 4].axis("off")
    axes[0, 0].set_title("fixed targets", fontsize=9)
    axes[0, 4].set_title("predicted x0", fontsize=9)
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(output_path, dpi=170, bbox_inches="tight")
    plt.close(figure)
    return output_path


def save_loss_plot(
    records: list[dict[str, float | int]],
    output_path: Path,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    train_records = [
        row for row in records if math.isfinite(float(row["train_loss"]))
    ]
    probe_records = [
        row for row in records if math.isfinite(float(row["probe_loss"]))
    ]
    figure, axis = plt.subplots(figsize=(8, 4.8))
    axis.plot(
        [row["step"] for row in train_records],
        [row["train_loss"] for row in train_records],
        linewidth=0.8,
        alpha=0.45,
        label="training batch MSE",
    )
    axis.plot(
        [row["step"] for row in probe_records],
        [row["probe_loss"] for row in probe_records],
        linewidth=2,
        marker=".",
        label="fixed probe MSE",
    )
    axis.set_xlabel("Optimizer step")
    axis.set_ylabel("MSE")
    axis.set_yscale("log")
    axis.grid(alpha=0.25)
    axis.legend()
    axis.set_title("Single-batch DDPM overfit diagnostic")
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=170)
    plt.close(figure)
    return output_path


def main() -> None:
    args = parse_args()
    validate_args(args)
    set_random_seed(args.seed)
    device = torch.device(args.device)
    save_dir = args.save_dir.expanduser().resolve()
    checkpoint_dir = save_dir / "checkpoints"
    save_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = save_dir / "metrics.csv"
    diagnostics_path = save_dir / "diagnostics.json"
    loss_plot_path = save_dir / "loss_probe.png"
    prediction_path = save_dir / "prediction_comparison.png"
    intermediate_checkpoint = (
        checkpoint_dir / f"overfit_step{args.checkpoint_step}.pt"
    )
    final_checkpoint = checkpoint_dir / "overfit_final.pt"
    sample_path = save_dir / f"mid_checkpoint_samples_steps{args.sample_steps}_4x4.png"

    images, labels, indices = build_fixed_batch(
        args.data_dir,
        args.batch_size,
        args.seed,
    )
    images = images.to(device)
    model = UNet().to(device)
    schedule = DiffusionSchedule().to(device)
    parameter_count = validate_parameter_budget(model)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=1e-4,
    )

    probe_noise = torch.randn_like(images)
    probe_timesteps = torch.linspace(
        0,
        schedule.num_timesteps - 1,
        steps=args.batch_size,
        device=device,
    ).round().to(torch.long)
    initial_loss, _ = probe_loss(
        model,
        schedule,
        images,
        probe_noise,
        probe_timesteps,
    )
    config = {
        "experiment": "single-batch-overfit-diagnostic",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "fixed_indices": indices,
        "labels": labels.tolist(),
        "steps": args.steps,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "device": str(device),
        "model": {
            "name": "UNet",
            "base_channels": 32,
            "time_embedding_dim": 128,
            "trainable_parameters": parameter_count,
        },
        "diffusion": {
            "num_timesteps": schedule.num_timesteps,
            "beta_start": schedule.beta_start,
            "beta_end": schedule.beta_end,
        },
        "environment": {
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
        },
    }

    fieldnames = [
        "step",
        "train_loss",
        "probe_loss",
        "elapsed_seconds",
    ]
    records: list[dict[str, float | int]] = [
        {
            "step": 0,
            "train_loss": math.nan,
            "probe_loss": initial_loss,
            "elapsed_seconds": 0.0,
        }
    ]
    run_started = time.perf_counter()
    print(
        f"fixed_batch={args.batch_size} indices={indices} "
        f"labels={labels.tolist()}"
    )
    print(
        f"input shape={tuple(images.shape)} dtype={images.dtype} "
        f"range=({images.min().item():.4f}, {images.max().item():.4f})"
    )
    print(f"initial_probe_loss={initial_loss:.6f}")

    intermediate_saved = False
    for step in range(1, args.steps + 1):
        result = train_step(model, schedule, optimizer, images)
        latest_loss = float(result.loss.item())
        current_probe = math.nan
        if step % args.probe_every == 0 or step == args.steps:
            current_probe, predictions = probe_loss(
                model,
                schedule,
                images,
                probe_noise,
                probe_timesteps,
            )
        records.append(
            {
                "step": step,
                "train_loss": latest_loss,
                "probe_loss": current_probe,
                "elapsed_seconds": time.perf_counter() - run_started,
            }
        )

        if step % args.probe_every == 0 or step == args.steps:
            print(
                f"step={step} train_loss={latest_loss:.6f} "
                f"probe_loss={current_probe:.6f}"
            )
        if step == args.checkpoint_step:
            if not math.isfinite(current_probe):
                current_probe, _ = probe_loss(
                    model,
                    schedule,
                    images,
                    probe_noise,
                    probe_timesteps,
                )
            save_checkpoint(
                intermediate_checkpoint,
                model=model,
                optimizer=optimizer,
                schedule=schedule,
                config=config,
                epoch=0,
                resume_epoch=0,
                global_step=step,
                samples_seen=step * args.batch_size,
                best_loss=current_probe,
            )
            intermediate_saved = True

    final_loss, final_predictions = probe_loss(
        model,
        schedule,
        images,
        probe_noise,
        probe_timesteps,
    )
    save_checkpoint(
        final_checkpoint,
        model=model,
        optimizer=optimizer,
        schedule=schedule,
        config=config,
        epoch=0,
        resume_epoch=1,
        global_step=args.steps,
        samples_seen=args.steps * args.batch_size,
        best_loss=final_loss,
    )
    if not intermediate_saved:
        raise RuntimeError("intermediate checkpoint was not saved")

    with metrics_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
    save_loss_plot(records, loss_plot_path)
    save_prediction_comparison(
        images.detach().cpu(),
        final_predictions,
        prediction_path,
        f"Fixed-batch overfit probe | step {args.steps} | "
        f"probe MSE {initial_loss:.4f} -> {final_loss:.4f}",
    )

    with torch.inference_mode():
        fixed_input = schedule.q_sample(
            images,
            torch.full(
                (args.batch_size,),
                250,
                device=device,
                dtype=torch.long,
            ),
            probe_noise,
        )
        predictions_by_time = []
        for timestep in (0, 250, 999):
            time_batch = torch.full(
                (args.batch_size,),
                timestep,
                device=device,
                dtype=torch.long,
            )
            predictions_by_time.append(model(fixed_input, time_batch))
        time_delta_0_250 = (
            predictions_by_time[0] - predictions_by_time[1]
        ).abs().mean().item()
        time_delta_250_999 = (
            predictions_by_time[1] - predictions_by_time[2]
        ).abs().mean().item()

    mid_model, _ = load_model_checkpoint(intermediate_checkpoint, device)
    mid_schedule = DiffusionSchedule(
        num_timesteps=mid_model.num_timesteps
    ).to(device)
    sample_result = spaced_sample(
        mid_model,
        mid_schedule,
        batch_size=args.batch_size,
        num_steps=args.sample_steps,
        seed=args.sample_seed,
        device=device,
        stochastic=True,
    )
    save_sample_grid(
        sample_result.samples,
        grid_size=4,
        steps=args.sample_steps,
        elapsed_seconds=sample_result.elapsed_seconds,
        seed=args.sample_seed,
        output_path=sample_path,
        label="SINGLE-BATCH OVERFIT DIAGNOSTIC (NOT FINAL QUALITY)",
    )

    cross_device_max_diff = None
    if torch.cuda.is_available():
        cpu_model, _ = load_model_checkpoint(
            final_checkpoint,
            torch.device("cpu"),
        )
        cuda_model, _ = load_model_checkpoint(
            final_checkpoint,
            torch.device("cuda"),
        )
        cpu_images = images.detach().cpu()
        cpu_timesteps = probe_timesteps.detach().cpu()
        cuda_images = cpu_images.to("cuda")
        cuda_timesteps = cpu_timesteps.to("cuda")
        with torch.inference_mode():
            cpu_output = cpu_model(cpu_images, cpu_timesteps)
            cuda_output = cuda_model(cuda_images, cuda_timesteps)
        cross_device_max_diff = (
            cpu_output - cuda_output.cpu()
        ).abs().max().item()

    train_losses = [
        float(row["train_loss"])
        for row in records
        if math.isfinite(float(row["train_loss"]))
    ]
    early_mean = sum(train_losses[:100]) / len(train_losses[:100])
    late_tail = train_losses[-100:]
    late_mean = sum(late_tail) / len(late_tail)
    sample_std = sample_result.samples.std().item()
    sample_range = (
        sample_result.samples.min().item(),
        sample_result.samples.max().item(),
    )
    prediction_std = final_predictions.std().item()
    diagnostics = {
        "initial_probe_loss": initial_loss,
        "final_probe_loss": final_loss,
        "probe_loss_ratio": final_loss / initial_loss,
        "early_100_train_loss_mean": early_mean,
        "late_100_train_loss_mean": late_mean,
        "train_loss_ratio_late_vs_early": late_mean / early_mean,
        "input_range": (
            images.min().item(),
            images.max().item(),
        ),
        "input_dtype": str(images.dtype),
        "input_device": str(images.device),
        "output_shape": list(final_predictions.shape),
        "predicted_x0_std": prediction_std,
        "predicted_x0_range": (
            final_predictions.min().item(),
            final_predictions.max().item(),
        ),
        "time_embedding_output_mean_abs_delta_0_250": time_delta_0_250,
        "time_embedding_output_mean_abs_delta_250_999": time_delta_250_999,
        "mid_checkpoint_sample_std": sample_std,
        "mid_checkpoint_sample_range": sample_range,
        "mid_checkpoint_sample_seconds": sample_result.elapsed_seconds,
        "cross_device_max_abs_difference": cross_device_max_diff,
        "metrics_csv": str(metrics_path),
        "loss_plot": str(loss_plot_path),
        "prediction_comparison": str(prediction_path),
        "mid_checkpoint": str(intermediate_checkpoint),
        "mid_checkpoint_sample_grid": str(sample_path),
        "final_checkpoint": str(final_checkpoint),
    }
    diagnostics_path.write_text(
        json.dumps(diagnostics, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"final_probe_loss={final_loss:.6f}")
    print(f"probe_loss_ratio={final_loss / initial_loss:.6f}")
    print(f"loss_plot={loss_plot_path}")
    print(f"prediction_comparison={prediction_path}")
    print(f"mid_checkpoint={intermediate_checkpoint}")
    print(f"mid_checkpoint_sample_grid={sample_path}")
    print(f"diagnostics={diagnostics_path}")


if __name__ == "__main__":
    main()
