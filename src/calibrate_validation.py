"""Evaluate fixed held-out noise-prediction loss at calibration checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from src.data import DEFAULT_DATA_DIR, create_mnist_dataset
from src.diffusion import DiffusionSchedule
from src.sample import load_model_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", nargs="+", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--samples", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=31415)
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cpu",
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def build_fixed_evaluation_set(
    data_dir: Path,
    samples: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dataset = create_mnist_dataset("test", data_dir)
    if samples <= 0 or samples > len(dataset):
        raise ValueError(f"samples must be in [1, {len(dataset)}]")
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=generator)[:samples]
    images = torch.stack([dataset[int(index)][0] for index in indices])
    noise = torch.randn(images.shape, generator=generator)
    timesteps = (torch.arange(samples, dtype=torch.long) * 997) % 1000
    return images, noise, timesteps


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")

    images, noise, timesteps = build_fixed_evaluation_set(
        args.data_dir,
        args.samples,
        args.seed,
    )
    records = []
    for checkpoint in args.checkpoints:
        model, _ = load_model_checkpoint(checkpoint, device)
        schedule = DiffusionSchedule(
            num_timesteps=model.num_timesteps
        ).to(device)
        total_squared_error = 0.0
        total_elements = 0
        model.eval()
        with torch.inference_mode():
            for start in range(0, args.samples, args.batch_size):
                end = min(start + args.batch_size, args.samples)
                x_0 = images[start:end].to(device)
                epsilon = noise[start:end].to(device)
                time_batch = timesteps[start:end].to(device)
                x_t = schedule.q_sample(x_0, time_batch, epsilon)
                prediction = model(x_t, time_batch)
                squared_error = F.mse_loss(
                    prediction,
                    epsilon,
                    reduction="sum",
                )
                total_squared_error += squared_error.item()
                total_elements += prediction.numel()

        payload = torch.load(
            checkpoint,
            map_location="cpu",
            weights_only=False,
        )
        record = {
            "checkpoint": str(Path(checkpoint).resolve()),
            "global_step": payload.get("global_step"),
            "validation_mse": total_squared_error / total_elements,
        }
        records.append(record)
        print(
            f"step={record['global_step']} "
            f"validation_mse={record['validation_mse']:.6f}"
        )

    output = {
        "dataset": "MNIST test",
        "split_used_for_training": False,
        "samples": args.samples,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "timestep_rule": "(index * 997) mod 1000",
        "device": str(device),
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"validation_output={args.output.resolve()}")


if __name__ == "__main__":
    main()
