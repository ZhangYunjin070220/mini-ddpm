"""Visualize MNIST forward noising at several timesteps."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch

from src.data import DEFAULT_DATA_DIR, create_mnist_dataset
from src.diffusion import DiffusionSchedule


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/samples/forward_process.png"),
    )
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument(
        "--timesteps",
        type=int,
        nargs="+",
        default=[0, 100, 250, 500, 750, 999],
    )
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    return parser.parse_args()


def select_device(requested: str) -> torch.device:
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested, but CUDA is unavailable")
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def main() -> None:
    args = parse_args()
    device = select_device(args.device)
    dataset = create_mnist_dataset("train", args.data_dir)
    if not 0 <= args.sample_index < len(dataset):
        raise IndexError(
            f"sample-index must be in [0, {len(dataset) - 1}], "
            f"got {args.sample_index}"
        )

    image, label = dataset[args.sample_index]
    x_0 = image.unsqueeze(0).to(device)
    schedule = DiffusionSchedule().to(device)
    timesteps = torch.tensor(args.timesteps, dtype=torch.long, device=device)

    torch.manual_seed(args.seed)
    noise = torch.randn_like(x_0)
    noisy_images = [
        schedule.q_sample(x_0, timesteps[index : index + 1], noise)[0, 0]
        .detach()
        .cpu()
        for index in range(len(args.timesteps))
    ]

    figure, axes = plt.subplots(
        1,
        len(noisy_images),
        figsize=(2.1 * len(noisy_images), 2.8),
        squeeze=False,
    )
    for axis, t, displayed in zip(axes[0], args.timesteps, noisy_images):
        axis.imshow(displayed, cmap="gray", vmin=-1.0, vmax=1.0)
        axis.set_title(f"t={t}")
        axis.axis("off")

    figure.suptitle(f"MNIST digit {int(label)}: forward diffusion")
    figure.tight_layout()
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(figure)

    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "sample_index": args.sample_index,
        "digit": int(label),
        "timesteps": args.timesteps,
        "device": str(device),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "dataset": "MNIST train",
        "data_dir": str(Path(args.data_dir).resolve()),
        "schedule": {
            "type": "linear",
            "num_timesteps": schedule.num_timesteps,
            "beta_start": schedule.beta_start,
            "beta_end": schedule.beta_end,
        },
    }
    metadata_path = output.with_suffix(".json")
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"image={output}")
    print(f"metadata={metadata_path}")
    print(f"digit={int(label)} device={device} seed={args.seed}")


if __name__ == "__main__":
    main()
