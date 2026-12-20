"""Reverse DDPM sampling and sample-grid rendering."""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from src.diffusion import DiffusionSchedule
from src.unet import IMAGE_SHAPE, UNet, validate_parameter_budget


@dataclass
class SamplingResult:
    """Samples and timing from one complete reverse process."""

    samples: Tensor
    timesteps: Tensor
    elapsed_seconds: float


def make_sampling_timesteps(
    num_steps: int,
    num_timesteps: int = 1000,
) -> Tensor:
    """Build a decreasing integer schedule from T-1 to 0.

    ``num_steps`` is the number of time points when it is at least 2. Integer
    rounding can create duplicates, which are removed while preserving uniform
    progression. A one-step request is treated as the single direct transition
    999 -> 0.
    """
    if isinstance(num_steps, bool) or not isinstance(num_steps, int):
        raise TypeError("num_steps must be an integer")
    if isinstance(num_timesteps, bool) or not isinstance(num_timesteps, int):
        raise TypeError("num_timesteps must be an integer")
    if num_timesteps < 2:
        raise ValueError("num_timesteps must be at least 2")
    if not 1 <= num_steps <= num_timesteps:
        raise ValueError(
            f"num_steps must be in [1, {num_timesteps}], got {num_steps}"
        )

    if num_steps == 1:
        return torch.tensor([num_timesteps - 1, 0], dtype=torch.long)

    # Rounding a uniform floating schedule and removing duplicates avoids
    # repeating a time step when num_steps approaches the full chain length.
    values = torch.linspace(
        num_timesteps - 1,
        0,
        steps=num_steps,
    ).round().to(torch.long)
    values = torch.unique_consecutive(values)
    if values[0].item() != num_timesteps - 1 or values[-1].item() != 0:
        raise RuntimeError("sampling schedule does not contain both endpoints")
    if torch.any(values[1:] >= values[:-1]).item():
        raise RuntimeError("sampling schedule must be strictly decreasing")
    return values


def predict_x_0(
    model_output: Tensor,
    x_t: Tensor,
    timestep: int,
    schedule: DiffusionSchedule,
) -> Tensor:
    """Recover an x_0 estimate from predicted noise epsilon."""
    alpha_bar = schedule.alpha_bars[timestep]
    return (x_t - torch.sqrt(1.0 - alpha_bar) * model_output) / torch.sqrt(
        alpha_bar
    )


def ancestral_posterior(
    x_t: Tensor,
    x_0_pred: Tensor,
    timestep: int,
    schedule: DiffusionSchedule,
) -> tuple[Tensor, Tensor]:
    """Return the standard q(x_{t-1} | x_t, x_0) mean and variance."""
    if not 1 <= timestep < schedule.num_timesteps:
        raise ValueError(
            f"timestep must be in [1, {schedule.num_timesteps - 1}]"
        )
    mean = (
        schedule.posterior_mean_coef1[timestep] * x_0_pred
        + schedule.posterior_mean_coef2[timestep] * x_t
    )
    variance = schedule.posterior_variance[timestep]
    return mean, variance


def generalized_posterior(
    x_t: Tensor,
    x_0_pred: Tensor,
    timestep: int,
    next_timestep: int,
    schedule: DiffusionSchedule,
) -> tuple[Tensor, Tensor]:
    """Return q(x_s | x_t, x_0) for a skipped interval s < t.

    Define the cumulative attenuation over (s, t] as

        beta_gap = 1 - alpha_bar[t] / alpha_bar[s].

    For the same Gaussian forward Markov chain, the conditional posterior is

        mean = sqrt(alpha_bar[s]) * beta_gap / (1 - alpha_bar[t]) * x_0
             + sqrt(alpha_bar[t] / alpha_bar[s])
               * (1 - alpha_bar[s]) / (1 - alpha_bar[t]) * x_t,
        variance = (1 - alpha_bar[s]) * beta_gap / (1 - alpha_bar[t]).

    When s = t - 1, beta_gap equals beta_t and these expressions reduce exactly
    to the standard DDPM posterior. This assumes the original Markov forward
    chain is unchanged and that the model's epsilon estimate gives x_0_pred.
    """
    if not 0 <= next_timestep < timestep < schedule.num_timesteps:
        raise ValueError(
            "timesteps must satisfy 0 <= s < t < num_timesteps; "
            f"got s={next_timestep}, t={timestep}"
        )
    if next_timestep == timestep - 1:
        # Use the precomputed standard coefficients for exact numerical
        # agreement. The generalized formula below is mathematically identical
        # here, but dividing nearby float32 alpha_bar values accumulates error.
        return ancestral_posterior(
            x_t,
            x_0_pred,
            timestep,
            schedule,
        )

    alpha_bar_t = schedule.alpha_bars[timestep]
    alpha_bar_s = schedule.alpha_bars[next_timestep]
    one_minus_alpha_bar_t = 1.0 - alpha_bar_t
    alpha_bar_ratio = alpha_bar_t / alpha_bar_s
    beta_gap = 1.0 - alpha_bar_ratio

    mean_coef_x_0 = (
        torch.sqrt(alpha_bar_s) * beta_gap / one_minus_alpha_bar_t
    )
    mean_coef_x_t = (
        torch.sqrt(alpha_bar_ratio)
        * (1.0 - alpha_bar_s)
        / one_minus_alpha_bar_t
    )
    mean = mean_coef_x_0 * x_0_pred + mean_coef_x_t * x_t
    variance = (
        (1.0 - alpha_bar_s) * beta_gap / one_minus_alpha_bar_t
    )
    return mean, variance


def ddim_transition(
    x_t: Tensor,
    predicted_noise: Tensor,
    timestep: int,
    next_timestep: int,
    schedule: DiffusionSchedule,
    eta: float = 0.0,
) -> tuple[Tensor, Tensor]:
    """Return the DDIM x_s mean and stochastic-noise standard deviation.

    The model first estimates x_0 from epsilon. For 0 <= eta <= 1:

        sigma^2 = eta^2 * (1 - alpha_bar[s]) / (1 - alpha_bar[t])
                         * (1 - alpha_bar[t] / alpha_bar[s])
        mean = sqrt(alpha_bar[s]) * x_0
             + sqrt(1 - alpha_bar[s] - sigma^2) * epsilon

    At eta=0 this is the deterministic DDIM update. At eta>0 an independent
    Gaussian term with standard deviation sigma is added, except at s=0.
    """
    if not 0 <= next_timestep < timestep < schedule.num_timesteps:
        raise ValueError(
            "timesteps must satisfy 0 <= s < t < num_timesteps; "
            f"got s={next_timestep}, t={timestep}"
        )
    if not math.isfinite(eta) or not 0.0 <= eta <= 1.0:
        raise ValueError(f"eta must be in [0, 1], got {eta}")

    alpha_bar_t = schedule.alpha_bars[timestep]
    alpha_bar_s = schedule.alpha_bars[next_timestep]
    one_minus_alpha_bar_t = 1.0 - alpha_bar_t
    alpha_bar_ratio = alpha_bar_t / alpha_bar_s
    sigma_squared = (
        eta**2
        * (1.0 - alpha_bar_s)
        / one_minus_alpha_bar_t
        * (1.0 - alpha_bar_ratio)
    )
    direction_variance = (1.0 - alpha_bar_s - sigma_squared).clamp_min(0.0)
    predicted_x_0 = (
        x_t - torch.sqrt(1.0 - alpha_bar_t) * predicted_noise
    ) / torch.sqrt(alpha_bar_t)
    mean = (
        torch.sqrt(alpha_bar_s) * predicted_x_0
        + torch.sqrt(direction_variance) * predicted_noise
    )
    return mean, torch.sqrt(sigma_squared)


def _make_generator(
    seed: int | None,
    device: torch.device,
) -> torch.Generator | None:
    if seed is None:
        return None
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer or None")
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    return generator


def _initialize_noise(
    batch_size: int,
    device: torch.device,
    generator: torch.Generator | None,
) -> Tensor:
    return torch.randn(
        (batch_size, *IMAGE_SHAPE),
        device=device,
        dtype=torch.float32,
        generator=generator,
    )


def _run_reverse_loop(
    model: nn.Module,
    schedule: DiffusionSchedule,
    timesteps: Tensor,
    *,
    batch_size: int,
    seed: int | None,
    device: torch.device,
    stochastic: bool,
    generalized: bool,
    initial_noise: Tensor | None = None,
    class_labels: Tensor | None = None,
) -> SamplingResult:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if timesteps.ndim != 1 or timesteps.numel() < 2:
        raise ValueError("sampling timesteps must contain at least two entries")
    if timesteps[0].item() != schedule.num_timesteps - 1:
        raise ValueError("sampling must start from the final noise timestep")
    if timesteps[-1].item() != 0:
        raise ValueError("sampling schedule must end at timestep 0")
    if torch.any(timesteps[1:] >= timesteps[:-1]).item():
        raise ValueError("sampling timesteps must be strictly decreasing")
    if class_labels is not None:
        if not isinstance(class_labels, Tensor) or class_labels.ndim != 1:
            raise ValueError("class_labels must be a tensor with shape [B]")
        if class_labels.shape[0] != batch_size:
            raise ValueError(
                "class_labels length must equal batch size: "
                f"got {class_labels.shape[0]} and {batch_size}"
            )
        class_labels = class_labels.to(device=device, dtype=torch.long)

    model = model.to(device)
    schedule = schedule.to(device)
    generator = _make_generator(seed, device)
    if initial_noise is None:
        x_t = _initialize_noise(batch_size, device, generator)
    else:
        expected_shape = (batch_size, *IMAGE_SHAPE)
        if initial_noise.shape != expected_shape:
            raise ValueError(
                f"initial_noise must have shape {expected_shape}; "
                f"got {tuple(initial_noise.shape)}"
            )
        if not initial_noise.is_floating_point():
            raise TypeError("initial_noise must have a floating dtype")
        x_t = initial_noise.to(device=device, dtype=torch.float32).clone()
    was_training = model.training
    model.eval()

    try:
        with torch.inference_mode():
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            started = time.perf_counter()

            for index in range(timesteps.numel() - 1):
                timestep = int(timesteps[index].item())
                next_timestep = int(timesteps[index + 1].item())
                time_batch = torch.full(
                    (batch_size,),
                    timestep,
                    dtype=torch.long,
                    device=device,
                )
                if class_labels is None:
                    predicted_noise = model(x_t, time_batch)
                else:
                    predicted_noise = model(
                        x_t,
                        time_batch,
                        class_labels=class_labels,
                    )
                x_0_pred = predict_x_0(
                    predicted_noise,
                    x_t,
                    timestep,
                    schedule,
                )

                if generalized:
                    mean, variance = generalized_posterior(
                        x_t,
                        x_0_pred,
                        timestep,
                        next_timestep,
                        schedule,
                    )
                else:
                    if next_timestep != timestep - 1:
                        raise ValueError(
                            "standard ancestral sampling requires adjacent timesteps"
                        )
                    mean, variance = ancestral_posterior(
                        x_t,
                        x_0_pred,
                        timestep,
                        schedule,
                    )

                if next_timestep == 0 or not stochastic:
                    x_t = mean
                else:
                    posterior_noise = torch.randn(
                        x_t.shape,
                        device=device,
                        dtype=x_t.dtype,
                        generator=generator,
                    )
                    x_t = mean + torch.sqrt(variance) * posterior_noise

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed_seconds = time.perf_counter() - started
    finally:
        model.train(was_training)

    return SamplingResult(
        samples=x_t.clamp(-1.0, 1.0),
        timesteps=timesteps.detach().cpu(),
        elapsed_seconds=elapsed_seconds,
    )


def ancestral_sample(
    model: nn.Module,
    schedule: DiffusionSchedule,
    *,
    batch_size: int,
    seed: int | None = None,
    device: torch.device | str = "cpu",
    stochastic: bool = True,
    initial_noise: Tensor | None = None,
    class_labels: Tensor | None = None,
) -> SamplingResult:
    """Run standard adjacent-step DDPM ancestral sampling from t=999 to 0."""
    selected_device = torch.device(device)
    timesteps = torch.arange(
        schedule.num_timesteps - 1,
        -1,
        -1,
        dtype=torch.long,
    )
    return _run_reverse_loop(
        model,
        schedule,
        timesteps,
        batch_size=batch_size,
        seed=seed,
        device=selected_device,
        stochastic=stochastic,
        generalized=False,
        initial_noise=initial_noise,
        class_labels=class_labels,
    )


def spaced_sample(
    model: nn.Module,
    schedule: DiffusionSchedule,
    *,
    batch_size: int,
    num_steps: int,
    seed: int | None = None,
    device: torch.device | str = "cpu",
    stochastic: bool = True,
    initial_noise: Tensor | None = None,
    class_labels: Tensor | None = None,
) -> SamplingResult:
    """Run randomized generalized-posterior sampling on a spaced schedule."""
    selected_device = torch.device(device)
    timesteps = make_sampling_timesteps(
        num_steps,
        schedule.num_timesteps,
    )
    return _run_reverse_loop(
        model,
        schedule,
        timesteps,
        batch_size=batch_size,
        seed=seed,
        device=selected_device,
        stochastic=stochastic,
        generalized=True,
        initial_noise=initial_noise,
        class_labels=class_labels,
    )


def ddim_sample(
    model: nn.Module,
    schedule: DiffusionSchedule,
    *,
    batch_size: int,
    num_steps: int,
    eta: float = 0.0,
    seed: int | None = None,
    device: torch.device | str = "cpu",
    initial_noise: Tensor | None = None,
    class_labels: Tensor | None = None,
) -> SamplingResult:
    """Run deterministic or stochastic DDIM sampling on a spaced schedule."""
    if not math.isfinite(eta) or not 0.0 <= eta <= 1.0:
        raise ValueError(f"eta must be in [0, 1], got {eta}")
    selected_device = torch.device(device)
    timesteps = make_sampling_timesteps(
        num_steps,
        schedule.num_timesteps,
    )
    if timesteps.ndim != 1 or timesteps.numel() < 2:
        raise ValueError("sampling timesteps must contain at least two entries")
    if timesteps[-1].item() != 0:
        raise ValueError("DDIM sampling schedule must end at timestep 0")
    if class_labels is not None:
        if not isinstance(class_labels, Tensor) or class_labels.ndim != 1:
            raise ValueError("class_labels must be a tensor with shape [B]")
        if class_labels.shape[0] != batch_size:
            raise ValueError(
                "class_labels length must equal batch size: "
                f"got {class_labels.shape[0]} and {batch_size}"
            )
        class_labels = class_labels.to(
            device=selected_device,
            dtype=torch.long,
        )

    model = model.to(selected_device)
    schedule = schedule.to(selected_device)
    generator = _make_generator(seed, selected_device)
    if initial_noise is None:
        x_t = _initialize_noise(batch_size, selected_device, generator)
    else:
        expected_shape = (batch_size, *IMAGE_SHAPE)
        if initial_noise.shape != expected_shape:
            raise ValueError(
                f"initial_noise must have shape {expected_shape}; "
                f"got {tuple(initial_noise.shape)}"
            )
        if not initial_noise.is_floating_point():
            raise TypeError("initial_noise must have a floating dtype")
        x_t = initial_noise.to(
            device=selected_device,
            dtype=torch.float32,
        ).clone()

    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            if selected_device.type == "cuda":
                torch.cuda.synchronize(selected_device)
            started = time.perf_counter()
            for index in range(timesteps.numel() - 1):
                timestep = int(timesteps[index].item())
                next_timestep = int(timesteps[index + 1].item())
                time_batch = torch.full(
                    (batch_size,),
                    timestep,
                    dtype=torch.long,
                    device=selected_device,
                )
                if class_labels is None:
                    predicted_noise = model(x_t, time_batch)
                else:
                    predicted_noise = model(
                        x_t,
                        time_batch,
                        class_labels=class_labels,
                    )
                mean, noise_std = ddim_transition(
                    x_t,
                    predicted_noise,
                    timestep,
                    next_timestep,
                    schedule,
                    eta=eta,
                )
                if eta > 0.0 and next_timestep != 0:
                    random_noise = torch.randn(
                        x_t.shape,
                        device=selected_device,
                        dtype=x_t.dtype,
                        generator=generator,
                    )
                    x_t = mean + noise_std * random_noise
                else:
                    x_t = mean
            if selected_device.type == "cuda":
                torch.cuda.synchronize(selected_device)
            elapsed_seconds = time.perf_counter() - started
    finally:
        model.train(was_training)

    return SamplingResult(
        samples=x_t.clamp(-1.0, 1.0),
        timesteps=timesteps.detach().cpu(),
        elapsed_seconds=elapsed_seconds,
    )


def load_model_checkpoint(
    checkpoint_path: str | Path,
    device: torch.device,
) -> tuple[UNet, dict[str, Any]]:
    """Load a trained model or a random-initialization smoke-test checkpoint."""
    path = Path(checkpoint_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    payload = torch.load(path, map_location=device, weights_only=False)
    if isinstance(payload, dict) and "model_state_dict" in payload:
        state_dict = payload["model_state_dict"]
        checkpoint_config = payload.get("config", {})
    else:
        state_dict = payload
        checkpoint_config = {}

    model_config = checkpoint_config.get("model", {})
    diffusion_config = checkpoint_config.get("diffusion", {})
    model = UNet(
        base_channels=int(model_config.get("base_channels", 32)),
        time_embedding_dim=int(model_config.get("time_embedding_dim", 128)),
        num_timesteps=int(diffusion_config.get("num_timesteps", 1000)),
        num_classes=int(model_config.get("num_classes", 0)),
        class_embedding_dim=int(model_config.get("class_embedding_dim", 64)),
    ).to(device)
    model.load_state_dict(state_dict, strict=True)
    validate_parameter_budget(model)
    model.eval()
    return model, checkpoint_config


def save_sample_grid(
    samples: Tensor,
    *,
    grid_size: int,
    steps: int,
    elapsed_seconds: float,
    seed: int,
    output_path: str | Path,
    label: str | None = None,
    method_name: str = "DDPM",
) -> Path:
    """Save one batch of samples as a grid and return the image path."""
    if grid_size <= 0 or samples.shape[0] != grid_size * grid_size:
        raise ValueError(
            "sample count must equal grid_size squared"
        )
    if samples.ndim != 4 or tuple(samples.shape[1:]) != IMAGE_SHAPE:
        raise ValueError(
            f"samples must have shape [grid^2, 1, 32, 32], "
            f"got {tuple(samples.shape)}"
        )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(output_path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(
        grid_size,
        grid_size,
        figsize=(grid_size, grid_size),
    )
    for index, axis in enumerate(axes.flat):
        axis.imshow(
            samples[index, 0].detach().cpu().numpy(),
            cmap="gray",
            vmin=-1.0,
            vmax=1.0,
        )
        axis.axis("off")

    title = (
        f"{method_name} samples | steps={steps} | "
        f"sampling_time={elapsed_seconds:.3f}s | seed={seed}"
    )
    if label:
        title = f"{label}\n{title}"
    figure.suptitle(title, fontsize=10)
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return path


def sample_statistics(samples: Tensor) -> dict[str, float]:
    """Summarize range, contrast, and nearest-image distance for one batch."""
    if samples.ndim != 4:
        raise ValueError("samples must be a four-dimensional tensor")
    flattened = samples.detach().float().reshape(samples.shape[0], -1).cpu()
    pairwise_mse = torch.cdist(flattened, flattened, p=2).pow(2)
    pairwise_mse /= flattened.shape[1]
    pairwise_mse.fill_diagonal_(torch.inf)
    return {
        "min": samples.min().item(),
        "max": samples.max().item(),
        "mean": samples.mean().item(),
        "std": samples.std().item(),
        "near_black_fraction": (samples < -0.95).float().mean().item(),
        "near_white_fraction": (samples > 0.95).float().mean().item(),
        "minimum_pairwise_mse": pairwise_mse.min().item(),
        "mean_pairwise_mse": pairwise_mse[pairwise_mse.isfinite()].mean().item(),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument(
        "--method",
        choices=("ddpm", "ddim"),
        default="ddpm",
    )
    parser.add_argument(
        "--eta",
        type=float,
        default=0.0,
        help="DDIM stochasticity in [0, 1]; ignored for --method ddpm",
    )
    parser.add_argument("--grid", type=int, default=8)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/samples/ddpm_samples.png"),
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="disable posterior noise while retaining deterministic initial noise",
    )
    parser.add_argument(
        "--label",
        default=None,
        help="optional figure label, for example a smoke-test warning",
    )
    parser.add_argument(
        "--class-labels",
        type=int,
        nargs="+",
        default=None,
        help="MNIST class labels in [0, 9]; values are cycled across the batch",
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
    if args.grid <= 0:
        raise ValueError("--grid must be positive")
    device = select_device(args.device)
    model, checkpoint_config = load_model_checkpoint(args.checkpoint, device)
    schedule = DiffusionSchedule(
        num_timesteps=model.num_timesteps
    ).to(device)
    batch_size = args.grid * args.grid
    sampling_class_labels = None
    if args.class_labels is not None:
        if model.num_classes == 0:
            raise ValueError("--class-labels requires a conditional checkpoint")
        labels = torch.tensor(args.class_labels, dtype=torch.long)
        if torch.any(labels < 0).item() or torch.any(
            labels >= model.num_classes
        ).item():
            raise ValueError(
                f"--class-labels must be in [0, {model.num_classes - 1}]"
            )
        sampling_class_labels = labels[
            torch.arange(batch_size) % labels.numel()
        ].to(device)

    if args.method == "ddim":
        result = ddim_sample(
            model,
            schedule,
            batch_size=batch_size,
            num_steps=args.steps,
            eta=args.eta,
            seed=args.seed,
            device=device,
            class_labels=sampling_class_labels,
        )
        method_name = f"DDIM eta={args.eta:g}"
    else:
        result = spaced_sample(
            model,
            schedule,
            batch_size=batch_size,
            num_steps=args.steps,
            seed=args.seed,
            device=device,
            stochastic=not args.deterministic,
            class_labels=sampling_class_labels,
        )
        method_name = "DDPM"
    output = save_sample_grid(
        result.samples,
        grid_size=args.grid,
        steps=args.steps,
        elapsed_seconds=result.elapsed_seconds,
        seed=args.seed,
        output_path=args.output,
        label=args.label,
        method_name=method_name,
    )
    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(args.checkpoint.resolve()),
        "seed": args.seed,
        "steps": args.steps,
        "method": args.method,
        "eta": args.eta,
        "batch_size": batch_size,
        "grid_size": args.grid,
        "schedule_timesteps": result.timesteps.tolist(),
        "sampling_transitions": result.timesteps.numel() - 1,
        "elapsed_seconds": result.elapsed_seconds,
        "device": str(device),
        "stochastic": not args.deterministic,
        "label": args.label,
        "checkpoint_seed": checkpoint_config.get("seed"),
        "conditional": model.num_classes > 0,
        "class_labels": args.class_labels,
        "torch_version": torch.__version__,
        "sample_statistics": sample_statistics(result.samples),
    }
    metadata_path = output.with_suffix(".json")
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"image={output}")
    print(f"metadata={metadata_path}")
    print(f"steps={args.steps} transitions={metadata['sampling_transitions']}")
    print(f"sampling_seconds={result.elapsed_seconds:.6f}")


if __name__ == "__main__":
    main()
