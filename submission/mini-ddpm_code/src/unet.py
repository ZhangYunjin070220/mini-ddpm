"""A compact CPU-friendly U-Net for DDPM noise prediction."""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F


MAX_TRAINABLE_PARAMETERS = 5_000_000
IMAGE_SHAPE = (1, 32, 32)


def _num_groups(channels: int, requested_groups: int = 8) -> int:
    groups = min(channels, requested_groups)
    while channels % groups != 0:
        groups -= 1
    return groups


class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal embedding for integer diffusion timesteps."""

    def __init__(self, embedding_dim: int, max_period: float = 10_000.0) -> None:
        super().__init__()
        if isinstance(embedding_dim, bool) or not isinstance(embedding_dim, int):
            raise TypeError("embedding_dim must be an integer")
        if embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive")
        if max_period <= 1.0:
            raise ValueError("max_period must be greater than 1")

        half_dim = (embedding_dim + 1) // 2
        frequencies = torch.exp(
            -math.log(max_period)
            * torch.arange(half_dim, dtype=torch.float32)
            / half_dim
        )
        self.embedding_dim = embedding_dim
        self.register_buffer("frequencies", frequencies, persistent=False)

    def forward(self, timesteps: Tensor) -> Tensor:
        angles = (
            timesteps.to(dtype=self.frequencies.dtype).unsqueeze(1)
            * self.frequencies.unsqueeze(0)
        )
        embedding = torch.cat((torch.sin(angles), torch.cos(angles)), dim=1)
        return embedding[:, : self.embedding_dim]


class ResidualBlock(nn.Module):
    """Convolutional residual block with GroupNorm and time conditioning."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_embedding_dim: int,
    ) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(_num_groups(in_channels), in_channels)
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=1,
        )
        self.time_projection = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_embedding_dim, out_channels),
        )
        self.norm2 = nn.GroupNorm(_num_groups(out_channels), out_channels)
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
        )
        if in_channels == out_channels:
            self.skip_connection = nn.Identity()
        else:
            self.skip_connection = nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=1,
            )

    def forward(self, x: Tensor, time_embedding: Tensor) -> Tensor:
        hidden = self.conv1(F.silu(self.norm1(x)))
        hidden = hidden + self.time_projection(time_embedding)[:, :, None, None]
        hidden = self.conv2(F.silu(self.norm2(hidden)))
        return hidden + self.skip_connection(x)


class SelfAttention2d(nn.Module):
    """Lightweight single-head spatial self-attention."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(_num_groups(channels), channels)
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1)
        self.projection = nn.Conv2d(channels, channels, kernel_size=1)
        self.scale = channels**-0.5

    def forward(self, x: Tensor) -> Tensor:
        batch, channels, height, width = x.shape
        qkv = self.qkv(self.norm(x)).reshape(batch, 3, channels, height * width)
        query, key, value = qkv.unbind(dim=1)
        attention = torch.softmax(
            torch.bmm(query.transpose(1, 2), key) * self.scale,
            dim=-1,
        )
        hidden = torch.bmm(value, attention.transpose(1, 2))
        hidden = hidden.reshape(batch, channels, height, width)
        return x + self.projection(hidden)


class UNet(nn.Module):
    """Three-level denoising U-Net for 32x32 single-channel images."""

    def __init__(
        self,
        base_channels: int = 32,
        time_embedding_dim: int = 128,
        num_timesteps: int = 1000,
        num_classes: int = 0,
        class_embedding_dim: int = 64,
    ) -> None:
        super().__init__()
        if isinstance(base_channels, bool) or not isinstance(base_channels, int):
            raise TypeError("base_channels must be an integer")
        if base_channels <= 0:
            raise ValueError("base_channels must be positive")
        if (
            isinstance(time_embedding_dim, bool)
            or not isinstance(time_embedding_dim, int)
        ):
            raise TypeError("time_embedding_dim must be an integer")
        if time_embedding_dim <= 0:
            raise ValueError("time_embedding_dim must be positive")
        if isinstance(num_timesteps, bool) or not isinstance(num_timesteps, int):
            raise TypeError("num_timesteps must be an integer")
        if num_timesteps <= 0:
            raise ValueError("num_timesteps must be positive")
        if isinstance(num_classes, bool) or not isinstance(num_classes, int):
            raise TypeError("num_classes must be an integer")
        if num_classes < 0:
            raise ValueError("num_classes must be non-negative")
        if (
            isinstance(class_embedding_dim, bool)
            or not isinstance(class_embedding_dim, int)
        ):
            raise TypeError("class_embedding_dim must be an integer")
        if class_embedding_dim <= 0:
            raise ValueError("class_embedding_dim must be positive")

        self.base_channels = base_channels
        self.time_embedding_dim = time_embedding_dim
        self.num_timesteps = num_timesteps
        self.num_classes = num_classes
        self.class_embedding_dim = class_embedding_dim
        self.null_class_index = num_classes
        channel_levels = (
            base_channels,
            base_channels * 2,
            base_channels * 4,
        )

        self.time_embedding = SinusoidalTimeEmbedding(time_embedding_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(time_embedding_dim, time_embedding_dim),
            nn.SiLU(),
            nn.Linear(time_embedding_dim, time_embedding_dim),
        )
        if num_classes > 0:
            # The final index is a learned null class for label dropout and
            # future classifier-free guidance.
            self.class_embedding = nn.Embedding(
                num_classes + 1,
                class_embedding_dim,
            )
            self.class_projection = nn.Linear(
                class_embedding_dim,
                time_embedding_dim,
            )
        self.input_conv = nn.Conv2d(
            IMAGE_SHAPE[0],
            channel_levels[0],
            kernel_size=3,
            padding=1,
        )

        self.down_blocks = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        ResidualBlock(
                            channel_levels[level],
                            channel_levels[level],
                            time_embedding_dim,
                        ),
                        ResidualBlock(
                            channel_levels[level],
                            channel_levels[level],
                            time_embedding_dim,
                        ),
                    ]
                )
                for level in range(len(channel_levels))
            ]
        )
        self.downsamples = nn.ModuleList(
            [
                nn.Conv2d(
                    channel_levels[level],
                    channel_levels[level + 1],
                    kernel_size=3,
                    stride=2,
                    padding=1,
                )
                for level in range(len(channel_levels) - 1)
            ]
        )

        self.mid_block1 = ResidualBlock(
            channel_levels[-1],
            channel_levels[-1],
            time_embedding_dim,
        )
        self.mid_attention = SelfAttention2d(channel_levels[-1])
        self.mid_block2 = ResidualBlock(
            channel_levels[-1],
            channel_levels[-1],
            time_embedding_dim,
        )

        self.upsamples = nn.ModuleList(
            [
                nn.Upsample(scale_factor=2, mode="nearest")
                for _ in range(len(channel_levels) - 1)
            ]
        )
        self.up_blocks = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        ResidualBlock(
                            channel_levels[level + 1] + channel_levels[level],
                            channel_levels[level],
                            time_embedding_dim,
                        ),
                        ResidualBlock(
                            channel_levels[level],
                            channel_levels[level],
                            time_embedding_dim,
                        ),
                    ]
                )
                for level in reversed(range(len(channel_levels) - 1))
            ]
        )

        self.output_norm = nn.GroupNorm(
            _num_groups(channel_levels[0]),
            channel_levels[0],
        )
        self.output_conv = nn.Conv2d(
            channel_levels[0],
            IMAGE_SHAPE[0],
            kernel_size=3,
            padding=1,
        )
        # A zero-initialized prediction head gives a stable starting loss.
        nn.init.zeros_(self.output_conv.weight)
        nn.init.zeros_(self.output_conv.bias)

    def _prepare_class_labels(
        self,
        class_labels: Tensor | None,
        batch_size: int,
        device: torch.device,
    ) -> Tensor | None:
        if self.num_classes == 0:
            if class_labels is not None:
                raise ValueError(
                    "class_labels were provided to an unconditional model"
                )
            return None
        if class_labels is None:
            return torch.full(
                (batch_size,),
                self.null_class_index,
                dtype=torch.long,
                device=device,
            )
        if not isinstance(class_labels, Tensor):
            raise TypeError("class_labels must be a torch.Tensor with shape [B]")
        class_labels = class_labels.to(device=device)
        if class_labels.ndim != 1 or class_labels.shape[0] != batch_size:
            raise ValueError(
                "class_labels must have shape [B] matching the input batch; "
                f"got {tuple(class_labels.shape)} for batch {batch_size}"
            )
        integer_dtypes = {
            torch.uint8,
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
        }
        if class_labels.dtype not in integer_dtypes:
            raise TypeError(
                f"class_labels must use an integer dtype, got {class_labels.dtype}"
            )
        # The final index is reserved for the internal null class.
        if torch.any(class_labels < 0).item() or torch.any(
            class_labels > self.null_class_index
        ).item():
            raise ValueError(
                f"class_labels must be in [0, {self.null_class_index}], "
                f"received {class_labels.detach().cpu().tolist()}"
            )
        return class_labels.long()

    def embed_class_labels(self, class_labels: Tensor) -> Tensor:
        """Return the projected class embedding used in the conditioner."""
        if self.num_classes == 0:
            raise ValueError("unconditional UNet has no class embedding")
        labels = self._prepare_class_labels(
            class_labels,
            class_labels.shape[0],
            class_labels.device,
        )
        assert labels is not None
        return self.class_projection(self.class_embedding(labels))

    def _prepare_timesteps(self, timesteps: Tensor, batch_size: int) -> Tensor:
        if not isinstance(timesteps, Tensor):
            raise TypeError("timestep must be a torch.Tensor with shape [B]")
        if timesteps.ndim != 1:
            raise ValueError(
                "timestep must have shape [B]; "
                f"got {tuple(timesteps.shape)}"
            )
        integer_dtypes = {
            torch.uint8,
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
        }
        if timesteps.dtype not in integer_dtypes:
            raise TypeError(
                f"timestep must use an integer dtype, got {timesteps.dtype}"
            )
        if timesteps.shape[0] != batch_size:
            raise ValueError(
                "timestep length must equal batch size: "
                f"got {timesteps.shape[0]} and {batch_size}"
            )
        if torch.any(timesteps < 0).item() or torch.any(
            timesteps >= self.num_timesteps
        ).item():
            raise ValueError(
                f"timestep values must satisfy 0 <= t < {self.num_timesteps}; "
                f"received {timesteps.detach().cpu().tolist()}"
            )
        return timesteps.long()

    def forward(
        self,
        x: Tensor,
        timestep: Tensor,
        class_labels: Tensor | None = None,
    ) -> Tensor:
        if not isinstance(x, Tensor):
            raise TypeError("x must be a torch.Tensor")
        if not x.is_floating_point():
            raise TypeError(f"x must have a floating dtype, got {x.dtype}")
        expected_shape = tuple(x.shape[1:]) if x.ndim == 4 else None
        if expected_shape != IMAGE_SHAPE:
            raise ValueError(
                f"x must have shape [B, 1, 32, 32], got {tuple(x.shape)}"
            )
        timesteps = self._prepare_timesteps(timestep, x.shape[0])
        timesteps = timesteps.to(device=x.device)
        prepared_class_labels = self._prepare_class_labels(
            class_labels,
            x.shape[0],
            x.device,
        )

        parameter_dtype = self.input_conv.weight.dtype
        if x.dtype != parameter_dtype:
            raise TypeError(
                f"x dtype must match model dtype {parameter_dtype}; got {x.dtype}"
            )

        time_embedding = self.time_embedding(timesteps)
        if prepared_class_labels is not None:
            time_embedding = time_embedding + self.class_projection(
                self.class_embedding(prepared_class_labels)
            )
        time_embedding = self.time_mlp(time_embedding)
        hidden = self.input_conv(x)
        skips: list[Tensor] = []

        for level, blocks in enumerate(self.down_blocks):
            for block in blocks:
                hidden = block(hidden, time_embedding)
            skips.append(hidden)
            if level < len(self.downsamples):
                hidden = self.downsamples[level](hidden)

        hidden = self.mid_block1(hidden, time_embedding)
        hidden = self.mid_attention(hidden)
        hidden = self.mid_block2(hidden, time_embedding)

        for upsample, blocks, skip in zip(
            self.upsamples,
            self.up_blocks,
            reversed(skips[:-1]),
        ):
            hidden = upsample(hidden)
            hidden = torch.cat((hidden, skip), dim=1)
            for block in blocks:
                hidden = block(hidden, time_embedding)

        return self.output_conv(F.silu(self.output_norm(hidden)))


def count_trainable_parameters(model: nn.Module) -> int:
    """Return the total number of parameters requiring gradients."""
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def validate_parameter_budget(
    model: nn.Module,
    max_parameters: int = MAX_TRAINABLE_PARAMETERS,
) -> int:
    """Return the parameter count or fail if the hard budget is exceeded."""
    parameter_count = count_trainable_parameters(model)
    if parameter_count >= max_parameters:
        raise RuntimeError(
            "trainable parameter budget exceeded: "
            f"{parameter_count:,} >= {max_parameters:,}"
        )
    return parameter_count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true", help="print and validate parameter count")
    action.add_argument(
        "--benchmark",
        action="store_true",
        help="measure one CPU forward/backward step metadata",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/logs/unet_cpu_step.json"),
    )
    return parser.parse_args()


def _print_parameter_count(model: nn.Module) -> int:
    parameter_count = validate_parameter_budget(model)
    print(f"trainable_parameters={parameter_count:,}")
    print(f"parameter_budget={MAX_TRAINABLE_PARAMETERS:,}")
    print("parameter_budget_ok=True")
    return parameter_count


def _run_cpu_benchmark(args: argparse.Namespace) -> None:
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    torch.manual_seed(args.seed)
    model = UNet().cpu()
    parameter_count = _print_parameter_count(model)
    x = torch.randn(args.batch_size, *IMAGE_SHAPE)
    timesteps = torch.randint(
        0,
        model.num_timesteps,
        (args.batch_size,),
        dtype=torch.long,
    )
    target = torch.randn_like(x)

    model.train()
    with torch.no_grad():
        model(x, timesteps)
    model.zero_grad(set_to_none=True)

    started = time.perf_counter()
    prediction = model(x, timesteps)
    forward_seconds = time.perf_counter() - started

    loss = F.mse_loss(prediction, target)
    started = time.perf_counter()
    loss.backward()
    backward_seconds = time.perf_counter() - started

    result = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "device": "cpu",
        "batch_size": args.batch_size,
        "input_shape": [args.batch_size, *IMAGE_SHAPE],
        "trainable_parameters": parameter_count,
        "parameter_limit": MAX_TRAINABLE_PARAMETERS,
        "torch_version": torch.__version__,
        "torch_num_threads": torch.get_num_threads(),
        "processor": platform.processor(),
        "forward_seconds": forward_seconds,
        "backward_seconds": backward_seconds,
        "mse_loss": loss.item(),
        "note": "One warm-up forward was excluded; one forward and its backward were timed.",
    }
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    print(f"forward_seconds={forward_seconds:.6f}")
    print(f"backward_seconds={backward_seconds:.6f}")
    print(f"benchmark_output={output}")


def main() -> None:
    args = parse_args()
    try:
        model = UNet()
        if args.check:
            _print_parameter_count(model)
        else:
            _run_cpu_benchmark(args)
    except RuntimeError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
