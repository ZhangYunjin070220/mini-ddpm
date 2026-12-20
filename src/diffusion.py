"""Linear-noise DDPM forward process."""

from collections.abc import Sequence

import torch
from torch import Tensor, nn


class DiffusionSchedule(nn.Module):
    """Precomputed linear-beta schedule and q(x_t | x_0)."""

    def __init__(
        self,
        num_timesteps: int = 1000,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        *,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        if isinstance(num_timesteps, bool) or not isinstance(num_timesteps, int):
            raise TypeError("num_timesteps must be an integer")
        if num_timesteps <= 0:
            raise ValueError("num_timesteps must be positive")
        if not 0.0 < beta_start < 1.0:
            raise ValueError("beta_start must be in (0, 1)")
        if not 0.0 < beta_end < 1.0:
            raise ValueError("beta_end must be in (0, 1)")
        if beta_start > beta_end:
            raise ValueError("beta_start must be less than or equal to beta_end")

        self.num_timesteps = num_timesteps
        self.T = num_timesteps
        self.beta_start = float(beta_start)
        self.beta_end = float(beta_end)

        betas = torch.linspace(
            beta_start,
            beta_end,
            steps=num_timesteps,
            dtype=dtype,
            device=device,
        )
        alphas = 1.0 - betas
        alpha_bars = torch.cumprod(alphas, dim=0)
        alpha_bars_prev = torch.cat(
            [torch.ones(1, dtype=dtype, device=device), alpha_bars[:-1]]
        )

        one_minus_alpha_bars = (1.0 - alpha_bars).clamp_min(1e-20)
        posterior_variance = (
            betas * (1.0 - alpha_bars_prev) / one_minus_alpha_bars
        )
        posterior_mean_coef1 = (
            betas * torch.sqrt(alpha_bars_prev) / one_minus_alpha_bars
        )
        posterior_mean_coef2 = (
            (1.0 - alpha_bars_prev) * torch.sqrt(alphas) / one_minus_alpha_bars
        )

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_bars", alpha_bars)
        self.register_buffer("sqrt_alpha_bars", torch.sqrt(alpha_bars))
        self.register_buffer(
            "sqrt_one_minus_alpha_bars", torch.sqrt(1.0 - alpha_bars)
        )

        # All t -> t-1 coefficients needed by a future reverse sampler.
        self.register_buffer("alpha_bars_prev", alpha_bars_prev)
        self.register_buffer("sqrt_alpha_bars_prev", torch.sqrt(alpha_bars_prev))
        self.register_buffer(
            "sqrt_one_minus_alpha_bars_prev", torch.sqrt(1.0 - alpha_bars_prev)
        )
        self.register_buffer("posterior_variance", posterior_variance)
        self.register_buffer(
            "posterior_log_variance",
            torch.log(posterior_variance.clamp_min(1e-20)),
        )
        self.register_buffer("posterior_mean_coef1", posterior_mean_coef1)
        self.register_buffer("posterior_mean_coef2", posterior_mean_coef2)

    @property
    def alpha(self) -> Tensor:
        return self.alphas

    @property
    def alpha_bar(self) -> Tensor:
        return self.alpha_bars

    @property
    def sqrt_alpha_bar(self) -> Tensor:
        return self.sqrt_alpha_bars

    @property
    def sqrt_one_minus_alpha_bar(self) -> Tensor:
        return self.sqrt_one_minus_alpha_bars

    def _validate_timesteps(
        self,
        timesteps: Tensor,
        batch_size: int | None = None,
    ) -> Tensor:
        if timesteps.ndim != 1:
            raise ValueError(
                "timesteps must have shape [B] with one integer per batch item; "
                f"got shape {tuple(timesteps.shape)}"
            )
        if timesteps.numel() == 0:
            raise ValueError("timesteps must contain at least one batch item")

        integer_dtypes = {
            torch.uint8,
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
        }
        if timesteps.dtype not in integer_dtypes:
            raise TypeError(
                "timesteps must use an integer dtype; "
                f"got {timesteps.dtype}"
            )
        if batch_size is not None and timesteps.shape[0] != batch_size:
            raise ValueError(
                "timesteps length must equal the batch size: "
                f"got {timesteps.shape[0]} timesteps for batch size {batch_size}"
            )
        if torch.any(timesteps < 0).item() or torch.any(
            timesteps >= self.num_timesteps
        ).item():
            values = timesteps.detach().cpu().tolist()
            raise ValueError(
                f"all timesteps must satisfy 0 <= t < {self.num_timesteps}; "
                f"received {values}"
            )
        return timesteps.long()

    def extract(
        self,
        values: Tensor,
        timesteps: Tensor,
        target_shape: Sequence[int] | None = None,
    ) -> Tensor:
        """Index a per-step tensor and reshape scales to [B, 1, ...]."""
        if not isinstance(values, Tensor):
            raise TypeError("values must be a torch.Tensor")
        if values.ndim != 1 or values.shape[0] != self.num_timesteps:
            raise ValueError(
                "values must contain exactly one entry per timestep; "
                f"expected shape [{self.num_timesteps}], got {tuple(values.shape)}"
            )
        if not isinstance(timesteps, Tensor):
            raise TypeError("timesteps must be a torch.Tensor with shape [B]")

        time_indices = self._validate_timesteps(timesteps)
        selected = values[time_indices.to(device=values.device)]
        if target_shape is None:
            return selected

        shape = tuple(target_shape)
        if not shape:
            raise ValueError("target_shape must have at least one dimension")
        if shape[0] != time_indices.shape[0]:
            raise ValueError(
                "target_shape[0] must equal the number of timesteps: "
                f"got {shape[0]} and {time_indices.shape[0]}"
            )
        return selected.reshape(time_indices.shape[0], *([1] * (len(shape) - 1)))

    def q_sample(
        self,
        x_0: Tensor,
        t: Tensor,
        noise: Tensor | None = None,
    ) -> Tensor:
        """Sample x_t = sqrt(alpha_bar[t]) x_0 + sqrt(1-alpha_bar[t]) noise."""
        if not isinstance(x_0, Tensor):
            raise TypeError("x_0 must be a torch.Tensor")
        if not x_0.is_floating_point():
            raise TypeError(f"x_0 must have a floating dtype, got {x_0.dtype}")
        if x_0.ndim == 0:
            raise ValueError("x_0 must include a leading batch dimension")
        if not isinstance(t, Tensor):
            raise TypeError("t must be a torch.Tensor with shape [B]")

        timesteps = t.to(device=x_0.device)
        self._validate_timesteps(timesteps, batch_size=x_0.shape[0])

        if noise is None:
            noise = torch.randn_like(x_0)
        else:
            if not isinstance(noise, Tensor):
                raise TypeError("noise must be a torch.Tensor or None")
            if not noise.is_floating_point():
                raise TypeError(
                    f"noise must have a floating dtype, got {noise.dtype}"
                )
            if noise.shape != x_0.shape:
                raise ValueError(
                    f"noise shape must match x_0 shape {tuple(x_0.shape)}; "
                    f"got {tuple(noise.shape)}"
                )
            if noise.dtype != x_0.dtype:
                raise TypeError(
                    f"noise dtype must match x_0 dtype {x_0.dtype}; "
                    f"got {noise.dtype}"
                )
            if noise.device != x_0.device:
                raise ValueError(
                    f"noise device must match x_0 device {x_0.device}; "
                    f"got {noise.device}"
                )

        sqrt_alpha_bar = self.extract(
            self.sqrt_alpha_bars,
            timesteps,
            x_0.shape,
        ).to(device=x_0.device, dtype=x_0.dtype)
        sqrt_one_minus_alpha_bar = self.extract(
            self.sqrt_one_minus_alpha_bars,
            timesteps,
            x_0.shape,
        ).to(device=x_0.device, dtype=x_0.dtype)
        return sqrt_alpha_bar * x_0 + sqrt_one_minus_alpha_bar * noise
