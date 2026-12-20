# mini-ddpm 源码逐段讲解

本文按实际运行顺序讲解提交包中的 PyTorch 源码。代码块来自仓库当前文件，
不是重新编写的示例。建议先看第 1 节的数据流，再按模块顺序阅读。

## 1. 先理解整套程序

```text
MNIST 图片 [B,1,32,32]
        |
        +--> data.py 预处理与 DataLoader
        |
        v
随机时间步 t [B] + 随机噪声 epsilon
        |
        +--> diffusion.q_sample()
        |
        v
加噪图片 x_t [B,1,32,32]
        |
        +--> UNet(x_t, t[, label])
        |
        v
预测噪声 epsilon_hat [B,1,32,32]
        |
        +--> MSE(epsilon_hat, epsilon)
        +--> backward + AdamW
```

训练只让网络学习“图中的噪声是什么”。正式生成时从纯噪声开始，
反复调用同一个 U-Net 去估计噪声，再逐步去掉它，最后得到数字图像。

### 张量形状速查

| 变量 | 形状 | 含义 |
|---|---|---|
| `images` / `x_0` | `[B,1,32,32]` | B 张单通道 MNIST 图片 |
| `timesteps` | `[B]` | 每张图对应的整数时间步 |
| `noise` | `[B,1,32,32]` | 与图像同形状的高斯噪声 |
| `predicted_noise` | `[B,1,32,32]` | U-Net 的噪声预测 |
| `loss` | 标量 | 预测噪声与真实噪声的 MSE |

### 推荐阅读顺序

1. `data.py`：图片如何变成张量。
2. `diffusion.py`：beta、alpha_bar 和加噪公式。
3. `unet.py`：网络如何接收图片和时间步。
4. `train.py`：一次训练步骤和完整训练循环。
5. `sample.py`：训练后的反向生成。
6. 其余文件：可视化、对比实验和诊断。

运行入口：

```powershell
python -m pytest -q
python -m src.unet --check
python -m src.train --epochs 16 --batch-size 32 --learning-rate 0.0002 --seed 2026 --save-dir artifacts/formal_cpu_b32_16ep --device cpu
python -m src.sample --checkpoint artifacts/formal_cpu_b32_16ep/checkpoints/best.pt --steps 1000 --grid 8 --seed 123 --output artifacts/samples/reproduced.png --device cpu
```

## 2. `src/__init__.py` - 包入口与惰性导出

定义 `src` 包的公开对象。这里使用惰性导入，避免 `python -m src.unet` 这类命令在执行前重复导入模块。

**导入与常量。** 这些语句准备依赖、文件路径和全局配置。

```python
"""Core modules for the mini DDPM project."""

__all__ = ["DiffusionSchedule", "UNet", "get_mnist_dataloaders"]
```

### __getattr__

**这段代码做什么：** 当外部访问 `src.UNet`、`src.DiffusionSchedule` 或 `src.get_mnist_dataloaders` 时才导入对应模块。这样既保留简洁的导入接口，又避免包初始化阶段提前加载 `src.unet`。

源码位置：`src/__init__.py:6-19`

```python
def __getattr__(name: str):
    if name == "DiffusionSchedule":
        from .diffusion import DiffusionSchedule

        return DiffusionSchedule
    if name == "UNet":
        from .unet import UNet

        return UNet
    if name == "get_mnist_dataloaders":
        from .data import get_mnist_dataloaders

        return get_mnist_dataloaders
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
```

## 3. `src/data.py` - 数据加载

把 MNIST 图像转换为 `[B, 1, 32, 32]` 的 float32 张量，并提供可复现的 DataLoader。

**导入与常量。** 这些语句准备依赖、文件路径和全局配置。

```python
"""MNIST dataset and DataLoader utilities for DDPM training."""

from pathlib import Path
from typing import Any, Literal

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT / "artifacts" / "data"
IMAGE_SIZE = 32
```

### build_mnist_transform

**这段代码做什么：** `ToTensor` 把 0-255 的灰度图变成 `[0,1]`；`Normalize(0.5, 0.5)` 将其映射到 `[-1,1]`；`Pad(2)` 在上下左右各补 2 像素，使 28x28 变成 32x32。

源码位置：`src/data.py:16-24`

```python
def build_mnist_transform() -> transforms.Compose:
    """Convert MNIST to float32 in [-1, 1] and zero-pad 28x28 to 32x32."""
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5,), std=(0.5,)),
            transforms.Pad(padding=2, fill=0),
        ]
    )
```

### create_mnist_dataset

**这段代码做什么：** 检查 split 只能是 train/test，创建数据目录，然后返回带统一变换的 `torchvision.datasets.MNIST`。`download=True` 时数据会下载到 `artifacts/data/`，模型权重不会下载。

源码位置：`src/data.py:27-44`

```python
def create_mnist_dataset(
    split: Literal["train", "test"],
    data_dir: str | Path = DEFAULT_DATA_DIR,
    *,
    download: bool = True,
) -> datasets.MNIST:
    """Create one transformed MNIST split."""
    if split not in {"train", "test"}:
        raise ValueError("split must be either 'train' or 'test'")

    root = Path(data_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    return datasets.MNIST(
        root=str(root),
        train=split == "train",
        download=download,
        transform=build_mnist_transform(),
    )
```

### create_data_loader

**这段代码做什么：** 先检查 batch、worker 和 seed 参数；再创建局部 `torch.Generator`。把这个 generator 传给 DataLoader，可以稳定控制每个 epoch 的打乱顺序。`persistent_workers` 仅在 `num_workers > 0` 时启用，避免 Windows 上的不兼容参数。

源码位置：`src/data.py:47-76`

```python
def create_data_loader(
    dataset: Dataset[Any],
    *,
    batch_size: int,
    num_workers: int,
    seed: int,
    shuffle: bool,
    drop_last: bool = False,
    pin_memory: bool = False,
) -> DataLoader:
    """Build a CPU/Windows-safe loader with a local deterministic generator."""
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")
    if not isinstance(num_workers, int) or isinstance(num_workers, bool) or num_workers < 0:
        raise ValueError(f"num_workers must be a non-negative integer, got {num_workers!r}")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise TypeError(f"seed must be an integer, got {type(seed).__name__}")

    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        generator=generator,
        persistent_workers=num_workers > 0,
    )
```

### get_mnist_dataloaders

**这段代码做什么：** 分别建立训练集和测试集。训练 loader 打乱样本，测试 loader 不打乱；两者都返回每个 batch 的 `(images, labels)`。

源码位置：`src/data.py:79-104`

```python
def get_mnist_dataloaders(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    *,
    batch_size: int = 64,
    num_workers: int = 0,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader]:
    """Return deterministic training and test MNIST loaders."""
    train_dataset = create_mnist_dataset("train", data_dir)
    test_dataset = create_mnist_dataset("test", data_dir)

    train_loader = create_data_loader(
        train_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        seed=seed,
        shuffle=True,
    )
    test_loader = create_data_loader(
        test_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        seed=seed,
        shuffle=False,
    )
    return train_loader, test_loader
```

## 4. `src/diffusion.py` - 扩散调度与前向加噪

计算线性 beta、alpha、alpha_bar、闭式一步加噪和反向采样所需的后验系数。

**导入与常量。** 这些语句准备依赖、文件路径和全局配置。

```python
"""Linear-noise DDPM forward process."""

from collections.abc import Sequence

import torch
from torch import Tensor, nn
```

### DiffusionSchedule

**这段代码做什么：** 这个类把所有与时间有关的标量预先算成向量。输入时间步后，用索引提取对应的系数，并广播到 `[B,1,1,1]`，再与 `[B,C,H,W]` 图像相乘。

源码位置：`src/diffusion.py:9-226`

```python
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
```

#### __init__

**这段代码做什么：** 首先用 `torch.linspace` 生成从 1e-4 到 0.02 的 betas；`alphas=1-betas`，`alpha_bars` 用 `cumprod` 连乘得到。随后计算标准 posterior 的均值系数和方差。`register_buffer` 使这些值可以随模型 `.to(device)` 迁移，但不会被 Adam 当作可训练参数。

源码位置：`src/diffusion.py:12-82`

```python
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
```

#### alpha

**这段代码做什么：** 提供单数形式的只读别名，等价于 `alphas`。

源码位置：`src/diffusion.py:85-86`

```python
def alpha(self) -> Tensor:
        return self.alphas
```

#### alpha_bar

**这段代码做什么：** 提供 `alpha_bars` 的只读别名。

源码位置：`src/diffusion.py:89-90`

```python
def alpha_bar(self) -> Tensor:
        return self.alpha_bars
```

#### sqrt_alpha_bar

**这段代码做什么：** 返回每个时间步的平方根系数。

源码位置：`src/diffusion.py:93-94`

```python
def sqrt_alpha_bar(self) -> Tensor:
        return self.sqrt_alpha_bars
```

#### sqrt_one_minus_alpha_bar

**这段代码做什么：** 返回 sqrt(1-alpha_bar)，用于把纯噪声缩放到当前时间步。

源码位置：`src/diffusion.py:97-98`

```python
def sqrt_one_minus_alpha_bar(self) -> Tensor:
        return self.sqrt_one_minus_alpha_bars
```

#### _validate_timesteps

**这段代码做什么：** 检查 t 必须是一维整数张量，长度等于 batch，并且范围在 `[0,T-1]`。提前给出明确错误，避免张量索引越界后出现难以理解的异常。

源码位置：`src/diffusion.py:100-138`

```python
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
```

#### extract

**这段代码做什么：** 根据 `timesteps` 从长度为 T 的系数向量中取值，并把形状从 `[B]` 变成 `[B,1,1,1]`，以便广播到整幅图像。

源码位置：`src/diffusion.py:140-170`

```python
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
```

#### q_sample

**这段代码做什么：** 这是前向过程的核心：`x_t = sqrt(alpha_bar[t]) * x_0 + sqrt(1-alpha_bar[t]) * noise`。如果没有传 noise，就用 `randn_like` 生成。函数还会检查 noise 的形状、dtype 和设备是否与 x0 一致。

源码位置：`src/diffusion.py:172-226`

```python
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
```

## 5. `src/unet.py` - 噪声预测 U-Net

实现正弦时间嵌入、残差块、Attention、U-Net 前向以及参数量检查。

**导入与常量。** 这些语句准备依赖、文件路径和全局配置。

```python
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
```

### _num_groups

**这段代码做什么：** GroupNorm 要求通道数能被组数整除。这里从最多 8 组向下寻找可整除的组数。

源码位置：`src/unet.py:23-27`

```python
def _num_groups(channels: int, requested_groups: int = 8) -> int:
    groups = min(channels, requested_groups)
    while channels % groups != 0:
        groups -= 1
    return groups
```

### SinusoidalTimeEmbedding

**这段代码做什么：** 把整数时间步映射为不同频率的 sin/cos 向量，使网络能够区分 t=0、t=500 等不同噪声程度。

源码位置：`src/unet.py:30-57`

```python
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
```

#### __init__

**这段代码做什么：** 预先计算一组指数递减频率，并作为非持久 buffer 保存；这些频率不是模型需要学习的参数。

源码位置：`src/unet.py:33-49`

```python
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
```

#### forward

**这段代码做什么：** 输入 `[B]` 时间步，先扩展为 `[B,1]` 与频率相乘，再拼接 sin 和 cos，输出 `[B,embedding_dim]`。

源码位置：`src/unet.py:51-57`

```python
def forward(self, timesteps: Tensor) -> Tensor:
        angles = (
            timesteps.to(dtype=self.frequencies.dtype).unsqueeze(1)
            * self.frequencies.unsqueeze(0)
        )
        embedding = torch.cat((torch.sin(angles), torch.cos(angles)), dim=1)
        return embedding[:, : self.embedding_dim]
```

### ResidualBlock

**这段代码做什么：** U-Net 的基本卷积单元。它先用 GroupNorm 和 SiLU 规范化特征，再执行卷积，把时间向量加到特征图上，最后通过残差连接保留原信息。

源码位置：`src/unet.py:60-101`

```python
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
```

#### __init__

**这段代码做什么：** 创建两层卷积。`time_projection` 把时间向量映射到当前特征通道数；输入输出通道不同时，用 1x1 卷积调整 skip connection 的通道。

源码位置：`src/unet.py:63-95`

```python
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
```

#### forward

**这段代码做什么：** 时间向量形状为 `[B,C]`，插入两个单例维度后变成 `[B,C,1,1]`，再广播加到 `[B,C,H,W]` 的卷积特征上。最后加上 skip 分支。

源码位置：`src/unet.py:97-101`

```python
def forward(self, x: Tensor, time_embedding: Tensor) -> Tensor:
        hidden = self.conv1(F.silu(self.norm1(x)))
        hidden = hidden + self.time_projection(time_embedding)[:, :, None, None]
        hidden = self.conv2(F.silu(self.norm2(hidden)))
        return hidden + self.skip_connection(x)
```

### SelfAttention2d

**这段代码做什么：** 在最低分辨率的 8x8 特征上计算空间注意力，让不同位置之间交换信息。实现是单头注意力，开销远小于在高分辨率层做全局注意力。

源码位置：`src/unet.py:104-124`

```python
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
```

#### __init__

**这段代码做什么：** 1x1 卷积一次性产生 Q、K、V，再通过另一个 1x1 卷积投影回原通道数。

源码位置：`src/unet.py:107-112`

```python
def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(_num_groups(channels), channels)
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1)
        self.projection = nn.Conv2d(channels, channels, kernel_size=1)
        self.scale = channels**-0.5
```

#### forward

**这段代码做什么：** 将空间位置展平为 N=H*W，计算 `softmax(QK^T/sqrt(C))`，再乘 V，最后恢复为 `[B,C,H,W]` 并加上残差输入。

源码位置：`src/unet.py:114-124`

```python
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
```

### UNet

**这段代码做什么：** 完整的三层条件 U-Net：32x32 → 16x16 → 8x8，再逐层上采样回 32x32。编码器每层的特征通过 skip connection 送给解码器。

源码位置：`src/unet.py:127-438`

```python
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
```

#### __init__

**这段代码做什么：** 设置通道层级 `(32,64,128)`、时间和类别嵌入、输入卷积、编码器、中间 Attention、上采样器和输出卷积。输出卷积初始化为 0，所以未训练模型一开始预测 0，训练初期的 MSE 接近 1。

源码位置：`src/unet.py:130-284`

```python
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
```

#### _prepare_class_labels

**这段代码做什么：** 无条件模型禁止传入类别；条件模型在 labels 为 None 时自动使用 null class。有标签时检查 shape `[B]`、整数 dtype 和范围。索引 num_classes 保留给内部 null class，不属于用户输入的数字类别。

源码位置：`src/unet.py:286-332`

```python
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
```

#### embed_class_labels

**这段代码做什么：** 把整数类别查表成 64 维 embedding，再投影到 128 维时间空间，供前向时的条件融合使用。

源码位置：`src/unet.py:334-344`

```python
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
```

#### _prepare_timesteps

**这段代码做什么：** 检查 timestep 的形状 `[B]`、整数 dtype、batch 长度和 `[0,999]` 范围。

源码位置：`src/unet.py:346-377`

```python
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
```

#### forward

**这段代码做什么：** 先检查输入 `[B,1,32,32]`，生成时间和可选类别嵌入。然后依次经过三个编码层、最低层 Attention 和两个解码层。每次上采样后把对应编码特征拼接到通道维度，最后输出 `[B,1,32,32]` 的噪声预测。

源码位置：`src/unet.py:379-438`

```python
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
```

### count_trainable_parameters

**这段代码做什么：** 遍历所有 `requires_grad=True` 的参数，把元素总数相加。

源码位置：`src/unet.py:441-443`

```python
def count_trainable_parameters(model: nn.Module) -> int:
    """Return the total number of parameters requiring gradients."""
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
```

### validate_parameter_budget

**这段代码做什么：** 如果参数量达到 5,000,000 就抛出错误，因此上限条件是严格的 `< 5M`。

源码位置：`src/unet.py:446-457`

```python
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
```

### parse_args

**这段代码做什么：** 解析 U-Net 命令行参数：只做参数量检查或 CPU 单步基准。

源码位置：`src/unet.py:460-476`

```python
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
```

### _print_parameter_count

**这段代码做什么：** 打印并校验当前 U-Net 的实际可训练参数量。

源码位置：`src/unet.py:479-484`

```python
def _print_parameter_count(model: nn.Module) -> int:
    parameter_count = validate_parameter_budget(model)
    print(f"trainable_parameters={parameter_count:,}")
    print(f"parameter_budget={MAX_TRAINABLE_PARAMETERS:,}")
    print("parameter_budget_ok=True")
    return parameter_count
```

### _run_cpu_benchmark

**这段代码做什么：** 创建 batch=16 的随机输入，先预热一次前向，再分别计时一次前向和反向。结果写入 JSON，用于估计 CPU 训练成本。

源码位置：`src/unet.py:487-538`

```python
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
```

### main

**这段代码做什么：** 根据 `--check` 或 `--benchmark` 执行参数检查或 CPU 基准。

源码位置：`src/unet.py:541-551`

```python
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
```

**程序入口。** 只有直接执行模块时才调用 `main()`；被 import 时不会自动运行训练或采样。

```python
if __name__ == "__main__":
    main()
```

## 6. `src/train.py` - 训练入口

按 epoch 和 batch 训练噪声预测器，写入日志、生成预览、保存 latest/best 检查点并支持恢复。

**导入与常量。** 这些语句准备依赖、文件路径和全局配置。

```python
"""Train the mini DDPM noise predictor on MNIST."""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import random
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import Subset

from src.data import (
    DEFAULT_DATA_DIR,
    create_data_loader,
    create_mnist_dataset,
)
from src.diffusion import DiffusionSchedule
from src.sample import save_sample_grid, spaced_sample
from src.unet import (
    IMAGE_SHAPE,
    MAX_TRAINABLE_PARAMETERS,
    UNet,
    count_trainable_parameters,
    validate_parameter_budget,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SAVE_DIR = PROJECT_ROOT / "artifacts"
METRIC_FIELDS = [
    "timestamp_utc",
    "epoch",
    "batch",
    "global_step",
    "samples_seen",
    "loss",
    "learning_rate",
    "batch_seconds",
    "elapsed_seconds",
]


@dataclass
```

### TrainingStep

**这段代码做什么：** 一次训练步骤的返回值，包含 loss、加噪图、预测噪声、目标噪声、时间步和可选类别标签。主要用于测试和诊断，训练主循环主要使用 loss。

源码位置：`src/train.py:56-64`

```python
class TrainingStep:
    """Values produced by one optimization step."""

    loss: Tensor
    x_t: Tensor
    predicted_noise: Tensor
    target_noise: Tensor
    timesteps: Tensor
    used_class_labels: Tensor | None = None
```

### set_random_seed

**这段代码做什么：** 同时设置 Python 和 PyTorch 的随机种子；若 CUDA 可用，也设置所有 CUDA 设备。

源码位置：`src/train.py:67-74`

```python
def set_random_seed(seed: int) -> None:
    """Seed Python and all available PyTorch devices."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
```

### train_step

**这段代码做什么：** 这是训练循环的核心。它读取 x0，生成随机 t 和噪声 epsilon，调用 `q_sample` 得到 x_t，再让 U-Net 预测 epsilon。条件模式下可根据 label_dropout 把部分标签替换为 null class。最后计算 MSE，执行 zero_grad、backward 和 optimizer.step。

源码位置：`src/train.py:77-156`

```python
def train_step(
    model: UNet,
    schedule: DiffusionSchedule,
    optimizer: torch.optim.Optimizer,
    x_0: Tensor,
    class_labels: Tensor | None = None,
    label_dropout: float = 0.0,
) -> TrainingStep:
    """Run one DDPM noise-prediction forward, loss, backward, and update."""
    if x_0.ndim != 4 or tuple(x_0.shape[1:]) != IMAGE_SHAPE:
        raise ValueError(
            f"x_0 must have shape [B, 1, 32, 32], got {tuple(x_0.shape)}"
        )
    if not 0.0 <= label_dropout <= 1.0:
        raise ValueError(f"label_dropout must be in [0, 1], got {label_dropout}")
    if label_dropout > 0.0 and model.num_classes == 0:
        raise ValueError("label_dropout requires a class-conditional model")

    device = next(model.parameters()).device
    x_0 = x_0.to(device=device, dtype=torch.float32, non_blocking=True)
    used_class_labels = None
    if model.num_classes > 0:
        if class_labels is None:
            raise ValueError("class_labels are required for conditional training")
        used_class_labels = class_labels.to(device=device, dtype=torch.long)
        if used_class_labels.ndim != 1 or used_class_labels.shape[0] != x_0.shape[0]:
            raise ValueError(
                "class_labels must have shape [B] matching x_0; "
                f"got {tuple(used_class_labels.shape)}"
            )
        if torch.any(used_class_labels < 0).item() or torch.any(
            used_class_labels >= model.num_classes
        ).item():
            raise ValueError(
                f"class_labels must be in [0, {model.num_classes - 1}]"
            )
        if label_dropout > 0.0:
            dropped = torch.rand(x_0.shape[0], device=device) < label_dropout
            used_class_labels = torch.where(
                dropped,
                torch.full_like(used_class_labels, model.null_class_index),
                used_class_labels,
            )
    noise = torch.randn_like(x_0)
    timesteps = torch.randint(
        0,
        schedule.num_timesteps,
        (x_0.shape[0],),
        device=device,
        dtype=torch.long,
    )
    noisy_images = schedule.q_sample(x_0, timesteps, noise)

    optimizer.zero_grad(set_to_none=True)
    if model.num_classes > 0:
        predicted_noise = model(
            noisy_images,
            timesteps,
            class_labels=used_class_labels,
        )
    else:
        predicted_noise = model(noisy_images, timesteps)
    loss = F.mse_loss(predicted_noise, noise)
    if not torch.isfinite(loss):
        raise RuntimeError(f"non-finite training loss: {loss.item()}")
    loss.backward()
    optimizer.step()

    return TrainingStep(
        loss=loss.detach(),
        x_t=noisy_images.detach(),
        predicted_noise=predicted_noise.detach(),
        target_noise=noise.detach(),
        timesteps=timesteps.detach(),
        used_class_labels=(
            used_class_labels.detach()
            if used_class_labels is not None
            else None
        ),
    )
```

### save_checkpoint

**这段代码做什么：** 保存模型、优化器、扩散调度、配置、随机数状态、step、最佳 loss 等。先写临时文件再原子替换，避免中断时留下半写入检查点。

源码位置：`src/train.py:159-203`

```python
def save_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    schedule: DiffusionSchedule,
    config: dict[str, Any],
    epoch: int,
    resume_epoch: int,
    global_step: int,
    samples_seen: int,
    best_loss: float,
) -> Path:
    """Atomically save a complete resumable training checkpoint."""
    checkpoint_path = Path(path).expanduser().resolve()
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": 1,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "schedule_state_dict": schedule.state_dict(),
        "config": config,
        "seed": config["seed"],
        "epoch": epoch,
        "resume_epoch": resume_epoch,
        "global_step": global_step,
        "samples_seen": samples_seen,
        "best_loss": best_loss,
        "rng_state": {
            "python": random.getstate(),
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": (
                torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            ),
        },
        "environment": {
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
        },
    }
    temporary_path = checkpoint_path.with_name(checkpoint_path.name + ".tmp")
    torch.save(payload, temporary_path)
    temporary_path.replace(checkpoint_path)
    return checkpoint_path
```

### load_checkpoint

**这段代码做什么：** 严格恢复模型、优化器、调度器、计数器和 RNG 状态。恢复到同一随机状态有助于继续训练和复现。

源码位置：`src/train.py:206-250`

```python
def load_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    schedule: DiffusionSchedule,
    map_location: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Restore model, optimizer, schedule, counters, and RNG state."""
    checkpoint_path = Path(path).expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint_path}")
    payload = torch.load(
        checkpoint_path,
        map_location=map_location,
        weights_only=False,
    )
    required_keys = {
        "model_state_dict",
        "optimizer_state_dict",
        "schedule_state_dict",
        "config",
        "resume_epoch",
        "global_step",
        "samples_seen",
        "best_loss",
    }
    missing = required_keys.difference(payload)
    if missing:
        raise ValueError(
            "checkpoint is missing required fields: " + ", ".join(sorted(missing))
        )

    model.load_state_dict(payload["model_state_dict"], strict=True)
    optimizer.load_state_dict(payload["optimizer_state_dict"])
    schedule.load_state_dict(payload["schedule_state_dict"], strict=True)

    rng_state = payload.get("rng_state", {})
    if "python" in rng_state:
        random.setstate(rng_state["python"])
    if "torch_cpu" in rng_state:
        torch.set_rng_state(rng_state["torch_cpu"])
    if torch.cuda.is_available() and rng_state.get("torch_cuda") is not None:
        torch.cuda.set_rng_state_all(rng_state["torch_cuda"])
    return payload
```

### initialize_model_from_checkpoint

**这段代码做什么：** 用于给条件模型初始化无条件权重。它允许缺少新增的类别层，但拒绝其它不匹配的参数键。

源码位置：`src/train.py:253-273`

```python
def initialize_model_from_checkpoint(
    model: UNet,
    checkpoint_path: str | Path,
) -> None:
    """Initialize common weights while allowing new class-conditioning layers."""
    path = Path(checkpoint_path).expanduser().resolve()
    payload = torch.load(path, map_location="cpu", weights_only=False)
    state_dict = payload.get("model_state_dict", payload)
    incompatible = model.load_state_dict(state_dict, strict=False)
    allowed_missing = {
        "class_embedding.weight",
        "class_projection.weight",
        "class_projection.bias",
    }
    unexpected_missing = set(incompatible.missing_keys) - allowed_missing
    if incompatible.unexpected_keys or unexpected_missing:
        raise RuntimeError(
            "checkpoint is incompatible with target model: "
            f"missing={sorted(unexpected_missing)}, "
            f"unexpected={sorted(incompatible.unexpected_keys)}"
        )
```

### write_csv_header

**这段代码做什么：** 创建 CSV 表头；新实验开始时使用。

源码位置：`src/train.py:276-279`

```python
def write_csv_header(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        csv.DictWriter(file, fieldnames=METRIC_FIELDS).writeheader()
```

### append_metric

**这段代码做什么：** 追加一条 loss/时间/学习率日志。

源码位置：`src/train.py:282-285`

```python
def append_metric(path: Path, values: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=METRIC_FIELDS)
        writer.writerow(values)
```

### read_metrics

**这段代码做什么：** 读取 CSV，供 loss 曲线绘制。

源码位置：`src/train.py:288-292`

```python
def read_metrics(path: Path) -> list[dict[str, float | int | str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))
```

### plot_loss_curve

**这段代码做什么：** 用 matplotlib 的无界面后端绘制 loss-vs-step 曲线，横轴是优化器步数，纵轴是噪声音素 MSE。

源码位置：`src/train.py:295-320`

```python
def plot_loss_curve(metrics_path: Path, output_path: Path) -> Path | None:
    rows = read_metrics(metrics_path)
    if not rows:
        return None

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = [int(row["global_step"]) for row in rows]
    losses = [float(row["loss"]) for row in rows]
    output_path.parent.mkdir(parents=True, exist_ok=True)

    figure, axis = plt.subplots(figsize=(7.5, 4.5))
    axis.plot(steps, losses, color="#1f77b4", linewidth=1.5)
    axis.set_title("DDPM training loss")
    axis.set_xlabel("Optimizer step")
    axis.set_ylabel("MSE noise-prediction loss")
    axis.grid(alpha=0.25)
    if all(loss > 0 for loss in losses):
        axis.set_yscale("log")
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)
    return output_path
```

### save_training_preview

**这段代码做什么：** 从当前模型权重生成固定 seed 的小网格，并追加预览记录。条件模型会接收循环类别标签；无条件模型传 None。

源码位置：`src/train.py:323-376`

```python
def save_training_preview(
    *,
    model: UNet,
    schedule: DiffusionSchedule,
    device: torch.device,
    preview_dir: Path,
    metrics_path: Path,
    global_step: int,
    loss: float,
    grid_size: int,
    sampling_steps: int,
    seed: int,
    class_labels: Tensor | None = None,
) -> tuple[Path, float]:
    """Save a deterministic sample grid and preview metadata."""
    result = spaced_sample(
        model,
        schedule,
        batch_size=grid_size * grid_size,
        num_steps=sampling_steps,
        seed=seed,
        device=device,
        stochastic=True,
        class_labels=class_labels,
    )
    output_path = preview_dir / f"preview_step_{global_step:06d}.png"
    save_sample_grid(
        result.samples,
        grid_size=grid_size,
        steps=sampling_steps,
        elapsed_seconds=result.elapsed_seconds,
        seed=seed,
        output_path=output_path,
        label=f"Training preview | optimizer step {global_step} | loss {loss:.6f}",
    )
    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "global_step": global_step,
        "training_loss": loss,
        "grid_size": grid_size,
        "sampling_steps": sampling_steps,
        "sampling_seed": seed,
        "sampling_seconds": result.elapsed_seconds,
        "class_labels": (
            class_labels.detach().cpu().tolist()
            if class_labels is not None
            else None
        ),
        "device": str(device),
        "image": str(output_path),
    }
    with metrics_path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(metadata) + "\n")
    return output_path, result.elapsed_seconds
```

### parse_args

**这段代码做什么：** 定义训练命令的全部参数，包括 epoch、batch、学习率、随机种子、数据限制、检查点间隔、日志间隔、预览、恢复路径和可选条件训练设置。

源码位置：`src/train.py:379-429`

```python
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--data-limit",
        type=int,
        default=None,
        help="randomly select at most this many training samples",
    )
    parser.add_argument("--save-dir", type=Path, default=DEFAULT_SAVE_DIR)
    parser.add_argument("--checkpoint-every", type=int, default=1000)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument(
        "--preview-every",
        type=int,
        default=0,
        help="save a sample grid and versioned checkpoint every N optimizer steps",
    )
    parser.add_argument("--preview-grid", type=int, default=4)
    parser.add_argument("--preview-steps", type=int, default=50)
    parser.add_argument("--preview-seed", type=int, default=123)
    parser.add_argument(
        "--conditional",
        action="store_true",
        help="train a 10-class MNIST conditional U-Net",
    )
    parser.add_argument("--class-embedding-dim", type=int, default=64)
    parser.add_argument("--label-dropout", type=float, default=0.0)
    parser.add_argument(
        "--init-from",
        type=Path,
        default=None,
        help="optional unconditional checkpoint from which to initialize",
    )
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="checkpoint path to restore before training",
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    return parser.parse_args()
```

### validate_args

**这段代码做什么：** 在训练开始前检查数值范围，尽早拒绝无效命令。

源码位置：`src/train.py:432-460`

```python
def validate_args(args: argparse.Namespace) -> None:
    if args.epochs <= 0:
        raise ValueError("--epochs must be positive")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    if args.learning_rate <= 0:
        raise ValueError("--learning-rate must be positive")
    if args.checkpoint_every <= 0:
        raise ValueError("--checkpoint-every must be positive")
    if args.log_every <= 0:
        raise ValueError("--log-every must be positive")
    if args.preview_every < 0:
        raise ValueError("--preview-every must be non-negative")
    if args.preview_grid <= 0:
        raise ValueError("--preview-grid must be positive")
    if args.preview_steps <= 0:
        raise ValueError("--preview-steps must be positive")
    if args.class_embedding_dim <= 0:
        raise ValueError("--class-embedding-dim must be positive")
    if not 0.0 <= args.label_dropout <= 1.0:
        raise ValueError("--label-dropout must be in [0, 1]")
    if args.label_dropout > 0.0 and not args.conditional:
        raise ValueError("--label-dropout requires --conditional")
    if args.num_workers < 0:
        raise ValueError("--num-workers must be non-negative")
    if args.data_limit is not None and args.data_limit <= 0:
        raise ValueError("--data-limit must be positive or omitted")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested, but CUDA is unavailable")
```

### select_device

**这段代码做什么：** `auto` 优先使用 CUDA，否则使用 CPU；显式请求 CUDA 但不可用时会报错。

源码位置：`src/train.py:463-466`

```python
def select_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)
```

### build_training_dataset

**这段代码做什么：** 加载训练集，可选地用固定 seed 随机抽取 data_limit 张；然后创建训练 DataLoader。测试集不参与这里的数据迭代。

源码位置：`src/train.py:469-487`

```python
def build_training_dataset(args: argparse.Namespace, device: torch.device):
    dataset = create_mnist_dataset("train", args.data_dir)
    selected_dataset = dataset
    if args.data_limit is not None and args.data_limit < len(dataset):
        generator = torch.Generator().manual_seed(args.seed)
        indices = torch.randperm(len(dataset), generator=generator)[
            : args.data_limit
        ].tolist()
        selected_dataset = Subset(dataset, indices)

    loader = create_data_loader(
        selected_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        shuffle=True,
        pin_memory=device.type == "cuda",
    )
    return selected_dataset, loader
```

### collect_git_state

**这段代码做什么：** 调用只读 git 命令收集仓库根目录、HEAD 和 status。仓库没有提交时 HEAD 为空，但仍保存工作区状态。

源码位置：`src/train.py:490-521`

```python
def collect_git_state() -> dict[str, Any]:
    """Record repository identity and working-tree state without modifying Git."""
    root = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if root.returncode != 0:
        return {"is_repository": False}

    status = subprocess.run(
        ["git", "status", "--short", "--branch"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return {
        "is_repository": True,
        "root": root.stdout.strip(),
        "head": head.stdout.strip() if head.returncode == 0 else None,
        "status": status.stdout.strip(),
    }
```

### build_run_config

**这段代码做什么：** 整理模型、数据、优化器、扩散参数和运行环境，确保配置和 seed 能随检查点保存。

源码位置：`src/train.py:524-593`

```python
def build_run_config(
    args: argparse.Namespace,
    device: torch.device,
    datasets: int,
    parameter_count: int,
) -> dict[str, Any]:
    return {
        "experiment": "mini-ddpm-mnist",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "command_line": [sys.executable, *sys.argv],
        "seed": args.seed,
        "device": str(device),
        "datasets": datasets,
        "data": {
            "name": "MNIST",
            "split": "train",
            "data_dir": str(Path(args.data_dir).resolve()),
            "data_limit": args.data_limit,
            "image_shape": list(IMAGE_SHAPE),
            "normalization": "[-1, 1], zero-padded from 28x28 to 32x32",
        },
        "training": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "optimizer": "AdamW",
            "weight_decay": 1e-4,
            "loss": "MSE(predicted_noise, sampled_noise)",
            "checkpoint_every_optimizer_steps": args.checkpoint_every,
            "log_every_optimizer_steps": args.log_every,
            "preview_every_optimizer_steps": args.preview_every,
            "preview_grid": args.preview_grid,
            "preview_sampling_steps": args.preview_steps,
            "preview_seed": args.preview_seed,
            "conditional": args.conditional,
            "label_dropout": args.label_dropout,
            "num_workers": args.num_workers,
        },
        "model": {
            "name": "UNet",
            "base_channels": 32,
            "time_embedding_dim": 128,
            "downsamples": 2,
            "low_resolution_attention": True,
            "num_classes": 10 if args.conditional else 0,
            "class_embedding_dim": args.class_embedding_dim,
            "null_class_index": 10 if args.conditional else None,
            "initialized_from": (
                str(args.init_from.resolve())
                if args.init_from is not None
                else None
            ),
            "trainable_parameters": parameter_count,
            "parameter_limit": MAX_TRAINABLE_PARAMETERS,
        },
        "diffusion": {
            "schedule": "linear",
            "num_timesteps": 1000,
            "beta_start": 1e-4,
            "beta_end": 0.02,
        },
        "environment": {
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "torch_num_threads": torch.get_num_threads(),
            "processor": platform.processor(),
            "git": collect_git_state(),
        },
    }
```

### main

**这段代码做什么：** 完整训练入口：创建目录和数据 loader，初始化模型/优化器，可选恢复或从无条件权重初始化条件模型；然后遍历 epoch 和 batch，写日志、更新 best、定期保存 latest 与 samples、最后生成 loss 曲线。

源码位置：`src/train.py:596-847`

```python
def main() -> None:
    args = parse_args()
    validate_args(args)
    set_random_seed(args.seed)
    device = select_device(args.device)

    save_dir = args.save_dir.expanduser().resolve()
    checkpoint_dir = save_dir / "checkpoints"
    log_dir = save_dir / "logs"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    latest_path = checkpoint_dir / "latest.pt"
    best_path = checkpoint_dir / "best.pt"
    metrics_path = log_dir / "train_metrics.csv"
    preview_metrics_path = log_dir / "preview_metrics.jsonl"
    preview_dir = save_dir / "samples" / "previews"
    config_path = log_dir / "train_config.json"
    loss_curve_path = log_dir / "loss_curve.png"

    dataset, train_loader = build_training_dataset(args, device)
    model = UNet(
        num_classes=10 if args.conditional else 0,
        class_embedding_dim=args.class_embedding_dim,
    ).to(device)
    if args.init_from is not None:
        if not args.conditional:
            raise ValueError("--init-from is only supported with --conditional")
        initialize_model_from_checkpoint(model, args.init_from)
    schedule = DiffusionSchedule().to(device)
    parameter_count = validate_parameter_budget(model)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=1e-4,
    )
    config = build_run_config(args, device, len(dataset), parameter_count)

    global_step = 0
    samples_seen = 0
    best_loss = math.inf
    start_epoch = 0
    if args.resume is not None:
        payload = load_checkpoint(
            args.resume,
            model=model,
            optimizer=optimizer,
            schedule=schedule,
            map_location=device,
        )
        global_step = int(payload["global_step"])
        samples_seen = int(payload["samples_seen"])
        best_loss = float(payload["best_loss"])
        start_epoch = int(payload["resume_epoch"])
        config["resume"] = {
            "checkpoint": str(Path(args.resume).resolve()),
            "resume_epoch": start_epoch,
            "previous_global_step": global_step,
        }

    config_path.write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    if args.resume is None:
        write_csv_header(metrics_path)
        preview_metrics_path.parent.mkdir(parents=True, exist_ok=True)
        preview_metrics_path.write_text("", encoding="utf-8")
    elif not metrics_path.exists():
        write_csv_header(metrics_path)

    print(f"device={device}")
    print(f"samples={len(dataset)} batches_per_epoch={len(train_loader)}")
    print(f"trainable_parameters={parameter_count:,}")
    print(f"start_epoch={start_epoch + 1 if start_epoch < args.epochs else args.epochs}")
    print(f"checkpoint_dir={checkpoint_dir}")
    print(f"log_dir={log_dir}")

    run_started = time.perf_counter()
    current_epoch = start_epoch
    try:
        for epoch in range(start_epoch, args.epochs):
            current_epoch = epoch
            train_loader.generator.manual_seed(args.seed + epoch)
            print(f"epoch {epoch + 1}/{args.epochs}")

            for batch_index, (images, batch_labels) in enumerate(train_loader):
                batch_started = time.perf_counter()
                step = train_step(
                    model,
                    schedule,
                    optimizer,
                    images,
                    class_labels=(
                        batch_labels if args.conditional else None
                    ),
                    label_dropout=args.label_dropout,
                )
                batch_seconds = time.perf_counter() - batch_started
                global_step += 1
                samples_seen += images.shape[0]
                loss_value = float(step.loss.item())

                is_last_batch = batch_index + 1 == len(train_loader)
                should_log = (
                    global_step % args.log_every == 0
                    or is_last_batch
                )
                if should_log:
                    record = {
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                        "epoch": epoch + 1,
                        "batch": batch_index + 1,
                        "global_step": global_step,
                        "samples_seen": samples_seen,
                        "loss": loss_value,
                        "learning_rate": optimizer.param_groups[0]["lr"],
                        "batch_seconds": batch_seconds,
                        "elapsed_seconds": time.perf_counter() - run_started,
                    }
                    append_metric(metrics_path, record)
                    print(
                        f"step={global_step} epoch={epoch + 1} "
                        f"batch={batch_index + 1}/{len(train_loader)} "
                        f"loss={loss_value:.6f} "
                        f"batch_seconds={batch_seconds:.4f}"
                    )
                    if loss_value < best_loss:
                        best_loss = loss_value
                        save_checkpoint(
                            best_path,
                            model=model,
                            optimizer=optimizer,
                            schedule=schedule,
                            config=config,
                            epoch=epoch,
                            resume_epoch=epoch,
                            global_step=global_step,
                            samples_seen=samples_seen,
                            best_loss=best_loss,
                        )

                if global_step % args.checkpoint_every == 0:
                    save_checkpoint(
                        latest_path,
                        model=model,
                        optimizer=optimizer,
                        schedule=schedule,
                        config=config,
                        epoch=epoch,
                        resume_epoch=epoch,
                        global_step=global_step,
                        samples_seen=samples_seen,
                        best_loss=best_loss,
                    )

                is_final_step = is_last_batch and epoch == args.epochs - 1
                should_preview = (
                    args.preview_every > 0
                    and (
                        global_step % args.preview_every == 0
                        or is_final_step
                    )
                )
                if should_preview:
                    preview_path, preview_seconds = save_training_preview(
                        model=model,
                        schedule=schedule,
                        device=device,
                        preview_dir=preview_dir,
                        metrics_path=preview_metrics_path,
                        global_step=global_step,
                        loss=loss_value,
                        grid_size=args.preview_grid,
                        sampling_steps=args.preview_steps,
                        seed=args.preview_seed,
                        class_labels=(
                            (
                                torch.arange(
                                    args.preview_grid**2,
                                    device=device,
                                )
                                % model.num_classes
                            )
                            if model.num_classes > 0
                            else None
                        ),
                    )
                    save_checkpoint(
                        checkpoint_dir / f"step_{global_step:06d}.pt",
                        model=model,
                        optimizer=optimizer,
                        schedule=schedule,
                        config=config,
                        epoch=epoch,
                        resume_epoch=epoch,
                        global_step=global_step,
                        samples_seen=samples_seen,
                        best_loss=best_loss,
                    )
                    print(
                        f"preview step={global_step} "
                        f"sampling_seconds={preview_seconds:.4f} "
                        f"image={preview_path}"
                    )

            save_checkpoint(
                latest_path,
                model=model,
                optimizer=optimizer,
                schedule=schedule,
                config=config,
                epoch=epoch,
                resume_epoch=epoch + 1,
                global_step=global_step,
                samples_seen=samples_seen,
                best_loss=best_loss,
            )
    except KeyboardInterrupt:
        save_checkpoint(
            latest_path,
            model=model,
            optimizer=optimizer,
            schedule=schedule,
            config=config,
            epoch=current_epoch,
            resume_epoch=current_epoch,
            global_step=global_step,
            samples_seen=samples_seen,
            best_loss=best_loss,
        )
        plot_loss_curve(metrics_path, loss_curve_path)
        print(f"Interrupted. Resume from {latest_path}", file=sys.stderr)
        raise

    save_checkpoint(
        latest_path,
        model=model,
        optimizer=optimizer,
        schedule=schedule,
        config=config,
        epoch=max(args.epochs - 1, 0),
        resume_epoch=args.epochs,
        global_step=global_step,
        samples_seen=samples_seen,
        best_loss=best_loss,
    )
    curve = plot_loss_curve(metrics_path, loss_curve_path)
    print(f"latest_checkpoint={latest_path}")
    print(f"best_checkpoint={best_path if best_path.exists() else 'not created'}")
    print(f"metrics_csv={metrics_path}")
    print(f"loss_curve={curve}")
    print(f"elapsed_seconds={time.perf_counter() - run_started:.3f}")
```

**程序入口。** 只有直接执行模块时才调用 `main()`；被 import 时不会自动运行训练或采样。

```python
if __name__ == "__main__":
    main()
```

## 7. `src/sample.py` - 反向 DDPM/DDIM 采样

实现标准 ancestral、任意跳步随机后验、DDIM，以及 8x8 网格渲染。

**导入与常量。** 这些语句准备依赖、文件路径和全局配置。

```python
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
```

### SamplingResult

**这段代码做什么：** 采样函数的返回值，包含样本 `[B,1,32,32]`、实际使用的时间表和只统计反向循环的耗时。

源码位置：`src/sample.py:23-28`

```python
class SamplingResult:
    """Samples and timing from one complete reverse process."""

    samples: Tensor
    timesteps: Tensor
    elapsed_seconds: float
```

### make_sampling_timesteps

**这段代码做什么：** 构造从 999 到 0、严格递减且无重复的整数时间表。1000 时就是全部相邻步；少量步数时采用均匀取整。

源码位置：`src/sample.py:31-68`

```python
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
```

### predict_x_0

**这段代码做什么：** 根据模型预测噪声反推干净图像：x0_hat = (x_t - sqrt(1-alpha_bar)*eps_hat) / sqrt(alpha_bar)。

源码位置：`src/sample.py:71-81`

```python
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
```

### ancestral_posterior

**这段代码做什么：** 计算标准相邻步 DDPM 的 posterior 均值和方差。均值是预测 x0 与当前 xt 的加权和。

源码位置：`src/sample.py:84-100`

```python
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
```

### generalized_posterior

**这段代码做什么：** 计算从 t 直接跳到 s 的随机后验。关键在于使用累计衰减 `1-alpha_bar[t]/alpha_bar[s]`，而不是错误地沿用单步 beta[t]。

源码位置：`src/sample.py:103-161`

```python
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
```

### ddim_transition

**这段代码做什么：** 计算确定性/随机 DDIM 的均值和 sigma。eta=0 时没有随机项；eta>0 时加入与累计 beta 对应的噪声。

源码位置：`src/sample.py:164-210`

```python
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
```

### _make_generator

**这段代码做什么：** 创建指定设备的随机数生成器，保证固定 seed 可复现。

源码位置：`src/sample.py:213-223`

```python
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
```

### _initialize_noise

**这段代码做什么：** 生成形状为 `[B,1,32,32]` 的初始高斯噪声。如果外部传入共享噪声，则不会调用这个函数。

源码位置：`src/sample.py:226-236`

```python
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
```

### _run_reverse_loop

**这段代码做什么：** 所有采样方法的公共循环：从 x_t 开始，模型预测 epsilon，计算 x0 和目标步 posterior，根据算法需要加入噪声。计时只在循环内部，模型加载和图片保存都不计入。

源码位置：`src/sample.py:239-361`

```python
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
```

### ancestral_sample

**这段代码做什么：** 使用完整 `[999,998,...,0]` 时间表执行标准 DDPM。

源码位置：`src/sample.py:364-394`

```python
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
```

### spaced_sample

**这段代码做什么：** 使用均匀跳步时间表执行随机广义 posterior 采样。

源码位置：`src/sample.py:397-426`

```python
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
```

### ddim_sample

**这段代码做什么：** 使用 DDIM 公式执行采样。支持 eta=0 的确定性路径和 eta>0 的随机路径。

源码位置：`src/sample.py:429-537`

```python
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
```

### load_model_checkpoint

**这段代码做什么：** 从检查点读取模型结构配置并严格加载权重。旧无条件配置缺少`num_classes` 时会自动按 0 处理，因此旧检查点仍可加载。

源码位置：`src/sample.py:540-568`

```python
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
```

### save_sample_grid

**这段代码做什么：** 把一批样本排列成 grid×grid 灰度图，范围固定为 `[-1,1]`，标题保留步数、耗时、seed 和可选条件标签。

源码位置：`src/sample.py:571-624`

```python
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
```

### sample_statistics

**这段代码做什么：** 计算样本的 min/max/mean/std、近黑/近白比例和样本间 MSE，用于判断是否出现纯色或重复图。

源码位置：`src/sample.py:627-644`

```python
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
```

### parse_args

**这段代码做什么：** 定义采样命令行参数：检查点、步数、DDPM/DDIM、eta、网格大小、seed、类别标签、目标图片和设备。

源码位置：`src/sample.py:647-691`

```python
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
```

### select_device

**这段代码做什么：** 把命令行字符串转成 PyTorch device，并检查 CUDA 是否可用。

源码位置：`src/sample.py:694-699`

```python
def select_device(requested: str) -> torch.device:
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested, but CUDA is unavailable")
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)
```

### main

**这段代码做什么：** 加载检查点，按 `--method` 选择 ancestral/DDPM 或 DDIM，生成 64 张样本并保存 PNG 与包含真实耗时的 JSON。

源码位置：`src/sample.py:702-791`

```python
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
```

**程序入口。** 只有直接执行模块时才调用 `main()`；被 import 时不会自动运行训练或采样。

```python
if __name__ == "__main__":
    main()
```

## 8. `src/visualize_forward.py` - 前向加噪可视化

取一张 MNIST 图像，在多个时间步上调用 `q_sample` 并保存图片。

**导入与常量。** 这些语句准备依赖、文件路径和全局配置。

```python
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
```

### parse_args

**这段代码做什么：** 定义前向可视化所需的数据路径、样本编号、时间步和输出路径。

源码位置：`src/visualize_forward.py:21-42`

```python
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
```

### select_device

**这段代码做什么：** 选择 CPU、CUDA 或自动设备。

源码位置：`src/visualize_forward.py:45-50`

```python
def select_device(requested: str) -> torch.device:
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested, but CUDA is unavailable")
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)
```

### main

**这段代码做什么：** 取一张 MNIST 图片，用同一个噪声在多个时间步调用 `q_sample`，排列成横向图片并保存配置记录。

源码位置：`src/visualize_forward.py:53-121`

```python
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
```

**程序入口。** 只有直接执行模块时才调用 `main()`；被 import 时不会自动运行训练或采样。

```python
if __name__ == "__main__":
    main()
```

## 9. `src/mnist_classifier.py` - 独立 MNIST 分类器

从零训练一个与扩散模型完全独立的 CNN，用于后续评估条件生成准确率。

**导入与常量。** 这些语句准备依赖、文件路径和全局配置。

```python
"""An independent CPU-friendly MNIST classifier for generated-sample evaluation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import random
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from src.data import (
    DEFAULT_DATA_DIR,
    create_data_loader,
    create_mnist_dataset,
)


CLASS_COUNT = 10
IMAGE_SHAPE = (1, 32, 32)


@dataclass
```

### ClassificationOutput

**这段代码做什么：** 这段代码完成其函数名描述的步骤。

源码位置：`src/mnist_classifier.py:33-39`

```python
class ClassificationOutput:
    """Outputs from an eval-only classifier inference pass."""

    logits: Tensor
    probabilities: Tensor
    predicted_labels: Tensor
    confidence: Tensor
```

### MNISTClassifier

**这段代码做什么：** 独立 CNN 分类器。它只接收生成图片，不接收扩散目标标签，也不引用 U-Net 权重。

源码位置：`src/mnist_classifier.py:42-94`

```python
class MNISTClassifier(nn.Module):
    """Small independent CNN classifier for normalized 32x32 MNIST images."""

    def __init__(self, dropout: float = 0.1) -> None:
        super().__init__()
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        self.dropout = dropout
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.GroupNorm(8, 32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.GroupNorm(8, 64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.GroupNorm(8, 128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(128, CLASS_COUNT),
        )

    def forward(self, images: Tensor) -> Tensor:
        if not isinstance(images, Tensor):
            raise TypeError("images must be a torch.Tensor")
        if images.ndim != 4 or tuple(images.shape[1:]) != IMAGE_SHAPE:
            raise ValueError(
                "images must have shape [B, 1, 32, 32]; "
                f"got {tuple(images.shape)}"
            )
        if not images.is_floating_point():
            raise TypeError(
                f"images must use a floating dtype, got {images.dtype}"
            )
        if not torch.isfinite(images).all().item():
            raise ValueError("images must contain only finite values")
        if images.min().item() < -1.0001 or images.max().item() > 1.0001:
            raise ValueError(
                "images must be normalized to the range [-1, 1]"
            )
        expected_dtype = self.features[0].weight.dtype
        if images.dtype != expected_dtype:
            raise TypeError(
                f"images dtype must match classifier dtype {expected_dtype}; "
                f"got {images.dtype}"
            )
        return self.head(self.features(images))
```

#### __init__

**这段代码做什么：** 三层卷积提取特征，GroupNorm 稳定训练，ReLU 提供非线性，全局平均池化压缩空间维，最后线性层输出 10 类 logits。

源码位置：`src/mnist_classifier.py:45-68`

```python
def __init__(self, dropout: float = 0.1) -> None:
        super().__init__()
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        self.dropout = dropout
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.GroupNorm(8, 32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.GroupNorm(8, 64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.GroupNorm(8, 128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(128, CLASS_COUNT),
        )
```

#### forward

**这段代码做什么：** 检查输入必须是 `[B,1,32,32]`、有限值且位于 `[-1,1]`，然后输出 `[B,10]` logits。

源码位置：`src/mnist_classifier.py:70-94`

```python
def forward(self, images: Tensor) -> Tensor:
        if not isinstance(images, Tensor):
            raise TypeError("images must be a torch.Tensor")
        if images.ndim != 4 or tuple(images.shape[1:]) != IMAGE_SHAPE:
            raise ValueError(
                "images must have shape [B, 1, 32, 32]; "
                f"got {tuple(images.shape)}"
            )
        if not images.is_floating_point():
            raise TypeError(
                f"images must use a floating dtype, got {images.dtype}"
            )
        if not torch.isfinite(images).all().item():
            raise ValueError("images must contain only finite values")
        if images.min().item() < -1.0001 or images.max().item() > 1.0001:
            raise ValueError(
                "images must be normalized to the range [-1, 1]"
            )
        expected_dtype = self.features[0].weight.dtype
        if images.dtype != expected_dtype:
            raise TypeError(
                f"images dtype must match classifier dtype {expected_dtype}; "
                f"got {images.dtype}"
            )
        return self.head(self.features(images))
```

### count_classifier_parameters

**这段代码做什么：** 统计分类器可训练参数量。

源码位置：`src/mnist_classifier.py:97-107`

```python
def count_classifier_parameters(
    model: nn.Module,
    *,
    trainable_only: bool = True,
) -> int:
    parameters = model.parameters()
    return sum(
        parameter.numel()
        for parameter in parameters
        if not trainable_only or parameter.requires_grad
    )
```

### set_random_seed

**这段代码做什么：** 固定分类器训练的 Python、CPU 和 CUDA 随机数状态。

源码位置：`src/mnist_classifier.py:110-114`

```python
def set_random_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
```

### model_weights_sha256

**这段代码做什么：** 按参数名、dtype、形状和字节计算稳定 SHA256，用于确认后续评估使用了同一权重。

源码位置：`src/mnist_classifier.py:117-126`

```python
def model_weights_sha256(model: nn.Module) -> str:
    """Hash parameter names, shapes, dtypes, and bytes deterministically."""
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        contiguous = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(contiguous.dtype).encode("ascii"))
        digest.update(str(tuple(contiguous.shape)).encode("ascii"))
        digest.update(contiguous.numpy().tobytes())
    return digest.hexdigest()
```

### file_sha256

**这段代码做什么：** 计算分类器检查点文件本身的 SHA256。

源码位置：`src/mnist_classifier.py:129-134`

```python
def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
```

### classify_images

**这段代码做什么：** 推理 API。强制执行 eval 和 inference_mode，返回 logits、softmax 概率、预测标签和置信度；函数参数中没有目标类别。

源码位置：`src/mnist_classifier.py:137-175`

```python
def classify_images(
    model: MNISTClassifier,
    images: Tensor,
    *,
    batch_size: int = 256,
) -> ClassificationOutput:
    """Classify images in eval mode without gradients or target labels."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if not isinstance(images, Tensor):
        raise TypeError("images must be a torch.Tensor")
    if images.ndim != 4 or tuple(images.shape[1:]) != IMAGE_SHAPE:
        raise ValueError(
            "images must have shape [B, 1, 32, 32]; "
            f"got {tuple(images.shape)}"
        )

    parameter = next(model.parameters())
    device = parameter.device
    was_training = model.training
    model.eval()
    logits_parts = []
    try:
        with torch.inference_mode():
            for start in range(0, images.shape[0], batch_size):
                batch = images[start : start + batch_size].to(device)
                logits_parts.append(model(batch).cpu())
    finally:
        model.train(was_training)

    logits = torch.cat(logits_parts, dim=0)
    probabilities = torch.softmax(logits, dim=1)
    confidence, predicted_labels = probabilities.max(dim=1)
    return ClassificationOutput(
        logits=logits,
        probabilities=probabilities,
        predicted_labels=predicted_labels,
        confidence=confidence,
    )
```

### train_one_epoch

**这段代码做什么：** 在真实 MNIST train 上执行一个 epoch 的交叉熵训练。

源码位置：`src/mnist_classifier.py:178-205`

```python
def train_one_epoch(
    model: MNISTClassifier,
    loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float, float]:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_examples = 0
    started = time.perf_counter()
    for images, labels in loader:
        images = images.to(device=device, dtype=torch.float32, non_blocking=True)
        labels = labels.to(device=device, dtype=torch.long, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = F.cross_entropy(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.shape[0]
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_examples += images.shape[0]
    return (
        total_loss / total_examples,
        total_correct / total_examples,
        time.perf_counter() - started,
    )
```

### evaluate_classifier

**这段代码做什么：** 在官方 MNIST test 上执行 no-grad 评估，并累计 10×10 混淆矩阵。

源码位置：`src/mnist_classifier.py:208-242`

```python
def evaluate_classifier(
    model: MNISTClassifier,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> tuple[float, float, Tensor]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_examples = 0
    confusion = torch.zeros(
        CLASS_COUNT,
        CLASS_COUNT,
        dtype=torch.long,
    )
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device=device, dtype=torch.float32)
            labels = labels.to(device=device, dtype=torch.long)
            logits = model(images)
            loss = F.cross_entropy(logits, labels)
            predictions = logits.argmax(dim=1)

            total_loss += loss.item() * images.shape[0]
            total_correct += (predictions == labels).sum().item()
            total_examples += images.shape[0]
            indices = labels.cpu() * CLASS_COUNT + predictions.cpu()
            confusion += torch.bincount(
                indices,
                minlength=CLASS_COUNT * CLASS_COUNT,
            ).reshape(CLASS_COUNT, CLASS_COUNT)
    return (
        total_loss / total_examples,
        total_correct / total_examples,
        confusion,
    )
```

### assess_conditional_samples

**这段代码做什么：** 先对生成图像进行无标签推理，预测完成后再用 target_labels 计分，因此目标标签不会作为分类器输入。

源码位置：`src/mnist_classifier.py:245-290`

```python
def assess_conditional_samples(
    model: MNISTClassifier,
    images: Tensor,
    target_labels: Tensor,
    *,
    batch_size: int = 256,
) -> dict[str, Any]:
    """Score generated images; target labels are used only after prediction."""
    if not isinstance(target_labels, Tensor):
        raise TypeError("target_labels must be a torch.Tensor")
    if target_labels.ndim != 1 or target_labels.shape[0] != images.shape[0]:
        raise ValueError(
            "target_labels must have shape [B] matching images; "
            f"got {tuple(target_labels.shape)}"
        )
    target_labels = target_labels.detach().cpu().long()
    if torch.any(target_labels < 0).item() or torch.any(
        target_labels >= CLASS_COUNT
    ).item():
        raise ValueError("target_labels must be in [0, 9]")

    output = classify_images(model, images, batch_size=batch_size)
    correct = output.predicted_labels == target_labels
    confusion = torch.bincount(
        target_labels * CLASS_COUNT + output.predicted_labels,
        minlength=CLASS_COUNT * CLASS_COUNT,
    ).reshape(CLASS_COUNT, CLASS_COUNT)
    counts = confusion.sum(dim=1)
    correct_per_class = confusion.diag()
    per_class_accuracy = [
        (
            (correct_per_class[index] / counts[index]).item()
            if counts[index].item() > 0
            else None
        )
        for index in range(CLASS_COUNT)
    ]
    return {
        "classification": output,
        "accuracy": correct.float().mean().item(),
        "correct_count": correct.sum().item(),
        "sample_count": images.shape[0],
        "target_count_per_class": counts.tolist(),
        "per_class_accuracy": per_class_accuracy,
        "confusion_matrix": confusion,
    }
```

### save_classifier_checkpoint

**这段代码做什么：** 保存分类器权重、配置、类别数、输入形状和 test 指标。

源码位置：`src/mnist_classifier.py:293-314`

```python
def save_classifier_checkpoint(
    path: str | Path,
    model: MNISTClassifier,
    *,
    config: dict[str, Any],
    test_accuracy: float,
    confusion_matrix: Tensor,
) -> Path:
    checkpoint_path = Path(path).expanduser().resolve()
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": config,
            "class_count": CLASS_COUNT,
            "input_shape": list(IMAGE_SHAPE),
            "test_accuracy": test_accuracy,
            "confusion_matrix": confusion_matrix.cpu(),
        },
        checkpoint_path,
    )
    return checkpoint_path
```

### load_classifier_checkpoint

**这段代码做什么：** 重建相同分类器结构并严格加载权重。

源码位置：`src/mnist_classifier.py:317-342`

```python
def load_classifier_checkpoint(
    path: str | Path,
    device: torch.device | str = "cpu",
) -> tuple[MNISTClassifier, dict[str, Any]]:
    checkpoint_path = Path(path).expanduser().resolve()
    payload = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )
    required = {"model_state_dict", "config", "class_count", "input_shape"}
    missing = required.difference(payload)
    if missing:
        raise ValueError(
            "classifier checkpoint is missing fields: "
            + ", ".join(sorted(missing))
        )
    if payload["class_count"] != CLASS_COUNT:
        raise ValueError("classifier checkpoint does not have 10 classes")
    if tuple(payload["input_shape"]) != IMAGE_SHAPE:
        raise ValueError("classifier checkpoint input shape is incompatible")
    dropout = float(payload["config"]["model"].get("dropout", 0.0))
    model = MNISTClassifier(dropout=dropout).to(torch.device(device))
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval()
    return model, payload
```

### save_confusion_matrix

**这段代码做什么：** 绘制并保存真实 MNIST test 混淆矩阵。

源码位置：`src/mnist_classifier.py:345-372`

```python
def save_confusion_matrix(confusion: Tensor, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matrix = confusion.detach().cpu().numpy()
    figure, axis = plt.subplots(figsize=(7, 6))
    image = axis.imshow(matrix, cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set_xlabel("Predicted label")
    axis.set_ylabel("True label")
    axis.set_xticks(range(CLASS_COUNT))
    axis.set_yticks(range(CLASS_COUNT))
    for row in range(CLASS_COUNT):
        for column in range(CLASS_COUNT):
            axis.text(
                column,
                row,
                str(int(matrix[row, column])),
                ha="center",
                va="center",
                fontsize=7,
            )
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    plt.close(figure)
```

### save_training_curve

**这段代码做什么：** 绘制训练/测试 loss 和 accuracy 曲线。

源码位置：`src/mnist_classifier.py:375-401`

```python
def save_training_curve(records: list[dict[str, float | int]], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [int(record["epoch"]) for record in records]
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, [float(r["train_loss"]) for r in records], label="train")
    axes[0].plot(epochs, [float(r["test_loss"]) for r in records], label="test")
    axes[0].set_title("Cross-entropy loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].plot(epochs, [float(r["train_accuracy"]) for r in records], label="train")
    axes[1].plot(epochs, [float(r["test_accuracy"]) for r in records], label="test")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].grid(alpha=0.25)
    axes[1].legend()
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    plt.close(figure)
```

### select_device

**这段代码做什么：** 解析 auto/cpu/cuda 设备设置。

源码位置：`src/mnist_classifier.py:404-409`

```python
def select_device(requested: str) -> torch.device:
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested, but CUDA is unavailable")
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)
```

### parse_args

**这段代码做什么：** 解析分类器训练参数：epoch、batch、学习率、seed、设备、数据目录和输出目录。

源码位置：`src/mnist_classifier.py:412-430`

```python
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/classifier_mnist"),
    )
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()
```

### main

**这段代码做什么：** 从零创建分类器，训练真实 MNIST，每个 epoch 在官方 test 上评估，最后保存检查点、真实准确率、混淆矩阵、训练曲线和 SHA256。

源码位置：`src/mnist_classifier.py:433-631`

```python
def main() -> None:
    args = parse_args()
    if args.epochs <= 0 or args.batch_size <= 0 or args.learning_rate <= 0:
        raise ValueError("epochs, batch-size, and learning-rate must be positive")
    if args.num_workers < 0:
        raise ValueError("--num-workers must be non-negative")

    set_random_seed(args.seed)
    device = select_device(args.device)
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    train_dataset = create_mnist_dataset("train", args.data_dir)
    test_dataset = create_mnist_dataset("test", args.data_dir)
    train_loader = create_data_loader(
        train_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        shuffle=True,
        pin_memory=device.type == "cuda",
    )
    test_loader = create_data_loader(
        test_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        shuffle=False,
        pin_memory=device.type == "cuda",
    )

    model = MNISTClassifier(dropout=0.1).to(device)
    parameter_count = count_classifier_parameters(model)
    initial_weight_sha256 = model_weights_sha256(model)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=1e-4,
    )
    config = {
        "experiment": "independent_mnist_classifier",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "device": str(device),
        "data": {
            "name": "MNIST",
            "data_dir": str(Path(args.data_dir).resolve()),
            "train_size": len(train_dataset),
            "test_size": len(test_dataset),
            "preprocessing": "ToTensor, Normalize(0.5,0.5), zero-pad 28x28 to 32x32",
            "input_shape": list(IMAGE_SHAPE),
            "value_range": [-1.0, 1.0],
            "pretrained_weights": False,
        },
        "model": {
            "name": "MNISTClassifier",
            "architecture": "Conv32-ReLU-Conv64-ReLU-Pool-Conv128-ReLU-Pool-GAP-Linear10",
            "parameters": parameter_count,
            "dropout": 0.1,
            "class_count": CLASS_COUNT,
        },
        "training": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "weight_decay": 1e-4,
            "optimizer": "AdamW",
            "loss": "cross_entropy",
            "num_workers": args.num_workers,
        },
        "environment": {
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "cpu_threads": torch.get_num_threads(),
        },
        "initial_weights_sha256": initial_weight_sha256,
    }
    config_path = output_dir / "classifier_config.json"
    config_path.write_text(
        json.dumps(config, indent=2) + "\n",
        encoding="utf-8",
    )

    metrics_path = output_dir / "classifier_metrics.csv"
    records: list[dict[str, float | int]] = []
    run_started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        train_loss, train_accuracy, train_seconds = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
        )
        test_loss, test_accuracy, confusion = evaluate_classifier(
            model,
            test_loader,
            device,
        )
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "test_loss": test_loss,
            "test_accuracy": test_accuracy,
            "train_seconds": train_seconds,
            "elapsed_seconds": time.perf_counter() - run_started,
        }
        records.append(record)
        print(
            f"epoch={epoch}/{args.epochs} "
            f"train_loss={train_loss:.6f} train_acc={train_accuracy:.4%} "
            f"test_loss={test_loss:.6f} test_acc={test_accuracy:.4%}"
        )

    with metrics_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    final_weight_sha256 = model_weights_sha256(model)
    checkpoint_path = output_dir / "mnist_classifier.pt"
    save_classifier_checkpoint(
        checkpoint_path,
        model,
        config=config,
        test_accuracy=float(records[-1]["test_accuracy"]),
        confusion_matrix=confusion,
    )
    checkpoint_sha256 = file_sha256(checkpoint_path)
    weight_sha256_path = output_dir / "final_weights.sha256"
    weight_sha256_path.write_text(
        f"{final_weight_sha256}  mnist_classifier.pt\n",
        encoding="ascii",
    )
    checkpoint_sha256_path = output_dir / "checkpoint_file.sha256"
    checkpoint_sha256_path.write_text(
        f"{checkpoint_sha256}  mnist_classifier.pt\n",
        encoding="ascii",
    )
    confusion_csv = output_dir / "test_confusion_matrix.csv"
    with confusion_csv.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["true\\predicted", *range(CLASS_COUNT)])
        for label, row in enumerate(confusion.tolist()):
            writer.writerow([label, *row])

    confusion_path = output_dir / "test_confusion_matrix.png"
    save_confusion_matrix(confusion, confusion_path)
    curve_path = output_dir / "training_curve.png"
    save_training_curve(records, curve_path)

    totals = confusion.sum(dim=1)
    per_class_accuracy = [
        (
            confusion[index, index].item() / totals[index].item()
            if totals[index].item() > 0
            else None
        )
        for index in range(CLASS_COUNT)
    ]
    summary = {
        "experiment": "independent_mnist_classifier",
        "status": "completed",
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": checkpoint_sha256,
        "final_weights_sha256_path": str(weight_sha256_path),
        "checkpoint_sha256_path": str(checkpoint_sha256_path),
        "initial_weights_sha256": initial_weight_sha256,
        "final_weights_sha256": final_weight_sha256,
        "parameters": parameter_count,
        "epochs": args.epochs,
        "train_samples": len(train_dataset),
        "test_samples": len(test_dataset),
        "final_train_accuracy": records[-1]["train_accuracy"],
        "final_test_accuracy": records[-1]["test_accuracy"],
        "final_test_loss": records[-1]["test_loss"],
        "per_class_accuracy": per_class_accuracy,
        "elapsed_seconds": time.perf_counter() - run_started,
        "config_path": str(config_path),
        "metrics_path": str(metrics_path),
        "confusion_matrix_csv": str(confusion_csv),
        "confusion_matrix_png": str(confusion_path),
        "training_curve": str(curve_path),
        "pretrained_weights_loaded": False,
        "diffusion_weights_reused": False,
    }
    summary_path = output_dir / "classifier_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"parameters={parameter_count}")
    print(f"test_accuracy={records[-1]['test_accuracy']:.6f}")
    print(f"checkpoint={checkpoint_path}")
    print(f"checkpoint_sha256={checkpoint_sha256}")
    print(f"confusion_matrix={confusion_path}")
    print(f"training_curve={curve_path}")
    print(f"summary={summary_path}")
```

**程序入口。** 只有直接执行模块时才调用 `main()`；被 import 时不会自动运行训练或采样。

```python
if __name__ == "__main__":
    main()
```

## 10. `src/evaluate_conditional.py` - 大批量条件 DDIM 采样

用同一条件模型、同一初始噪声和均衡标签生成各步数下全部未筛选样本。

**导入与常量。** 这些语句准备依赖、文件路径和全局配置。

```python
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
```

### ConditionalSampleSet

**这段代码做什么：** 保存某个 DDIM 步数对应的全部样本、请求标签、初始噪声哈希和真实循环耗时。

源码位置：`src/evaluate_conditional.py:29-39`

```python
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
```

### build_balanced_labels

**这段代码做什么：** 按 0 到 9 循环生成固定顺序标签，因此每类数量完全相等。

源码位置：`src/evaluate_conditional.py:42-50`

```python
def build_balanced_labels(samples_per_class: int) -> Tensor:
    """Return a fixed interleaved 0..9 label order with equal class counts."""
    if (
        isinstance(samples_per_class, bool)
        or not isinstance(samples_per_class, int)
        or samples_per_class <= 0
    ):
        raise ValueError("samples_per_class must be a positive integer")
    return torch.arange(CLASS_COUNT, dtype=torch.long).repeat(samples_per_class)
```

### validate_requested_labels

**这段代码做什么：** 评估入口只允许用户目标类别 0–9；内部 null class 不能出现在条件评估标签中。

源码位置：`src/evaluate_conditional.py:53-72`

```python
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
```

### validate_conditional_model

**这段代码做什么：** 检查 checkpoint 对应模型必须是 10 类条件模型，防止旧无条件检查点被误用。

源码位置：`src/evaluate_conditional.py:75-79`

```python
def validate_conditional_model(model: nn.Module) -> None:
    if not hasattr(model, "num_classes") or model.num_classes != CLASS_COUNT:
        raise ValueError(
            "conditional-checkpoint must contain a 10-class conditional model"
        )
```

### state_dict_sha256

**这段代码做什么：** 计算模型全部 state_dict 内容哈希，用于验证采样前后权重不变。

源码位置：`src/evaluate_conditional.py:82-90`

```python
def state_dict_sha256(model: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        contiguous = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(contiguous.dtype).encode("ascii"))
        digest.update(str(tuple(contiguous.shape)).encode("ascii"))
        digest.update(contiguous.numpy().tobytes())
    return digest.hexdigest()
```

### file_sha256

**这段代码做什么：** 计算条件检查点文件 SHA256。

源码位置：`src/evaluate_conditional.py:93-98`

```python
def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
```

### _initial_noise_sha256

**这段代码做什么：** 生成初始噪声哈希，证明不同步数复用了同一噪声。

源码位置：`src/evaluate_conditional.py:101-104`

```python
def _initial_noise_sha256(noise: Tensor) -> str:
    return hashlib.sha256(
        noise.detach().cpu().contiguous().numpy().tobytes()
    ).hexdigest()
```

### generate_conditional_sets

**这段代码做什么：** 创建一次全量初始噪声，然后按同一标签、batch、模型和线程设置依次调用已测试的 `ddim_sample`。所有步数共享同一噪声和条件模型。

源码位置：`src/evaluate_conditional.py:107-198`

```python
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
```

### save_first_batch_grid

**这段代码做什么：** 只取第一个 batch，按请求类别排成未筛选网格；不使用分类结果筛选。

源码位置：`src/evaluate_conditional.py:201-262`

```python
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
```

### save_sample_archive

**这段代码做什么：** 把完整 float32 样本、请求标签、原始顺序、seed、steps、eta 和预处理保存为压缩 NPZ。

源码位置：`src/evaluate_conditional.py:265-285`

```python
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
```

### save_step_metadata

**这段代码做什么：** 为每个 DDIM 步数写独立的 JSON，包含共同的模型/环境信息和该步的唯一计时、归档路径和标签记录。

源码位置：`src/evaluate_conditional.py:288-307`

```python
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
```

### parse_args

**这段代码做什么：** 解析条件 checkpoint、每类样本量、batch、步数、eta、seed、设备和输出目录。

源码位置：`src/evaluate_conditional.py:310-329`

```python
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
```

### select_device

**这段代码做什么：** 解析 auto/cpu/cuda 设备设置。

源码位置：`src/evaluate_conditional.py:332-337`

```python
def select_device(requested: str) -> torch.device:
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested, but CUDA is unavailable")
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)
```

### main

**这段代码做什么：** 加载一次条件模型，记录参数和检查点哈希，生成多个步数的完整样本，再验证检查点与权重未改变，并保存网格、NPZ 和完整元数据。

源码位置：`src/evaluate_conditional.py:340-479`

```python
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
```

**程序入口。** 只有直接执行模块时才调用 `main()`；被 import 时不会自动运行训练或采样。

```python
if __name__ == "__main__":
    main()
```

## 11. `src/evaluate_conditional_accuracy.py` - 条件准确率与失败分析

使用冻结的独立分类器评估全部条件生成样本，输出 CSV、混淆矩阵、失败画廊和多样性面板。

**导入与常量。** 这些语句准备依赖、文件路径和全局配置。

```python
"""Evaluate all generated class-conditional samples with a frozen classifier."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.diffusion import DiffusionSchedule
from src.evaluate_conditional import generate_conditional_sets, state_dict_sha256
from src.mnist_classifier import (
    CLASS_COUNT,
    ClassificationOutput,
    classify_images,
    file_sha256,
    load_classifier_checkpoint,
    model_weights_sha256,
)
from src.sample import load_model_checkpoint


DEFAULT_CLASSIFIER_SHA256 = (
    "7dc79739a8bfdde066be8a563946cc66002432ebced5babefea3ba4d4b062cb9"
)
```

### validate_generated_archive

**这段代码做什么：** 验证生成图片数量、dtype、范围、标签均衡和原始样本顺序，防止评估错位或筛选。

源码位置：`src/evaluate_conditional_accuracy.py:35-66`

```python
def validate_generated_archive(
    archive: np.lib.npyio.NpzFile,
    *,
    expected_samples: int,
    expected_samples_per_class: int,
    expected_labels: np.ndarray,
) -> np.ndarray:
    images = archive["images"]
    labels = archive["requested_labels"]
    order = archive["sample_order"]
    if images.shape != (expected_samples, 1, 32, 32):
        raise ValueError(
            "generated image shape is incorrect: "
            f"expected {(expected_samples, 1, 32, 32)}, got {images.shape}"
        )
    if images.dtype != np.float32:
        raise ValueError(f"generated images must be float32, got {images.dtype}")
    if not np.isfinite(images).all():
        raise ValueError("generated images contain NaN or Inf")
    if images.min() < -1.0001 or images.max() > 1.0001:
        raise ValueError("generated images are outside [-1, 1]")
    if labels.shape != (expected_samples,) or not np.array_equal(
        labels,
        expected_labels,
    ):
        raise ValueError("requested label order does not match balanced labels")
    counts = np.bincount(labels, minlength=CLASS_COUNT)
    if not np.all(counts == expected_samples_per_class):
        raise ValueError(f"class counts are not balanced: {counts.tolist()}")
    if not np.array_equal(order, np.arange(expected_samples)):
        raise ValueError("sample_order does not preserve original generation order")
    return images
```

### summarise_predictions

**这段代码做什么：** 用全部预测计算总体与逐类准确率、置信度和混淆矩阵；目标标签只用于预测后的比较。

源码位置：`src/evaluate_conditional_accuracy.py:69-103`

```python
def summarise_predictions(
    requested_labels: np.ndarray,
    output: ClassificationOutput,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    predicted = output.predicted_labels.numpy()
    confidence = output.confidence.numpy()
    if requested_labels.shape != predicted.shape:
        raise ValueError("requested and predicted label arrays must align")
    correct = predicted == requested_labels
    confusion = np.bincount(
        requested_labels * CLASS_COUNT + predicted,
        minlength=CLASS_COUNT * CLASS_COUNT,
    ).reshape(CLASS_COUNT, CLASS_COUNT)
    counts = confusion.sum(axis=1)
    per_class_accuracy = [
        float(confusion[index, index] / counts[index])
        if counts[index] > 0
        else None
        for index in range(CLASS_COUNT)
    ]
    summary = {
        "sample_count": int(requested_labels.shape[0]),
        "correct_count": int(correct.sum()),
        "accuracy": float(correct.mean()),
        "mean_confidence": float(confidence.mean()),
        "correct_mean_confidence": (
            float(confidence[correct].mean()) if correct.any() else None
        ),
        "error_mean_confidence": (
            float(confidence[~correct].mean()) if (~correct).any() else None
        ),
        "per_class_sample_count": counts.tolist(),
        "per_class_accuracy": per_class_accuracy,
    }
    return summary, correct, confusion
```

### save_predictions_csv

**这段代码做什么：** 保存每组全部逐样本预测和固定分类器哈希。

源码位置：`src/evaluate_conditional_accuracy.py:106-143`

```python
def save_predictions_csv(
    path: Path,
    *,
    steps: int,
    requested_labels: np.ndarray,
    output: ClassificationOutput,
    correct: np.ndarray,
    seed: int,
    checkpoint_sha256: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "step",
                "sample_index",
                "requested_label",
                "predicted_label",
                "confidence",
                "correct",
                "seed",
                "checkpoint_sha256",
            ]
        )
        for index in range(requested_labels.shape[0]):
            writer.writerow(
                [
                    steps,
                    index,
                    int(requested_labels[index]),
                    int(output.predicted_labels[index]),
                    float(output.confidence[index]),
                    bool(correct[index]),
                    seed,
                    checkpoint_sha256,
                ]
            )
```

### save_confusion_plot

**这段代码做什么：** 绘制并保存每个 DDIM 步数的 10×10 混淆矩阵。

源码位置：`src/evaluate_conditional_accuracy.py:146-182`

```python
def save_confusion_plot(confusion: np.ndarray, steps: int, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    counts = confusion.sum(axis=1, keepdims=True)
    normalised = np.divide(
        confusion,
        counts,
        out=np.zeros_like(confusion, dtype=np.float64),
        where=counts != 0,
    )
    figure, axis = plt.subplots(figsize=(8, 6.5))
    image = axis.imshow(normalised, cmap="Blues", vmin=0.0, vmax=1.0)
    colorbar = figure.colorbar(image, ax=axis)
    colorbar.set_label("Row-normalised rate")
    axis.set_xticks(range(CLASS_COUNT))
    axis.set_yticks(range(CLASS_COUNT))
    axis.set_xlabel("Predicted label")
    axis.set_ylabel("Requested label")
    axis.set_title(f"Conditional DDIM {steps} steps")
    for row in range(CLASS_COUNT):
        for column in range(CLASS_COUNT):
            axis.text(
                column,
                row,
                str(int(confusion[row, column])),
                ha="center",
                va="center",
                fontsize=7,
                color="white" if normalised[row, column] > 0.55 else "black",
            )
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=170)
    plt.close(figure)
```

### save_original_order_grid

**这段代码做什么：** 按原始样本数组顺序展示前 100 张，不按正确性筛选。

源码位置：`src/evaluate_conditional_accuracy.py:185-202`

```python
def save_original_order_grid(images: np.ndarray, steps: int, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    selected = images[:100]
    figure, axes = plt.subplots(10, 10, figsize=(10, 10))
    for index, axis in enumerate(axes.flat):
        axis.imshow(selected[index, 0], cmap="gray", vmin=-1.0, vmax=1.0)
        axis.axis("off")
    figure.suptitle(
        f"Conditional DDIM {steps} steps | first 100 samples | original order"
    )
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(figure)
```

### save_accuracy_plot

**这段代码做什么：** 绘制总体条件准确率随 DDIM 步数变化的曲线。

源码位置：`src/evaluate_conditional_accuracy.py:205-232`

```python
def save_accuracy_plot(results: list[dict[str, Any]], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = [result["steps"] for result in results]
    accuracy = [100.0 * result["accuracy"] for result in results]
    figure, axis = plt.subplots(figsize=(7.5, 4.5))
    axis.plot(steps, accuracy, marker="o", linewidth=2)
    for x_value, y_value in zip(steps, accuracy):
        axis.annotate(
            f"{y_value:.2f}%",
            (x_value, y_value),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
        )
    axis.set_xscale("log")
    axis.set_xticks(steps, labels=[str(step) for step in steps])
    axis.set_xlabel("DDIM time points")
    axis.set_ylabel("Conditional accuracy (%)")
    axis.set_title("Conditional accuracy vs DDIM steps")
    axis.grid(alpha=0.25)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=170)
    plt.close(figure)
```

### save_inference_time_plot

**这段代码做什么：** 绘制固定分类器对每组 10,000 图的推理时间。

源码位置：`src/evaluate_conditional_accuracy.py:235-262`

```python
def save_inference_time_plot(results: list[dict[str, Any]], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = [result["steps"] for result in results]
    inference = [result["inference_seconds"] for result in results]
    figure, axis = plt.subplots(figsize=(7.5, 4.5))
    axis.plot(steps, inference, marker="o", linewidth=2)
    for x_value, y_value in zip(steps, inference):
        axis.annotate(
            f"{y_value:.3f}s",
            (x_value, y_value),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
        )
    axis.set_xscale("log")
    axis.set_xticks(steps, labels=[str(step) for step in steps])
    axis.set_xlabel("DDIM time points")
    axis.set_ylabel("Classifier inference time (s)")
    axis.set_title("Classifier time vs DDIM steps")
    axis.grid(alpha=0.25)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=170)
    plt.close(figure)
```

### save_summary_table

**这段代码做什么：** 生成四组准确率、置信度、采样与分类耗时汇总表。

源码位置：`src/evaluate_conditional_accuracy.py:265-303`

```python
def save_summary_table(results: list[dict[str, Any]], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = []
    for result in results:
        rows.append(
            [
                str(result["steps"]),
                f"{result['sample_count']:,}",
                f"{100.0 * result['accuracy']:.2f}%",
                f"{result['mean_confidence']:.4f}",
                f"{result['sampling_seconds']:.2f}",
                f"{result['inference_seconds']:.2f}",
            ]
        )
    figure, axis = plt.subplots(figsize=(10, 2.8))
    axis.axis("off")
    table = axis.table(
        cellText=rows,
        colLabels=[
            "DDIM steps",
            "Samples",
            "Accuracy",
            "Mean conf.",
            "Sampling s",
            "Inference s",
        ],
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.0, 1.4)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)
```

### select_failure_records

**这段代码做什么：** 按固定规则为每个步数选择置信度最低的 6 个分类错误样本，不使用成功样本替代。

源码位置：`src/evaluate_conditional_accuracy.py:306-325`

```python
def select_failure_records(
    records: list[dict[str, Any]],
    *,
    per_step: int = 6,
) -> list[dict[str, Any]]:
    selected = []
    for steps in sorted({int(record["steps"]) for record in records}):
        step_errors = [
            record
            for record in records
            if record["steps"] == steps and not record["correct"]
        ]
        step_errors.sort(
            key=lambda record: (
                float(record["confidence"]),
                int(record["sample_index"]),
            )
        )
        selected.extend(step_errors[:per_step])
    return selected
```

### save_failure_gallery

**这段代码做什么：** 绘制带 requested、predicted 和 confidence 标注的失败画廊。

源码位置：`src/evaluate_conditional_accuracy.py:328-356`

```python
def save_failure_gallery(
    selected: list[dict[str, Any]],
    path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    columns = 6
    rows = max(1, (len(selected) + columns - 1) // columns)
    figure, axes = plt.subplots(rows, columns, figsize=(12, rows * 2))
    axes = np.asarray(axes).reshape(-1)
    for axis in axes:
        axis.axis("off")
    for axis, record in zip(axes, selected):
        axis.imshow(record["image"], cmap="gray", vmin=-1.0, vmax=1.0)
        axis.set_title(
            f"step {record['steps']} | req {record['requested']} "
            f"pred {record['predicted']} | {record['confidence']:.3f}",
            fontsize=7,
        )
    figure.suptitle(
        "Fixed-rule failure gallery: six lowest-confidence errors per step"
    )
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(figure)
```

### save_diversity_panel

**这段代码做什么：** 展示同类别、多 seed 的未筛选样本，用于观察多样性，不参与准确率统计。

源码位置：`src/evaluate_conditional_accuracy.py:359-404`

```python
def save_diversity_panel(
    class_samples: dict[int, list[np.ndarray]],
    path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    seeds = list(class_samples)
    samples_per_seed = len(class_samples[seeds[0]][0])
    figure, axes = plt.subplots(
        CLASS_COUNT,
        len(seeds) * samples_per_seed,
        figsize=(len(seeds) * samples_per_seed * 1.1, CLASS_COUNT * 1.1),
        squeeze=False,
    )
    for class_index in range(CLASS_COUNT):
        column = 0
        for seed in seeds:
            for sample in class_samples[seed][class_index]:
                axis = axes[class_index, column]
                axis.imshow(sample[0], cmap="gray", vmin=-1.0, vmax=1.0)
                axis.axis("off")
                column += 1
        axes[class_index, 0].text(
            -0.15,
            0.5,
            str(class_index),
            transform=axes[class_index, 0].transAxes,
            ha="right",
            va="center",
        )
    for seed_index, seed in enumerate(seeds):
        centre = (
            seed_index * samples_per_seed + samples_per_seed / 2
        ) / (len(seeds) * samples_per_seed)
        figure.text(centre, 0.995, f"seed {seed}", ha="center", va="bottom")
    figure.suptitle(
        "Unfiltered within-class and cross-seed diversity | DDIM 50 steps",
        y=1.035,
    )
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)
```

### save_combined_predictions_csv

**这段代码做什么：** 把四组逐样本预测合并为便于分析的 40,000 行 CSV。

源码位置：`src/evaluate_conditional_accuracy.py:407-427`

```python
def save_combined_predictions_csv(
    path: Path,
    step_records: list[dict[str, Any]],
) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "step",
                "sample_index",
                "requested_label",
                "predicted_label",
                "confidence",
                "correct",
                "seed",
                "checkpoint_sha256",
            ],
        )
        writer.writeheader()
        for record in step_records:
            writer.writerows(record["predictions"])
```

### parse_args

**这段代码做什么：** 解析冻结分类器、生成样本目录、输出目录和辅助多样性参数。

源码位置：`src/evaluate_conditional_accuracy.py:430-458`

```python
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--classifier-checkpoint",
        type=Path,
        default=Path("artifacts/classifier_mnist_20ep/mnist_classifier.pt"),
    )
    parser.add_argument(
        "--expected-classifier-sha256",
        default=DEFAULT_CLASSIFIER_SHA256,
    )
    parser.add_argument(
        "--samples-dir",
        type=Path,
        default=Path("artifacts/conditional_eval_1000_per_class"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/conditional_accuracy_eval"),
    )
    parser.add_argument("--steps", type=int, nargs="+", default=[10, 20, 50, 200])
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--cpu-threads", type=int, default=16)
    parser.add_argument("--diversity-step", type=int, default=50)
    parser.add_argument("--diversity-samples-per-class", type=int, default=4)
    parser.add_argument("--diversity-seeds", type=int, nargs="+", default=[322, 323])
    return parser.parse_args()
```

### select_device

**这段代码做什么：** 解析评估设备。

源码位置：`src/evaluate_conditional_accuracy.py:461-466`

```python
def select_device(requested: str) -> torch.device:
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested, but CUDA is unavailable")
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)
```

### main

**这段代码做什么：** 验证分类器哈希和全部生成数组，执行 no-grad 分类、计算指标、保存 CSV/图表，并验证分类器和条件模型权重均未变化。

源码位置：`src/evaluate_conditional_accuracy.py:469-839`

```python
def main() -> None:
    args = parse_args()
    if args.batch_size <= 0 or args.cpu_threads <= 0:
        raise ValueError("batch-size and cpu-threads must be positive")
    if not args.steps or len(set(args.steps)) != len(args.steps):
        raise ValueError("steps must be non-empty and unique")

    torch.set_num_threads(args.cpu_threads)
    device = select_device(args.device)
    samples_dir = args.samples_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    classifier_path = args.classifier_checkpoint.expanduser().resolve()
    classifier_sha_before = file_sha256(classifier_path)
    if classifier_sha_before != args.expected_classifier_sha256:
        raise RuntimeError(
            "classifier checkpoint SHA256 mismatch: "
            f"expected {args.expected_classifier_sha256}, got {classifier_sha_before}"
        )
    classifier, classifier_payload = load_classifier_checkpoint(
        classifier_path,
        device,
    )
    classifier.eval()
    classifier_weights_before = model_weights_sha256(classifier)

    comparison_path = samples_dir / "conditional_evaluation.json"
    comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
    generated_by_steps = {
        int(record["steps"]): record for record in comparison["steps"]
    }
    missing_steps = set(args.steps) - set(generated_by_steps)
    if missing_steps:
        raise FileNotFoundError(
            f"missing generated results for steps {sorted(missing_steps)}"
        )

    total_samples = int(comparison["total_samples_per_step"])
    samples_per_class = int(comparison["samples_per_class"])
    requested_labels = np.tile(
        np.arange(CLASS_COUNT, dtype=np.int64),
        samples_per_class,
    )
    seed = int(comparison["seed"])
    initial_noise_hashes = {
        generated_by_steps[steps]["initial_noise_sha256"]
        for steps in args.steps
    }
    if len(initial_noise_hashes) != 1:
        raise RuntimeError("generated step groups did not share the same initial noise")

    step_results = []
    all_failure_records = []
    all_prediction_rows = []
    for steps in args.steps:
        generated = generated_by_steps[steps]
        archive_path = Path(generated["archive"])
        with np.load(archive_path) as archive:
            images = validate_generated_archive(
                archive,
                expected_samples=total_samples,
                expected_samples_per_class=samples_per_class,
                expected_labels=requested_labels,
            )
            labels = archive["requested_labels"].copy()
        image_tensor = torch.from_numpy(images)
        inference_started = time.perf_counter()
        output = classify_images(
            classifier,
            image_tensor,
            batch_size=args.batch_size,
        )
        inference_seconds = time.perf_counter() - inference_started
        metrics, correct, confusion = summarise_predictions(labels, output)
        per_step_csv = output_dir / f"predictions_steps_{steps:03d}.csv"
        save_predictions_csv(
            per_step_csv,
            steps=steps,
            requested_labels=labels,
            output=output,
            correct=correct,
            seed=seed,
            checkpoint_sha256=classifier_sha_before,
        )
        save_confusion_plot(
            confusion,
            steps,
            output_dir / f"confusion_matrix_steps_{steps:03d}.png",
        )
        save_original_order_grid(
            images,
            steps,
            output_dir / f"samples_original_order_steps_{steps:03d}_10x10.png",
        )

        prediction_rows = []
        for index in range(total_samples):
            row = {
                "step": steps,
                "sample_index": index,
                "requested_label": int(labels[index]),
                "predicted_label": int(output.predicted_labels[index]),
                "confidence": float(output.confidence[index]),
                "correct": bool(correct[index]),
                "seed": seed,
                "checkpoint_sha256": classifier_sha_before,
            }
            prediction_rows.append(row)
            if not row["correct"]:
                all_failure_records.append(
                    {
                        "steps": steps,
                        "sample_index": index,
                        "requested": int(labels[index]),
                        "predicted": int(output.predicted_labels[index]),
                        "confidence": float(output.confidence[index]),
                        "correct": False,
                        "image": images[index, 0],
                    }
                )
        all_prediction_rows.extend(prediction_rows)

        pixel_variance_by_class = []
        blank_ratio_by_class = []
        pairwise_mse_by_class = []
        duplicate_count_by_class = []
        for class_index in range(CLASS_COUNT):
            class_images = images[labels == class_index]
            pixel_variance_by_class.append(
                float(np.var(class_images, axis=0).mean())
            )
            blank_ratio_by_class.append(
                float((class_images <= -0.95).mean())
            )
            sample = class_images[:20].reshape(class_images[:20].shape[0], -1)
            distances = np.mean(
                (sample[:, None, :] - sample[None, :, :]) ** 2,
                axis=2,
            )
            upper = distances[
                np.triu_indices(distances.shape[0], k=1)
            ]
            pairwise_mse_by_class.append(float(upper.mean()))
            hashes = {
                hashlib.sha256(image.tobytes()).hexdigest()
                for image in class_images
            }
            duplicate_count_by_class.append(
                int(class_images.shape[0] - len(hashes))
            )
        flattened = images.reshape(images.shape[0], -1)
        image_std = flattened.std(axis=1)

        step_results.append(
            {
                **metrics,
                "steps": steps,
                "sampling_seconds": generated["sampling_seconds"],
                "transitions": generated["transition_count"],
                "inference_seconds": inference_seconds,
                "seed": seed,
                "initial_noise_sha256": generated["initial_noise_sha256"],
                "checkpoint_sha256": classifier_sha_before,
                "classifier_weights_sha256": classifier_weights_before,
                "prediction_csv": str(per_step_csv.resolve()),
                "diversity_metrics": {
                    "pixel_variance_by_class": pixel_variance_by_class,
                    "blank_ratio_by_class": blank_ratio_by_class,
                    "first_20_pairwise_mse_by_class": pairwise_mse_by_class,
                    "exact_duplicate_count_by_class": duplicate_count_by_class,
                    "total_exact_duplicate_images": int(
                        sum(duplicate_count_by_class)
                    ),
                    "global_pixel_std": float(images.std()),
                    "minimum_per_image_pixel_std": float(image_std.min()),
                    "near_black_fraction": float((images < -0.95).mean()),
                    "near_white_fraction": float((images > 0.95).mean()),
                    "finite": bool(np.isfinite(images).all()),
                    "note": "Auxiliary pixel statistics, not FID.",
                },
            }
        )
        del images, image_tensor, output

    save_combined_predictions_csv(
        output_dir / "predictions_all_steps.csv",
        step_records=[
            {
                "predictions": [
                    row
                    for row in all_prediction_rows
                    if row["step"] == result["steps"]
                ]
            }
            for result in step_results
        ],
    )
    save_accuracy_plot(step_results, output_dir / "accuracy_vs_steps.png")
    save_inference_time_plot(
        step_results,
        output_dir / "inference_time_vs_steps.png",
    )
    save_summary_table(step_results, output_dir / "accuracy_time_summary.png")
    selected_failures = select_failure_records(all_failure_records)
    save_failure_gallery(selected_failures, output_dir / "failure_gallery.png")

    # Generate an auxiliary cross-seed panel. These extra samples are never used
    # for the accuracy denominators above.
    conditional_checkpoint = Path(comparison["conditional_checkpoint"])
    conditional_model, _ = load_model_checkpoint(conditional_checkpoint, device)
    conditional_model.eval()
    conditional_weights_before_diversity = state_dict_sha256(conditional_model)
    schedule = DiffusionSchedule(
        num_timesteps=conditional_model.num_timesteps
    ).to(device)
    cross_seed_samples = {}
    cross_seed_hashes = {}
    seeds = [seed, *args.diversity_seeds]
    for diversity_seed in seeds:
        if diversity_seed == seed:
            with np.load(
                samples_dir / f"conditional_samples_steps_{args.diversity_step:03d}.npz"
            ) as archive:
                images = archive["images"]
                labels = archive["requested_labels"]
            initial_hash = comparison["steps"][
                [int(record["steps"]) for record in comparison["steps"]].index(
                    args.diversity_step
                )
            ]["initial_noise_sha256"]
        else:
            initial_noise, generated = generate_conditional_sets(
                conditional_model,
                schedule,
                samples_per_class=args.diversity_samples_per_class,
                batch_size=CLASS_COUNT * args.diversity_samples_per_class,
                step_counts=[args.diversity_step],
                eta=0.0,
                seed=diversity_seed,
                device=device,
                cpu_threads=args.cpu_threads,
            )
            images = generated[0].samples.numpy()
            labels = generated[0].labels.numpy()
            initial_hash = generated[0].initial_noise_sha256
        per_class = []
        for class_index in range(CLASS_COUNT):
            per_class.append(
                images[labels == class_index][
                    : args.diversity_samples_per_class
                ]
            )
        cross_seed_samples[diversity_seed] = per_class
        cross_seed_hashes[diversity_seed] = initial_hash

    stacked = np.stack(
        [
            np.stack(cross_seed_samples[diversity_seed])
            for diversity_seed in seeds
        ]
    )
    cross_seed_path = output_dir / "cross_seed_diversity_samples.npz"
    np.savez_compressed(
        cross_seed_path,
        seeds=np.asarray(seeds, dtype=np.int64),
        labels=np.repeat(np.arange(CLASS_COUNT, dtype=np.int64), args.diversity_samples_per_class),
        images=stacked,
        steps=np.asarray(args.diversity_step, dtype=np.int64),
        eta=np.asarray(0.0, dtype=np.float32),
        initial_noise_sha256=np.asarray(
            [cross_seed_hashes[seed_value] for seed_value in seeds]
        ),
    )
    save_diversity_panel(
        cross_seed_samples,
        output_dir / "diversity_panel.png",
    )
    conditional_weights_after_diversity = state_dict_sha256(conditional_model)
    if conditional_weights_before_diversity != conditional_weights_after_diversity:
        raise RuntimeError("conditional model weights changed during diversity sampling")

    classifier_sha_after = file_sha256(classifier_path)
    classifier_weights_after = model_weights_sha256(classifier)
    if (
        classifier_sha_before != classifier_sha_after
        or classifier_weights_before != classifier_weights_after
    ):
        raise RuntimeError("classifier checkpoint or weights changed during evaluation")

    summary_csv = output_dir / "accuracy_time_summary.csv"
    with summary_csv.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "steps",
                "sample_count",
                "accuracy",
                "mean_confidence",
                "correct_mean_confidence",
                "error_mean_confidence",
                "sampling_seconds",
                "inference_seconds",
            ],
        )
        writer.writeheader()
        for result in step_results:
            writer.writerow(
                {
                    key: result[key]
                    for key in writer.fieldnames
                }
            )

    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "classifier_checkpoint": str(classifier_path),
        "classifier_checkpoint_sha256_before": classifier_sha_before,
        "classifier_checkpoint_sha256_after": classifier_sha_after,
        "classifier_weights_sha256_before": classifier_weights_before,
        "classifier_weights_sha256_after": classifier_weights_after,
        "classifier_parameters": sum(
            parameter.numel() for parameter in classifier.parameters()
        ),
        "classifier_test_accuracy": classifier_payload.get("test_accuracy"),
        "classifier_inputs": "generated images only; requested labels used only after prediction",
        "generated_checkpoint": comparison["conditional_checkpoint"],
        "generated_checkpoint_sha256": comparison["checkpoint_sha256_before"],
        "seed": seed,
        "initial_noise_sha256": comparison["initial_noise_sha256"],
        "all_steps_same_initial_noise": len(initial_noise_hashes) == 1,
        "device": str(device),
        "cpu_threads": args.cpu_threads,
        "python_version": comparison["python_version"],
        "torch_version": comparison["torch_version"],
        "steps": step_results,
        "failures_selected_rule": (
            "For each step, sort all misclassified samples by ascending confidence "
            "then sample_index; take the first 6. No successful samples are substituted."
        ),
        "failure_gallery_count": len(selected_failures),
        "diversity_panel": {
            "steps": args.diversity_step,
            "samples_per_class_per_seed": args.diversity_samples_per_class,
            "seeds": seeds,
            "initial_noise_sha256": cross_seed_hashes,
            "conditional_weights_sha256_before": conditional_weights_before_diversity,
            "conditional_weights_sha256_after": conditional_weights_after_diversity,
            "conditional_weights_unchanged": True,
            "archive": str(cross_seed_path),
            "note": "Auxiliary diversity samples; not included in conditional accuracy denominators.",
        },
        "summary_table_csv": str(summary_csv),
        "summary_table_png": str(output_dir / "accuracy_time_summary.png"),
        "accuracy_curve": str(output_dir / "accuracy_vs_steps.png"),
        "inference_time_curve": str(output_dir / "inference_time_vs_steps.png"),
        "failure_gallery": str(output_dir / "failure_gallery.png"),
        "diversity_panel_image": str(output_dir / "diversity_panel.png"),
        "not_fid": True,
    }
    summary_path = output_dir / "conditional_accuracy_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"summary={summary_path}")
    for result in step_results:
        print(
            f"steps={result['steps']} accuracy={result['accuracy']:.6f} "
            f"inference_seconds={result['inference_seconds']:.6f}"
        )
    print(f"weights_unchanged={classifier_sha_before == classifier_sha_after}")
```

**程序入口。** 只有直接执行模块时才调用 `main()`；被 import 时不会自动运行训练或采样。

```python
if __name__ == "__main__":
    main()
```

## 12. `src/step_comparison.py` - DDPM 步数对比实验

用同一检查点、seed 和初始噪声运行 1000/200/50 步，记录耗时并绘制合并图。

**导入与常量。** 这些语句准备依赖、文件路径和全局配置。

```python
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
```

### parse_args

**这段代码做什么：** 定义 1000/200/50 对比所用的检查点、seed、网格和线程数。

源码位置：`src/step_comparison.py:29-44`

```python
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
```

### make_montage

**这段代码做什么：** 把 64 张样本拼成一张 8×8 的灰度画布。

源码位置：`src/step_comparison.py:47-57`

```python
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
```

### save_combined_figure

**这段代码做什么：** 把 1000/200/50 三张大网格并排输出到一张报告图，并标注各自真实耗时。

源码位置：`src/step_comparison.py:60-90`

```python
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
```

### main

**这段代码做什么：** 显式创建一个初始噪声张量并传给三种 DDPM 方法；保存三个单图、一个 JSON，并重新运行 200 步检查复现。

源码位置：`src/step_comparison.py:93-249`

```python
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
```

**程序入口。** 只有直接执行模块时才调用 `main()`；被 import 时不会自动运行训练或采样。

```python
if __name__ == "__main__":
    main()
```

## 13. `src/ddim_comparison.py` - DDIM 对比实验

运行 DDPM 与 DDIM eta=0 的多组步数，并检查 DDIM 的确定性复现。

**导入与常量。** 这些语句准备依赖、文件路径和全局配置。

```python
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
```

### make_montage

**这段代码做什么：** 把条件/无条件样本组合成拼图，专用于 DDIM 对比图。

源码位置：`src/ddim_comparison.py:28-37`

```python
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
```

### save_comparison_figure

**这段代码做什么：** 绘制 DDPM 与 DDIM 六组结果的合并图。

源码位置：`src/ddim_comparison.py:40-67`

```python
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
```

### main

**这段代码做什么：** 在同一检查点和同一噪声下运行 DDPM 1000/200/50 与 DDIM 50/20/10，并验证 eta=0 的确定性路径。

源码位置：`src/ddim_comparison.py:70-246`

```python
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
```

**程序入口。** 只有直接执行模块时才调用 `main()`；被 import 时不会自动运行训练或采样。

```python
if __name__ == "__main__":
    main()
```

## 14. `src/conditional_samples.py` - 类别条件样本

用条件模型为 0-9 每类生成若干样本，并生成 null-class 无条件对照。

**导入与常量。** 这些语句准备依赖、文件路径和全局配置。

```python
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
```

### build_class_montage

**这段代码做什么：** 把每类样本排成一行，组合成 10 类样本网格。

源码位置：`src/conditional_samples.py:20-31`

```python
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
```

### save_grid

**这段代码做什么：** 保存带类别行名或无条件行的灰度图。

源码位置：`src/conditional_samples.py:34-69`

```python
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
```

### save_side_by_side

**这段代码做什么：** 把条件生成和 null-class 无条件生成并排比较。

源码位置：`src/conditional_samples.py:72-108`

```python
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
```

### main

**这段代码做什么：** 加载条件 best 检查点，为类别 0-9 各生成 8 张图；再以 labels=None 走 null-class 路线生成对照。

源码位置：`src/conditional_samples.py:111-237`

```python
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
```

**程序入口。** 只有直接执行模块时才调用 `main()`；被 import 时不会自动运行训练或采样。

```python
if __name__ == "__main__":
    main()
```

## 15. `src/overfit_diagnostic.py` - 单批过拟合诊断

固定一个小 batch 反复训练，用固定 probe 检验代码能否真正降低损失并生成有效样本。

**导入与常量。** 这些语句准备依赖、文件路径和全局配置。

```python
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
```

### parse_args

**这段代码做什么：** 定义过拟合诊断的训练步数、固定 batch、学习率和输出目录。

源码位置：`src/overfit_diagnostic.py:28-49`

```python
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
        default=Path("artifacts/diagnostics/overfit_16"),
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cpu",
    )
    return parser.parse_args()
```

### validate_args

**这段代码做什么：** 检查诊断参数和 CUDA 可用性。

源码位置：`src/overfit_diagnostic.py:52-66`

```python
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
```

### build_fixed_batch

**这段代码做什么：** 用固定 seed 从 MNIST 中抽取同一小批样本。

源码位置：`src/overfit_diagnostic.py:69-81`

```python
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
```

### probe_loss

**这段代码做什么：** 在固定图片、固定噪声和固定时间步上计算 loss；由于输入不随 step 改变，便于判断模型是否真的在学习。

源码位置：`src/overfit_diagnostic.py:84-107`

```python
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
```

### save_prediction_comparison

**这段代码做什么：** 并列展示原始图片和模型预测的 x0。

源码位置：`src/overfit_diagnostic.py:110-146`

```python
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
```

### save_loss_plot

**这段代码做什么：** 绘制随机训练 loss 与固定 probe loss 两条曲线。

源码位置：`src/overfit_diagnostic.py:149-189`

```python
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
```

### main

**这段代码做什么：** 固定小 batch 连续训练，保存中间/最终检查点、诊断指标和样本图。

源码位置：`src/overfit_diagnostic.py:192-505`

```python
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
```

**程序入口。** 只有直接执行模块时才调用 `main()`；被 import 时不会自动运行训练或采样。

```python
if __name__ == "__main__":
    main()
```

## 16. `src/calibrate_validation.py` - 固定验证集评估

在固定 MNIST test 子集上计算不同检查点的噪声预测 MSE，供训练校准和过拟合判断。

**导入与常量。** 这些语句准备依赖、文件路径和全局配置。

```python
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
```

### parse_args

**这段代码做什么：** 定义检查点列表、验证样本数、batch、seed 和输出 JSON。

源码位置：`src/calibrate_validation.py:17-30`

```python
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
```

### build_fixed_evaluation_set

**这段代码做什么：** 从 MNIST test 固定抽取一部分样本，并生成固定噪声和时间步。

源码位置：`src/calibrate_validation.py:33-46`

```python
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
```

### main

**这段代码做什么：** 逐个检查点计算同一 held-out 子集上的 noise-prediction MSE，用于比较 best/latest 或训练阶段的验证趋势。

源码位置：`src/calibrate_validation.py:49-118`

```python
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
```

**程序入口。** 只有直接执行模块时才调用 `main()`；被 import 时不会自动运行训练或采样。

```python
if __name__ == "__main__":
    main()
```

## 17. 建议你如何自己调试

1. 先运行 `python -m src.unet --check`，确认模型可建立且参数量低于 5M。
2. 用 `--data-limit 32 --epochs 1 --batch-size 16` 做最小训练。
3. 查看生成的 `train_metrics.csv`，确认 loss 是有限数值。
4. 用生成的检查点运行 20 步或 50 步 DDIM，先减少等待时间。
5. 出问题时先看报错的 dtype、device、shape 和文件路径；本项目的函数会尽量提前给出这些错误。

说明：完整代码块保留原始 import 和函数正文；中文说明位于每个代码块之前，
阅读时先看说明，再看代码。
