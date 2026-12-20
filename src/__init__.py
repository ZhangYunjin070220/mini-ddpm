"""Core modules for the mini DDPM project."""

__all__ = ["DiffusionSchedule", "UNet", "get_mnist_dataloaders"]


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
