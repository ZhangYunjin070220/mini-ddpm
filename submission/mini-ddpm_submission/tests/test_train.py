from pathlib import Path

import pytest
import torch
from torch.utils.data import TensorDataset

from src.data import create_data_loader
from src.diffusion import DiffusionSchedule
from src.train import load_checkpoint, save_checkpoint, train_step
from src.unet import UNet


@pytest.fixture(scope="module")
def training_components():
    torch.manual_seed(321)
    model = UNet().cpu()
    schedule = DiffusionSchedule().cpu()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    return model, schedule, optimizer


def test_one_batch_forward_loss_and_backward(training_components) -> None:
    model, schedule, optimizer = training_components
    x_0 = torch.randn(2, 1, 32, 32)

    step = train_step(model, schedule, optimizer, x_0)

    assert step.loss.ndim == 0
    assert torch.isfinite(step.loss)
    assert step.x_t.shape == x_0.shape
    assert step.predicted_noise.shape == x_0.shape
    assert step.target_noise.shape == x_0.shape
    assert step.timesteps.shape == (x_0.shape[0],)
    assert torch.isfinite(step.x_t).all()
    assert torch.isfinite(step.predicted_noise).all()
    assert torch.isfinite(step.target_noise).all()


def test_checkpoint_save_and_restore(tmp_path: Path) -> None:
    torch.manual_seed(12)
    model = UNet().cpu()
    schedule = DiffusionSchedule().cpu()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
    train_step(model, schedule, optimizer, torch.randn(1, 1, 32, 32))

    checkpoint_path = tmp_path / "latest.pt"
    config = {"seed": 12, "training": {"epochs": 1}}
    save_checkpoint(
        checkpoint_path,
        model=model,
        optimizer=optimizer,
        schedule=schedule,
        config=config,
        epoch=0,
        resume_epoch=1,
        global_step=1,
        samples_seen=1,
        best_loss=0.75,
    )

    restored_model = UNet().cpu()
    restored_schedule = DiffusionSchedule().cpu()
    restored_optimizer = torch.optim.AdamW(restored_model.parameters(), lr=1e-4)
    payload = load_checkpoint(
        checkpoint_path,
        model=restored_model,
        optimizer=restored_optimizer,
        schedule=restored_schedule,
    )

    assert payload["resume_epoch"] == 1
    assert payload["global_step"] == 1
    assert payload["samples_seen"] == 1
    assert payload["best_loss"] == pytest.approx(0.75)
    for (name, original), (restored_name, restored) in zip(
        model.state_dict().items(),
        restored_model.state_dict().items(),
    ):
        assert name == restored_name
        assert torch.equal(original, restored)


def test_dataloader_model_and_timestep_dimensions_match() -> None:
    dataset = TensorDataset(torch.randn(8, 1, 32, 32), torch.arange(8))
    loader = create_data_loader(
        dataset,
        batch_size=4,
        num_workers=0,
        seed=9,
        shuffle=False,
    )
    images, _ = next(iter(loader))
    timesteps = torch.randint(0, 1000, (images.shape[0],), dtype=torch.long)
    model = UNet()

    with torch.no_grad():
        output = model(images, timesteps)

    assert images.ndim == 4
    assert timesteps.shape == (images.shape[0],)
    assert output.shape == images.shape


def test_conditional_train_step_applies_label_dropout() -> None:
    torch.manual_seed(55)
    model = UNet(num_classes=10)
    schedule = DiffusionSchedule().cpu()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    step = train_step(
        model,
        schedule,
        optimizer,
        torch.randn(4, 1, 32, 32),
        class_labels=torch.tensor([0, 1, 2, 3], dtype=torch.long),
        label_dropout=0.5,
    )

    assert torch.isfinite(step.loss)
    assert step.used_class_labels is not None
    assert step.used_class_labels.shape == (4,)
    assert torch.all(step.used_class_labels >= 0)
    assert torch.all(step.used_class_labels <= model.null_class_index)
