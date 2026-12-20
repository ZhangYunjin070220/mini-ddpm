from pathlib import Path

import pytest
import torch
from torch import nn

from src.diffusion import DiffusionSchedule
from src.sample import (
    ancestral_posterior,
    ancestral_sample,
    ddim_sample,
    generalized_posterior,
    make_sampling_timesteps,
    save_sample_grid,
    spaced_sample,
)
from src.unet import UNet


class TinyNoiseModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, x: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        time_scale = (timestep.float() / 1000.0).reshape(-1, 1, 1, 1)
        return self.scale * (0.5 * x + time_scale)


def test_spaced_sampling_with_tiny_model_shape_and_range() -> None:
    schedule = DiffusionSchedule()
    model = TinyNoiseModel()

    result = spaced_sample(
        model,
        schedule,
        batch_size=4,
        num_steps=5,
        seed=7,
        device="cpu",
    )

    assert result.samples.shape == (4, 1, 32, 32)
    assert result.samples.min().item() >= -1.0
    assert result.samples.max().item() <= 1.0
    assert torch.isfinite(result.samples).all()
    assert result.elapsed_seconds > 0


@pytest.mark.parametrize("num_steps", [1, 50, 1000])
def test_sampling_timetables_have_correct_endpoints(num_steps: int) -> None:
    timesteps = make_sampling_timesteps(num_steps)

    assert timesteps[0].item() == 999
    assert timesteps[-1].item() == 0
    assert torch.all(timesteps[1:] < timesteps[:-1])
    assert torch.unique(timesteps).numel() == timesteps.numel()


def test_full_schedule_is_every_standard_adjacent_timestep() -> None:
    expected = torch.arange(999, -1, -1)
    actual = make_sampling_timesteps(1000)

    assert torch.equal(actual, expected)
    assert actual.numel() == 1000


def test_adjacent_generalized_transition_matches_standard_formulas() -> None:
    schedule = DiffusionSchedule()
    t = 10
    s = 9
    x_t = torch.tensor([[[[0.2]]], [[[-0.4]]]], dtype=torch.float32)
    x_0 = torch.tensor([[[[0.8]]], [[[0.3]]]], dtype=torch.float32)

    standard_mean, standard_variance = ancestral_posterior(
        x_t,
        x_0,
        t,
        schedule,
    )
    generalized_mean, generalized_variance = generalized_posterior(
        x_t,
        x_0,
        t,
        s,
        schedule,
    )

    alpha_bar_t = schedule.alpha_bars[t].item()
    alpha_bar_s = schedule.alpha_bars[s].item()
    beta_t = schedule.betas[t].item()
    expected_x_0_coef = (
        (alpha_bar_s**0.5) * beta_t / (1.0 - alpha_bar_t)
    )
    expected_x_t_coef = (
        (alpha_bar_t / alpha_bar_s) ** 0.5
        * (1.0 - alpha_bar_s)
        / (1.0 - alpha_bar_t)
    )
    expected_variance = beta_t * (1.0 - alpha_bar_s) / (1.0 - alpha_bar_t)
    expected_mean = expected_x_0_coef * x_0 + expected_x_t_coef * x_t

    torch.testing.assert_close(generalized_mean, expected_mean)
    torch.testing.assert_close(generalized_mean, standard_mean)
    torch.testing.assert_close(
        generalized_variance,
        torch.tensor(expected_variance, dtype=generalized_variance.dtype),
    )
    torch.testing.assert_close(generalized_variance, standard_variance)


def test_full_generalized_sampling_matches_ancestral_sampling() -> None:
    schedule = DiffusionSchedule()
    model = TinyNoiseModel()

    standard = ancestral_sample(
        model,
        schedule,
        batch_size=2,
        seed=123,
        device="cpu",
    )
    generalized = spaced_sample(
        model,
        schedule,
        batch_size=2,
        num_steps=1000,
        seed=123,
        device="cpu",
    )

    torch.testing.assert_close(
        generalized.samples,
        standard.samples,
        rtol=1e-5,
        atol=1e-6,
    )


def test_sampling_has_no_gradients_and_is_reproducible() -> None:
    schedule = DiffusionSchedule()
    model = TinyNoiseModel()

    first = spaced_sample(
        model,
        schedule,
        batch_size=2,
        num_steps=4,
        seed=91,
        device="cpu",
    )
    second = spaced_sample(
        model,
        schedule,
        batch_size=2,
        num_steps=4,
        seed=91,
        device="cpu",
    )
    deterministic_first = spaced_sample(
        model,
        schedule,
        batch_size=2,
        num_steps=4,
        seed=91,
        device="cpu",
        stochastic=False,
    )
    deterministic_second = spaced_sample(
        model,
        schedule,
        batch_size=2,
        num_steps=4,
        seed=91,
        device="cpu",
        stochastic=False,
    )

    assert not first.samples.requires_grad
    assert not deterministic_first.samples.requires_grad
    assert all(parameter.grad is None for parameter in model.parameters())
    assert torch.equal(first.samples, second.samples)
    assert torch.equal(deterministic_first.samples, deterministic_second.samples)


def test_sampling_accepts_explicit_shared_initial_noise() -> None:
    schedule = DiffusionSchedule()
    model = TinyNoiseModel()
    initial_noise = torch.randn(2, 1, 32, 32, generator=torch.Generator().manual_seed(77))

    first = spaced_sample(
        model,
        schedule,
        batch_size=2,
        num_steps=4,
        seed=91,
        device="cpu",
        initial_noise=initial_noise,
    )
    second = spaced_sample(
        model,
        schedule,
        batch_size=2,
        num_steps=4,
        seed=91,
        device="cpu",
        initial_noise=initial_noise,
    )

    assert torch.equal(first.samples, second.samples)


def test_ddim_is_deterministic_and_does_not_mutate_model() -> None:
    schedule = DiffusionSchedule()
    model = TinyNoiseModel()
    initial_noise = torch.randn(
        2,
        1,
        32,
        32,
        generator=torch.Generator().manual_seed(77),
    )
    before = {
        name: tuple(parameter.shape)
        for name, parameter in model.named_parameters()
    }
    before_count = sum(parameter.numel() for parameter in model.parameters())

    first = ddim_sample(
        model,
        schedule,
        batch_size=2,
        num_steps=10,
        eta=0.0,
        seed=91,
        device="cpu",
        initial_noise=initial_noise,
    )
    second = ddim_sample(
        model,
        schedule,
        batch_size=2,
        num_steps=10,
        eta=0.0,
        seed=91,
        device="cpu",
        initial_noise=initial_noise,
    )
    after = {
        name: tuple(parameter.shape)
        for name, parameter in model.named_parameters()
    }
    after_count = sum(parameter.numel() for parameter in model.parameters())

    assert first.samples.shape == initial_noise.shape
    assert torch.isfinite(first.samples).all()
    assert not first.samples.requires_grad
    assert torch.equal(first.samples, second.samples)
    assert before == after
    assert before_count == after_count


def test_ddim_schedule_is_strictly_decreasing() -> None:
    timesteps = make_sampling_timesteps(20)

    assert timesteps[0].item() == 999
    assert timesteps[-1].item() == 0
    assert torch.all(timesteps[1:] < timesteps[:-1])


def test_ddim_eta_positive_uses_reproducible_random_noise() -> None:
    schedule = DiffusionSchedule()
    model = TinyNoiseModel()
    initial_noise = torch.randn(
        2,
        1,
        32,
        32,
        generator=torch.Generator().manual_seed(77),
    )

    deterministic = ddim_sample(
        model,
        schedule,
        batch_size=2,
        num_steps=10,
        eta=0.0,
        seed=91,
        device="cpu",
        initial_noise=initial_noise,
    )
    stochastic_first = ddim_sample(
        model,
        schedule,
        batch_size=2,
        num_steps=10,
        eta=0.5,
        seed=91,
        device="cpu",
        initial_noise=initial_noise,
    )
    stochastic_second = ddim_sample(
        model,
        schedule,
        batch_size=2,
        num_steps=10,
        eta=0.5,
        seed=91,
        device="cpu",
        initial_noise=initial_noise,
    )

    assert torch.equal(stochastic_first.samples, stochastic_second.samples)
    assert not torch.equal(deterministic.samples, stochastic_first.samples)


def test_conditional_ddim_sampling_accepts_class_labels() -> None:
    schedule = DiffusionSchedule()
    model = UNet(num_classes=10)
    labels = torch.tensor([0, 1, 2, 9], dtype=torch.long)

    result = ddim_sample(
        model,
        schedule,
        batch_size=4,
        num_steps=4,
        eta=0.0,
        seed=17,
        device="cpu",
        class_labels=labels,
    )

    assert result.samples.shape == (4, 1, 32, 32)
    assert torch.isfinite(result.samples).all()


def test_sample_grid_saves_single_batch(tmp_path: Path) -> None:
    samples = torch.rand(4, 1, 32, 32) * 2 - 1
    output = tmp_path / "samples.png"

    saved = save_sample_grid(
        samples,
        grid_size=2,
        steps=50,
        elapsed_seconds=1.25,
        seed=3,
        output_path=output,
    )

    assert saved == output.resolve()
    assert saved.is_file()
    assert saved.stat().st_size > 0
