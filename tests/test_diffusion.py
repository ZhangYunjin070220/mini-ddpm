import math

import pytest
import torch

from src.diffusion import DiffusionSchedule


def test_schedule_shapes_values_and_ranges() -> None:
    schedule = DiffusionSchedule()

    assert schedule.T == schedule.num_timesteps == 1000
    assert schedule.betas.shape == (1000,)
    assert schedule.alpha.shape == (1000,)
    assert schedule.alpha_bar.shape == (1000,)
    assert schedule.sqrt_alpha_bar.shape == (1000,)
    assert schedule.sqrt_one_minus_alpha_bar.shape == (1000,)
    assert schedule.betas.dtype == torch.float32
    assert schedule.betas[0].item() == pytest.approx(1e-4)
    assert schedule.betas[-1].item() == pytest.approx(0.02)
    assert torch.all(schedule.betas > 0)
    assert torch.all(schedule.betas < 1)


def test_alpha_bar_is_strictly_decreasing_and_bounded() -> None:
    schedule = DiffusionSchedule()

    assert torch.all(schedule.alpha_bar[1:] < schedule.alpha_bar[:-1])
    assert torch.all(schedule.alpha_bar > 0)
    assert torch.all(schedule.alpha_bar <= 1)
    assert 0 < schedule.alpha_bar[-1] < schedule.alpha_bar[0] <= 1


def test_adjacent_step_coefficients_follow_posterior_formulas() -> None:
    schedule = DiffusionSchedule()
    t = 321

    beta = schedule.betas[t]
    alpha = schedule.alphas[t]
    alpha_bar = schedule.alpha_bar[t]
    alpha_bar_prev = schedule.alpha_bar[t - 1]
    expected_variance = beta * (1 - alpha_bar_prev) / (1 - alpha_bar)
    expected_mean_1 = beta * torch.sqrt(alpha_bar_prev) / (1 - alpha_bar)
    expected_mean_2 = (
        (1 - alpha_bar_prev) * torch.sqrt(alpha) / (1 - alpha_bar)
    )

    torch.testing.assert_close(
        schedule.posterior_variance[t],
        expected_variance,
    )
    torch.testing.assert_close(
        schedule.posterior_mean_coef1[t],
        expected_mean_1,
    )
    torch.testing.assert_close(
        schedule.posterior_mean_coef2[t],
        expected_mean_2,
    )
    assert schedule.alpha_bars_prev[t] == schedule.alpha_bar[t - 1]


def test_q_sample_output_shape_and_dtype() -> None:
    schedule = DiffusionSchedule()
    x_0 = torch.rand(5, 1, 32, 32)
    t = torch.tensor([0, 10, 100, 500, 999], dtype=torch.long)

    output = schedule.q_sample(x_0, t)

    assert output.shape == x_0.shape
    assert output.dtype == x_0.dtype
    assert torch.isfinite(output).all()


def test_t0_and_t999_have_clearly_different_noise_levels() -> None:
    schedule = DiffusionSchedule()
    x_0 = torch.ones(2, 1, 8, 8)
    noise = torch.zeros_like(x_0)

    almost_clean = schedule.q_sample(
        x_0,
        torch.tensor([0, 0], dtype=torch.long),
        noise,
    )
    almost_noise = schedule.q_sample(
        x_0,
        torch.tensor([999, 999], dtype=torch.long),
        noise,
    )

    clean_mse = torch.mean((almost_clean - x_0) ** 2).item()
    noisy_mse = torch.mean((almost_noise - x_0) ** 2).item()
    assert clean_mse < 1e-3
    assert noisy_mse > 0.9
    assert noisy_mse > 1000 * clean_mse


def test_q_sample_is_reproducible_with_same_seed() -> None:
    schedule = DiffusionSchedule()
    x_0 = torch.randn(3, 1, 16, 16)
    t = torch.tensor([1, 500, 999], dtype=torch.long)

    torch.manual_seed(9876)
    first = schedule.q_sample(x_0, t)
    torch.manual_seed(9876)
    second = schedule.q_sample(x_0, t)

    assert torch.equal(first, second)


def test_q_sample_matches_manual_small_example() -> None:
    schedule = DiffusionSchedule(
        num_timesteps=5,
        beta_start=0.1,
        beta_end=0.2,
    )
    x_0 = torch.tensor(
        [[[[0.5]]], [[[-1.0]]]],
        dtype=torch.float32,
    )
    noise = torch.tensor(
        [[[[0.25]]], [[[-0.75]]]],
        dtype=torch.float32,
    )
    t = torch.tensor([2, 2], dtype=torch.long)

    betas = [0.1 + index * (0.2 - 0.1) / 4 for index in range(5)]
    alpha_bar = math.prod(1.0 - beta for beta in betas[:3])
    expected = (
        math.sqrt(alpha_bar) * x_0
        + math.sqrt(1.0 - alpha_bar) * noise
    )

    torch.testing.assert_close(schedule.q_sample(x_0, t, noise), expected)


@pytest.mark.parametrize(
    ("timesteps", "message"),
    [
        (torch.tensor(1), r"shape \[B\]"),
        (torch.tensor([[1, 2]]), r"shape \[B\]"),
        (torch.tensor([1.0, 2.0]), "integer dtype"),
        (torch.tensor([-1, 2]), "0 <= t < 1000"),
        (torch.tensor([0, 1000]), "0 <= t < 1000"),
    ],
)
def test_invalid_timesteps_raise_clear_errors(
    timesteps: torch.Tensor,
    message: str,
) -> None:
    schedule = DiffusionSchedule()
    x_0 = torch.zeros(2, 1, 8, 8)

    with pytest.raises((ValueError, TypeError), match=message):
        schedule.q_sample(x_0, timesteps)


def test_time_batch_and_noise_shape_errors_are_clear() -> None:
    schedule = DiffusionSchedule()
    x_0 = torch.zeros(2, 1, 8, 8)

    with pytest.raises(ValueError, match="batch size"):
        schedule.q_sample(x_0, torch.tensor([1], dtype=torch.long))

    with pytest.raises(ValueError, match="noise shape"):
        schedule.q_sample(
            x_0,
            torch.tensor([1, 2], dtype=torch.long),
            torch.zeros(1, 1, 8, 8),
        )


def test_extract_expands_scales_for_batched_image_tensors() -> None:
    schedule = DiffusionSchedule()
    t = torch.tensor([0, 500, 999], dtype=torch.long)

    extracted = schedule.extract(
        schedule.sqrt_alpha_bar,
        t,
        target_shape=(3, 1, 32, 32),
    )

    assert extracted.shape == (3, 1, 1, 1)
    torch.testing.assert_close(extracted[:, 0, 0, 0], schedule.sqrt_alpha_bar[t])
