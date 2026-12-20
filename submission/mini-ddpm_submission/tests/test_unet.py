import pytest
import torch

from src.unet import (
    MAX_TRAINABLE_PARAMETERS,
    UNet,
    count_trainable_parameters,
    validate_parameter_budget,
)


@pytest.fixture(scope="module")
def model() -> UNet:
    torch.manual_seed(123)
    return UNet().cpu()


@pytest.mark.parametrize("batch_size", [1, 4])
def test_forward_output_shape(model: UNet, batch_size: int) -> None:
    x = torch.randn(batch_size, 1, 32, 32)
    timesteps = torch.arange(batch_size, dtype=torch.long)

    with torch.no_grad():
        output = model(x, timesteps)

    assert output.shape == x.shape
    assert output.dtype == x.dtype


def test_different_timesteps_have_different_embeddings(model: UNet) -> None:
    timesteps = torch.tensor([0, 500, 999], dtype=torch.long)

    embeddings = model.time_mlp(model.time_embedding(timesteps))

    assert embeddings.shape == (3, model.time_embedding_dim)
    assert not torch.allclose(embeddings[0], embeddings[1])
    assert not torch.allclose(embeddings[1], embeddings[2])


def test_parameter_count_is_strictly_below_five_million(model: UNet) -> None:
    parameter_count = count_trainable_parameters(model)

    assert parameter_count == validate_parameter_budget(model)
    assert parameter_count < MAX_TRAINABLE_PARAMETERS


def test_parameter_budget_guard_rejects_exceeded_limit() -> None:
    small_model = torch.nn.Linear(2, 2)

    with pytest.raises(RuntimeError, match="parameter budget exceeded"):
        validate_parameter_budget(small_model, max_parameters=4)


def test_cpu_forward_is_finite(model: UNet) -> None:
    model.eval()
    x = torch.randn(2, 1, 32, 32, device="cpu")
    timesteps = torch.tensor([0, 999], dtype=torch.long, device="cpu")

    with torch.no_grad():
        output = model(x, timesteps)

    assert output.device.type == "cpu"
    assert torch.isfinite(output).all()


def test_invalid_timestep_shape_has_clear_error(model: UNet) -> None:
    x = torch.zeros(2, 1, 32, 32)

    with pytest.raises(ValueError, match=r"shape \[B\]"):
        model(x, torch.tensor([[1, 2]], dtype=torch.long))


def test_class_conditioning_changes_embedding_and_stays_under_budget() -> None:
    unconditional = UNet()
    conditional = UNet(num_classes=10, class_embedding_dim=64)
    embeddings = conditional.embed_class_labels(
        torch.tensor([0, 1, 9], dtype=torch.long)
    )

    assert embeddings.shape == (3, conditional.time_embedding_dim)
    assert not torch.allclose(embeddings[0], embeddings[1])
    assert not torch.allclose(embeddings[1], embeddings[2])
    assert count_trainable_parameters(conditional) < MAX_TRAINABLE_PARAMETERS
    assert (
        count_trainable_parameters(conditional)
        > count_trainable_parameters(unconditional)
    )


def test_conditional_model_supports_unconditional_path() -> None:
    model = UNet(num_classes=10)
    x = torch.randn(2, 1, 32, 32)
    timesteps = torch.tensor([10, 500], dtype=torch.long)
    labels = torch.tensor([0, 9], dtype=torch.long)

    with torch.no_grad():
        conditional_output = model(x, timesteps, class_labels=labels)
        unconditional_output = model(x, timesteps)

    assert conditional_output.shape == x.shape
    assert unconditional_output.shape == x.shape
    assert torch.isfinite(conditional_output).all()
    assert torch.isfinite(unconditional_output).all()


@pytest.mark.parametrize("labels", [[-1, 0], [10, 11]])
def test_conditional_label_range_is_checked(labels: list[int]) -> None:
    model = UNet(num_classes=10)
    x = torch.zeros(2, 1, 32, 32)
    timesteps = torch.tensor([1, 2], dtype=torch.long)

    with pytest.raises(ValueError, match="class_labels"):
        model(x, timesteps, class_labels=torch.tensor(labels))


def test_old_unconditional_state_does_not_load_as_conditional() -> None:
    unconditional = UNet()
    conditional = UNet(num_classes=10)

    with pytest.raises(RuntimeError, match="Missing key"):
        conditional.load_state_dict(unconditional.state_dict(), strict=True)
