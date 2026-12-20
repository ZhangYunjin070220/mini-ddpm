from pathlib import Path

import pytest
import torch
from torch.utils.data import TensorDataset

from src.data import create_data_loader
from src.mnist_classifier import (
    MNISTClassifier,
    assess_conditional_samples,
    classify_images,
    count_classifier_parameters,
    evaluate_classifier,
    load_classifier_checkpoint,
    model_weights_sha256,
    save_classifier_checkpoint,
    train_one_epoch,
)
from src.unet import UNet


def test_classifier_logits_and_probability_shape() -> None:
    model = MNISTClassifier()
    images = torch.rand(4, 1, 32, 32) * 2 - 1

    result = classify_images(model, images)

    assert result.logits.shape == (4, 10)
    assert result.probabilities.shape == (4, 10)
    assert result.predicted_labels.shape == (4,)
    assert result.confidence.shape == (4,)
    torch.testing.assert_close(
        result.probabilities.sum(dim=1),
        torch.ones(4),
    )


def test_classifier_checkpoint_round_trip(tmp_path: Path) -> None:
    torch.manual_seed(7)
    model = MNISTClassifier()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    dataset = TensorDataset(
        torch.rand(4, 1, 32, 32) * 2 - 1,
        torch.arange(4),
    )
    loader = create_data_loader(
        dataset,
        batch_size=4,
        num_workers=0,
        seed=5,
        shuffle=False,
    )
    train_one_epoch(model, loader, optimizer, torch.device("cpu"))
    _, _, confusion = evaluate_classifier(model, loader, torch.device("cpu"))
    checkpoint = tmp_path / "classifier.pt"
    config = {"model": {"dropout": 0.1}}
    save_classifier_checkpoint(
        checkpoint,
        model,
        config=config,
        test_accuracy=0.75,
        confusion_matrix=confusion,
    )

    restored, payload = load_classifier_checkpoint(checkpoint)

    assert payload["test_accuracy"] == pytest.approx(0.75)
    assert model_weights_sha256(model) == model_weights_sha256(restored)


def test_classifier_cpu_inference_has_no_gradients() -> None:
    model = MNISTClassifier().cpu()
    images = torch.rand(3, 1, 32, 32) * 2 - 1

    result = classify_images(model, images)

    assert not result.logits.requires_grad
    assert not result.probabilities.requires_grad
    assert all(parameter.grad is None for parameter in model.parameters())


@pytest.mark.parametrize(
    "images",
    [
        torch.zeros(2, 28, 28),
        torch.zeros(2, 2, 32, 32),
        torch.zeros(2, 1, 28, 28),
    ],
)
def test_invalid_classifier_input_shape_has_clear_error(images: torch.Tensor) -> None:
    model = MNISTClassifier()

    with pytest.raises(ValueError, match=r"shape \[B, 1, 32, 32\]"):
        model(images)


def test_classifier_rejects_out_of_range_input() -> None:
    model = MNISTClassifier()
    images = torch.full((2, 1, 32, 32), 2.0)

    with pytest.raises(ValueError, match=r"\[-1, 1\]"):
        model(images)


def test_classifier_is_independent_from_diffusion_unet() -> None:
    classifier = MNISTClassifier()
    diffusion = UNet()

    classifier_parameters = {id(parameter) for parameter in classifier.parameters()}
    diffusion_parameters = {id(parameter) for parameter in diffusion.parameters()}
    classifier_keys = set(classifier.state_dict())
    diffusion_keys = set(diffusion.state_dict())

    assert classifier_parameters.isdisjoint(diffusion_parameters)
    assert classifier_keys.isdisjoint(diffusion_keys)
    assert count_classifier_parameters(classifier) > 0


def test_conditional_assessment_uses_predictions_not_targets_as_input() -> None:
    model = MNISTClassifier()
    images = torch.rand(4, 1, 32, 32) * 2 - 1
    targets = torch.tensor([0, 0, 0, 0])

    assessment = assess_conditional_samples(model, images, targets)

    assert assessment["sample_count"] == 4
    assert assessment["classification"].predicted_labels.shape == (4,)
    assert assessment["confusion_matrix"].shape == (10, 10)
    assert assessment["confusion_matrix"].sum().item() == 4
