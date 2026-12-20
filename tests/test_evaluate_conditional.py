import json
from pathlib import Path

import pytest
import numpy as np
import torch
from torch import nn

from src.diffusion import DiffusionSchedule
from src.evaluate_conditional import (
    ConditionalSampleSet,
    build_balanced_labels,
    generate_conditional_sets,
    save_sample_archive,
    save_step_metadata,
    validate_conditional_model,
    validate_requested_labels,
)
from src.unet import UNet


class TinyConditionalModel(nn.Module):
    num_classes = 10
    num_timesteps = 1000

    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.05))

    def forward(
        self,
        x: torch.Tensor,
        timestep: torch.Tensor,
        class_labels: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if class_labels is None:
            class_scale = 0.0
        else:
            class_scale = class_labels.float().reshape(-1, 1, 1, 1) / 10.0
        return self.scale * x + class_scale * 0.001


def test_balanced_labels_are_exact_and_reproducible() -> None:
    labels = build_balanced_labels(7)

    assert labels.tolist() == list(range(10)) * 7
    assert labels.shape == (70,)
    assert torch.equal(labels, build_balanced_labels(7))
    assert [labels.tolist().count(index) for index in range(10)] == [7] * 10


def test_conditional_label_range_is_strict_for_evaluation() -> None:
    with pytest.raises(ValueError, match=r"\[0, 9\]"):
        validate_requested_labels(torch.tensor([0, 10]))
    with pytest.raises(ValueError, match=r"\[0, 9\]"):
        validate_requested_labels(torch.tensor([-1, 0]))


def test_old_unconditional_model_is_rejected() -> None:
    with pytest.raises(ValueError, match="10-class conditional"):
        validate_conditional_model(UNet())


def test_multi_step_sampling_uses_same_noise_labels_and_frozen_weights() -> None:
    torch.manual_seed(123)
    model = TinyConditionalModel()
    schedule = DiffusionSchedule()
    before = {
        name: parameter.detach().clone()
        for name, parameter in model.state_dict().items()
    }

    noise, results = generate_conditional_sets(
        model,
        schedule,
        samples_per_class=2,
        batch_size=20,
        step_counts=[10, 20],
        eta=0.0,
        seed=321,
        device=torch.device("cpu"),
        cpu_threads=2,
    )

    assert noise.shape == (20, 1, 32, 32)
    assert [result.samples.shape for result in results] == [(20, 1, 32, 32)] * 2
    assert all(
        result.labels.tolist() == list(range(10)) * 2
        for result in results
    )
    assert results[0].initial_noise_sha256 == results[1].initial_noise_sha256
    assert all(
        torch.equal(before[name], parameter)
        for name, parameter in model.state_dict().items()
    )


def test_same_seed_repeats_conditional_samples() -> None:
    torch.manual_seed(123)
    model = TinyConditionalModel()
    schedule = DiffusionSchedule()

    kwargs = {
        "samples_per_class": 1,
        "batch_size": 10,
        "step_counts": [10],
        "eta": 0.0,
        "seed": 321,
        "device": torch.device("cpu"),
        "cpu_threads": 2,
    }
    _, first = generate_conditional_sets(model, schedule, **kwargs)
    _, second = generate_conditional_sets(model, schedule, **kwargs)

    assert torch.equal(first[0].samples, second[0].samples)


def test_sample_archive_preserves_requested_order(tmp_path: Path) -> None:
    labels = build_balanced_labels(2)
    sample_set = ConditionalSampleSet(
        steps=10,
        samples=torch.zeros(20, 1, 32, 32),
        labels=labels,
        initial_noise_sha256="abc",
        elapsed_seconds=1.0,
        schedule_first=999,
        schedule_last=0,
        transition_count=9,
    )
    output = tmp_path / "samples.npz"

    save_sample_archive(
        sample_set,
        seed=321,
        eta=0.0,
        output_path=output,
    )

    with output.open("rb") as stream:
        archive = np.load(stream)
        assert archive["images"].shape == (20, 1, 32, 32)
        assert archive["requested_labels"].tolist() == list(range(10)) * 2
        assert archive["sample_order"].tolist() == list(range(20))


def test_step_metadata_is_self_contained(tmp_path: Path) -> None:
    metadata = {
        "checkpoint_sha256_before": "before",
        "checkpoint_sha256_after": "after",
        "seed": 321,
        "steps": [],
    }
    record = {
        "steps": 10,
        "sample_count": 20,
        "requested_labels": list(range(10)) * 2,
    }

    path = save_step_metadata(tmp_path, metadata, record)
    payload = json.loads(path.read_text(encoding="utf-8"))

    assert payload["seed"] == 321
    assert payload["step_result"] == record
