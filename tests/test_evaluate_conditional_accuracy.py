import numpy as np
import pytest
import torch

from src.mnist_classifier import ClassificationOutput
from src.evaluate_conditional_accuracy import (
    save_combined_predictions_csv,
    select_failure_records,
    summarise_predictions,
    validate_generated_archive,
)


def test_conditional_metrics_use_all_samples() -> None:
    requested = np.array([0, 0, 1, 1], dtype=np.int64)
    output = ClassificationOutput(
        logits=torch.zeros(4, 10),
        probabilities=torch.full((4, 10), 0.1),
        predicted_labels=torch.tensor([0, 1, 1, 1]),
        confidence=torch.tensor([0.9, 0.7, 0.8, 0.6]),
    )

    metrics, correct, confusion = summarise_predictions(requested, output)

    assert correct.tolist() == [True, False, True, True]
    assert metrics["sample_count"] == 4
    assert metrics["correct_count"] == 3
    assert metrics["accuracy"] == 0.75
    assert metrics["error_mean_confidence"] == pytest.approx(0.7)
    assert confusion.sum().item() == 4


def test_failure_selection_is_deterministic_and_errors_only() -> None:
    records = [
        {"steps": 10, "sample_index": 5, "correct": False, "confidence": 0.2},
        {"steps": 10, "sample_index": 1, "correct": False, "confidence": 0.2},
        {"steps": 10, "sample_index": 2, "correct": True, "confidence": 0.99},
        {"steps": 20, "sample_index": 3, "correct": False, "confidence": 0.1},
    ]

    selected = select_failure_records(records, per_step=2)

    assert [(record["steps"], record["sample_index"]) for record in selected] == [
        (10, 1),
        (10, 5),
        (20, 3),
    ]


def test_generated_archive_validation_checks_balanced_labels() -> None:
    images = np.zeros((20, 1, 32, 32), dtype=np.float32)
    labels = np.tile(np.arange(10, dtype=np.int64), 2)
    order = np.arange(20, dtype=np.int64)

    payload = {"images": images, "requested_labels": labels, "sample_order": order}

    class Archive(dict):
        def __getitem__(self, key):
            return super().__getitem__(key)

    checked = validate_generated_archive(
        Archive(payload),
        expected_samples=20,
        expected_samples_per_class=2,
        expected_labels=labels,
    )

    assert checked.shape == (20, 1, 32, 32)


def test_combined_prediction_csv_preserves_required_fields(tmp_path) -> None:
    row = {
        "step": 10,
        "sample_index": 0,
        "requested_label": 3,
        "predicted_label": 8,
        "confidence": 0.6,
        "correct": False,
        "seed": 321,
        "checkpoint_sha256": "abc",
    }
    path = tmp_path / "predictions.csv"

    save_combined_predictions_csv(
        path,
        step_records=[{"predictions": [row]}],
    )

    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("step,sample_index,requested_label")
    assert "10,0,3,8,0.6,False,321,abc" in lines[1]
