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


def select_device(requested: str) -> torch.device:
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested, but CUDA is unavailable")
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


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


if __name__ == "__main__":
    main()
