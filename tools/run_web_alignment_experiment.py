"""Execute and independently verify three-way DDPM/DDIM alignment.

The experiment keeps three numerical layers separate:

1. PyTorch reference reconstructed from the original training checkpoints.
2. ONNX Runtime Python CPU inference on the exported ONNX files.
3. ONNX Runtime Web WebGPU inference in a real browser, collected by
   ``tools/run_web_alignment_browser.mjs``.

The browser and Python fixtures share the same raw little-endian float32
initial-noise bytes.  This script never changes the schedule, checkpoints,
ONNX files, fixtures, DDIM formula, or PyTorch model weights.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image
from torch import Tensor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.diffusion import DiffusionSchedule  # noqa: E402
from src.sample import (  # noqa: E402
    ddim_sample,
    load_model_checkpoint,
    make_sampling_timesteps,
)

MODELS_DIR = PROJECT_ROOT / "web" / "public" / "models"
FIXTURE_DIR = PROJECT_ROOT / "web" / "public" / "fixtures"
MANIFEST_PATH = FIXTURE_DIR / "manifest.json"
SCHEDULE_PATH = MODELS_DIR / "schedule.json"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
RAW_DIR = EXPERIMENTS_DIR / "web_alignment_raw"
IMAGE_DIR = EXPERIMENTS_DIR / "web_alignment_images"
PYTHON_JSON = EXPERIMENTS_DIR / "web_alignment_python.json"
BROWSER_JSON = EXPERIMENTS_DIR / "web_alignment_browser.json"
BROWSER_REPORT_JSON = EXPERIMENTS_DIR / "web_alignment_browser_report.json"
ERROR_CHART_PNG = EXPERIMENTS_DIR / "web_alignment_error_vs_steps.png"

STEPS = (10, 20, 50, 200)
SINGLE_TIMESTEP = 999
ETA = 0.0
FLOAT32_LE = np.dtype("<f4")
IMAGE_SHAPE = (1, 1, 32, 32)
EXPECTED_ONNX_PROVIDERS = ["CPUExecutionProvider"]
LARGE_ERROR_DIAGNOSTIC_THRESHOLD = 1.0e-3


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_to_le_f32_bytes(tensor: Tensor | np.ndarray) -> bytes:
    if isinstance(tensor, Tensor):
        array = tensor.detach().cpu().contiguous().numpy()
    else:
        array = np.asarray(tensor)
    array = np.ascontiguousarray(array, dtype=FLOAT32_LE)
    return array.tobytes(order="C")


def bytes_to_float32(payload: bytes, shape: tuple[int, ...] = IMAGE_SHAPE) -> np.ndarray:
    expected = int(np.prod(shape, dtype=np.int64)) * 4
    if len(payload) != expected:
        raise ValueError(f"expected {expected} bytes for {shape}, got {len(payload)}")
    return np.frombuffer(payload, dtype=FLOAT32_LE).reshape(shape).astype(
        np.float32,
        copy=True,
    )


def relative_posix(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()


def write_binary(path: Path, payload: bytes) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return {
        "raw_file": relative_posix(path),
        "raw_bytes": len(payload),
        "sha256": sha256_bytes(payload),
    }


def tensor_summary(array: np.ndarray, raw_record: dict[str, Any]) -> dict[str, Any]:
    values = np.asarray(array, dtype=np.float32)
    finite = np.isfinite(values)
    return {
        **raw_record,
        "shape": list(values.shape),
        "dtype": "float32",
        "byte_order": "little-endian",
        "order": "C-order",
        "finite": bool(finite.all()),
        "non_finite_count": int((~finite).sum()),
        "min": float(values.min()) if finite.all() else None,
        "max": float(values.max()) if finite.all() else None,
        "mean": float(values.mean(dtype=np.float64)) if finite.all() else None,
        "std": float(values.std(dtype=np.float64)) if finite.all() else None,
    }


def compare_arrays(left: np.ndarray, right: np.ndarray) -> dict[str, Any]:
    left_array = np.asarray(left, dtype=np.float32)
    right_array = np.asarray(right, dtype=np.float32)
    if left_array.shape != right_array.shape:
        raise ValueError(
            f"shape mismatch: {left_array.shape} vs {right_array.shape}"
        )
    left_finite = np.isfinite(left_array)
    right_finite = np.isfinite(right_array)
    both_finite = left_finite & right_finite
    difference = np.abs(
        left_array.astype(np.float64) - right_array.astype(np.float64)
    )
    finite_difference = difference[both_finite]
    return {
        "shape": list(left_array.shape),
        "all_finite": bool(left_finite.all() and right_finite.all()),
        "left_non_finite_count": int((~left_finite).sum()),
        "right_non_finite_count": int((~right_finite).sum()),
        "identical_float32": bool(
            np.array_equal(left_array, right_array, equal_nan=True)
        ),
        "different_element_count": int(
            np.count_nonzero(
                left_array.astype(np.float64) != right_array.astype(np.float64)
            )
        ),
        "mean_abs_error": (
            float(finite_difference.mean()) if finite_difference.size else math.nan
        ),
        "max_abs_error": (
            float(finite_difference.max()) if finite_difference.size else math.nan
        ),
        "root_mean_square_error": (
            float(np.sqrt(np.mean(finite_difference**2)))
            if finite_difference.size
            else math.nan
        ),
    }


def build_ort_session(onnx_path: Path, model_kind: str) -> ort.InferenceSession:
    available = ort.get_available_providers()
    if not all(provider in available for provider in EXPECTED_ONNX_PROVIDERS):
        raise RuntimeError(
            f"ONNX Runtime CPU provider unavailable: {available}"
        )
    session = ort.InferenceSession(
        str(onnx_path),
        providers=EXPECTED_ONNX_PROVIDERS,
    )
    inputs = [item.name for item in session.get_inputs()]
    outputs = [item.name for item in session.get_outputs()]
    expected_inputs = (
        ["x_t", "timestep"]
        if model_kind == "unconditional"
        else ["x_t", "timestep", "class_label"]
    )
    if inputs != expected_inputs:
        raise RuntimeError(
            f"{onnx_path}: expected inputs {expected_inputs}, got {inputs}"
        )
    if outputs != ["predicted_noise"]:
        raise RuntimeError(
            f"{onnx_path}: expected output ['predicted_noise'], got {outputs}"
        )
    return session


def run_ort_single_step(
    session: ort.InferenceSession,
    x_t: np.ndarray,
    timestep: int,
    class_label: int | None,
) -> np.ndarray:
    feeds: dict[str, np.ndarray] = {
        "x_t": np.ascontiguousarray(x_t, dtype=np.float32),
        "timestep": np.asarray([timestep], dtype=np.int64),
    }
    if class_label is not None:
        feeds["class_label"] = np.asarray([class_label], dtype=np.int64)
    output = session.run(["predicted_noise"], feeds)[0]
    output = np.asarray(output, dtype=np.float32)
    if output.shape != IMAGE_SHAPE:
        raise RuntimeError(
            f"ORT output shape mismatch: expected {IMAGE_SHAPE}, got {output.shape}"
        )
    return np.ascontiguousarray(output, dtype=np.float32)


def ddim_step_float32(
    x_t: np.ndarray,
    epsilon_hat: np.ndarray,
    alpha_bar_t: float,
    alpha_bar_s: float,
) -> np.ndarray:
    """Match the browser's explicitly rounded float32 eta=0 transition."""
    alpha_t = np.float32(alpha_bar_t)
    alpha_s = np.float32(alpha_bar_s)
    sqrt_alpha_t = np.float32(np.sqrt(alpha_t))
    sqrt_alpha_s = np.float32(np.sqrt(alpha_s))
    sqrt_one_minus_t = np.float32(
        np.sqrt(np.float32(np.float32(1.0) - alpha_t))
    )
    sqrt_one_minus_s = np.float32(
        np.sqrt(np.float32(np.float32(1.0) - alpha_s))
    )

    noise_scaled_t = np.asarray(
        sqrt_one_minus_t * epsilon_hat,
        dtype=np.float32,
    )
    numerator = np.asarray(x_t - noise_scaled_t, dtype=np.float32)
    x0_hat = np.asarray(numerator / sqrt_alpha_t, dtype=np.float32)
    x0_term = np.asarray(sqrt_alpha_s * x0_hat, dtype=np.float32)
    noise_term = np.asarray(sqrt_one_minus_s * epsilon_hat, dtype=np.float32)
    return np.asarray(x0_term + noise_term, dtype=np.float32)


def run_ort_ddim(
    session: ort.InferenceSession,
    alpha_bars: np.ndarray,
    initial_noise: np.ndarray,
    steps: int,
    class_label: int | None,
) -> tuple[np.ndarray, list[int]]:
    timesteps = make_sampling_timesteps(steps, 1000).tolist()
    current = np.asarray(initial_noise, dtype=np.float32).copy()
    for timestep, next_timestep in zip(timesteps[:-1], timesteps[1:]):
        epsilon_hat = run_ort_single_step(
            session,
            current,
            int(timestep),
            class_label,
        )
        current = ddim_step_float32(
            current,
            epsilon_hat,
            float(alpha_bars[int(timestep)]),
            float(alpha_bars[int(next_timestep)]),
        )
    final = np.clip(current, np.float32(-1.0), np.float32(1.0)).astype(
        np.float32,
        copy=False,
    )
    return np.ascontiguousarray(final, dtype=np.float32), timesteps


def read_fixture_tensor(
    manifest: dict[str, Any],
    file_name: str,
    tensor_name: str,
) -> tuple[bytes, np.ndarray]:
    file_record = manifest["files"][file_name]
    entry = next(
        tensor
        for tensor in file_record["tensors"]
        if tensor["name"] == tensor_name
    )
    payload = (FIXTURE_DIR / file_name).read_bytes()
    offset = int(entry["offset"])
    length = int(entry["length_bytes"])
    segment = payload[offset : offset + length]
    if sha256_bytes(segment) != entry["sha256"]:
        raise RuntimeError(f"fixture tensor SHA mismatch: {file_name}:{tensor_name}")
    array = np.frombuffer(segment, dtype=FLOAT32_LE).reshape(
        tuple(entry["shape"])
    )
    return segment, np.asarray(array, dtype=np.float32).copy()


def load_alpha_bar() -> np.ndarray:
    payload = json.loads(SCHEDULE_PATH.read_text(encoding="utf-8"))
    alpha_bar = np.asarray(payload["alpha_bar"], dtype=np.float32)
    if alpha_bar.shape != (1000,):
        raise RuntimeError(f"schedule alpha_bar shape mismatch: {alpha_bar.shape}")
    return alpha_bar


def model_prefix(model_kind: str, class_label: int | None) -> str:
    if class_label is None:
        return model_kind
    return f"{model_kind}_label{class_label}"


def run_python_layers() -> dict[str, Any]:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    model_metadata = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
    schedule = DiffusionSchedule()
    alpha_bar = schedule.alpha_bars.detach().cpu().numpy().astype(np.float32)
    if not np.array_equal(alpha_bar, load_alpha_bar()):
        raise RuntimeError("schedule.json alpha_bar does not match DiffusionSchedule")

    initial_noise_bytes = (
        FIXTURE_DIR / manifest["shared_initial_noise_file"]
    ).read_bytes()
    initial_noise_np = bytes_to_float32(
        initial_noise_bytes,
        tuple(manifest["image_shape"]),
    )
    if sha256_bytes(initial_noise_bytes) != manifest["shared_initial_noise_sha256"]:
        raise RuntimeError("shared initial noise SHA mismatch")
    initial_noise_torch = torch.from_numpy(initial_noise_np.copy())

    python_record: dict[str, Any] = {
        "schema_version": 1,
        "created_at_utc": utc_now(),
        "experiment": "web_alignment_python",
        "principle": (
            "Each layer is evaluated on the same raw fixture bytes. "
            "PyTorch is reconstructed from the original checkpoint; "
            "ONNX Runtime Python uses only CPUExecutionProvider."
        ),
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "torch_version": torch.__version__,
            "torch_cuda_available": torch.cuda.is_available(),
            "torch_num_threads": torch.get_num_threads(),
            "onnxruntime_version": ort.__version__,
            "onnxruntime_providers": ort.get_available_providers(),
            "numpy_version": np.__version__,
        },
        "inputs": {
            "manifest": relative_posix(MANIFEST_PATH),
            "manifest_sha256": sha256_file(MANIFEST_PATH),
            "manifest_seed": manifest["seed"],
            "initial_noise_file": manifest["shared_initial_noise_file"],
            "initial_noise_sha256": sha256_bytes(initial_noise_bytes),
            "initial_noise_shape": list(initial_noise_np.shape),
            "initial_noise_dtype": "float32",
            "initial_noise_byte_order": "little-endian",
            "schedule_file": relative_posix(SCHEDULE_PATH),
            "schedule_sha256": sha256_file(SCHEDULE_PATH),
            "alpha_bar_sha256_le_f32": sha256_bytes(
                tensor_to_le_f32_bytes(alpha_bar)
            ),
            "eta": ETA,
            "steps": list(STEPS),
            "transitions": {str(step): step - 1 for step in STEPS},
        },
        "experiment_b_single_step": {
            "timestep": SINGLE_TIMESTEP,
            "models": {},
        },
        "experiment_c_full_ddim": {
            "method": "DDIM",
            "eta": ETA,
            "models": {},
        },
    }

    for model_kind, class_label in (
        ("unconditional", None),
        ("conditional", 7),
    ):
        metadata_record = model_metadata["models"][model_kind]
        checkpoint_path = (
            PROJECT_ROOT / metadata_record["checkpoint_path"]
        ).resolve()
        onnx_path = (MODELS_DIR / metadata_record["onnx_file"]).resolve()
        if sha256_file(checkpoint_path) != metadata_record["checkpoint_sha256"]:
            raise RuntimeError(f"{model_kind} checkpoint SHA mismatch")
        if sha256_file(onnx_path) != metadata_record["onnx_sha256"]:
            raise RuntimeError(f"{model_kind} ONNX SHA mismatch")

        model, _ = load_model_checkpoint(
            checkpoint_path,
            torch.device("cpu"),
        )
        expected_classes = 0 if class_label is None else 10
        if model.num_classes != expected_classes:
            raise RuntimeError(
                f"{model_kind}: expected num_classes={expected_classes}, "
                f"got {model.num_classes}"
            )
        model.eval()
        class_tensor = (
            None
            if class_label is None
            else torch.tensor([class_label], dtype=torch.int64)
        )
        session = build_ort_session(onnx_path, model_kind)
        prefix = model_prefix(model_kind, class_label)

        timestep_tensor = torch.tensor([SINGLE_TIMESTEP], dtype=torch.int64)
        with torch.inference_mode():
            if class_label is None:
                torch_single = model(initial_noise_torch, timestep_tensor)
            else:
                torch_single = model(
                    initial_noise_torch,
                    timestep_tensor,
                    class_labels=class_tensor,
                )
        torch_single_np = (
            torch_single.detach().cpu().contiguous().numpy().astype(np.float32)
        )
        ort_single_np = run_ort_single_step(
            session,
            initial_noise_np,
            SINGLE_TIMESTEP,
            class_label,
        )

        single_fixture_bytes, single_fixture_np = read_fixture_tensor(
            manifest,
            manifest["models"][model_kind]["single_step"][
                "expected_tensor_file"
            ],
            "single_step_t999_predicted_noise",
        )
        torch_single_bytes = tensor_to_le_f32_bytes(torch_single_np)
        ort_single_bytes = tensor_to_le_f32_bytes(ort_single_np)
        torch_single_raw = write_binary(
            RAW_DIR / "python_pytorch" / f"{prefix}_single_t999.bin",
            torch_single_bytes,
        )
        ort_single_raw = write_binary(
            RAW_DIR / "python_ort_cpu" / f"{prefix}_single_t999.bin",
            ort_single_bytes,
        )
        python_record["experiment_b_single_step"]["models"][model_kind] = {
            "model_kind": model_kind,
            "class_label": class_label,
            "checkpoint_path": relative_posix(checkpoint_path),
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "onnx_path": relative_posix(onnx_path),
            "onnx_sha256": sha256_file(onnx_path),
            "onnx_size_bytes": onnx_path.stat().st_size,
            "onnxruntime_python_providers": session.get_providers(),
            "timestep": SINGLE_TIMESTEP,
            "pytorch": tensor_summary(torch_single_np, torch_single_raw),
            "onnxruntime_cpu": tensor_summary(ort_single_np, ort_single_raw),
            "fixture": {
                "sha256": sha256_bytes(single_fixture_bytes),
                "byte_exact_with_pytorch": (
                    single_fixture_bytes == torch_single_bytes
                ),
            },
            "comparisons": {
                "pytorch_vs_onnxruntime_cpu": compare_arrays(
                    torch_single_np,
                    ort_single_np,
                ),
                "fixture_vs_pytorch": compare_arrays(
                    single_fixture_np,
                    torch_single_np,
                ),
            },
        }

        ddim_model_record: dict[str, Any] = {
            "steps": {},
        }
        for step_count in STEPS:
            class_labels_arg = (
                None
                if class_label is None
                else torch.tensor([class_label], dtype=torch.int64)
            )
            torch_result = ddim_sample(
                model,
                schedule,
                batch_size=1,
                num_steps=step_count,
                eta=ETA,
                seed=manifest["seed"],
                device=torch.device("cpu"),
                initial_noise=initial_noise_torch,
                class_labels=class_labels_arg,
            )
            torch_final_np = (
                torch_result.samples.detach()
                .cpu()
                .contiguous()
                .numpy()
                .astype(np.float32)
            )
            ort_final_np, timesteps = run_ort_ddim(
                session,
                alpha_bar,
                initial_noise_np,
                step_count,
                class_label,
            )
            expected_timesteps = make_sampling_timesteps(
                step_count,
                1000,
            ).tolist()
            if timesteps != expected_timesteps:
                raise RuntimeError(
                    f"{model_kind} {step_count}: timestep schedule mismatch"
                )

            fixture_bytes, fixture_np = read_fixture_tensor(
                manifest,
                manifest["models"][model_kind]["binary_file"],
                f"ddim_{step_count}_final",
            )
            torch_bytes = tensor_to_le_f32_bytes(torch_final_np)
            ort_bytes = tensor_to_le_f32_bytes(ort_final_np)
            torch_raw = write_binary(
                RAW_DIR
                / "python_pytorch"
                / f"{prefix}_ddim_{step_count}_final.bin",
                torch_bytes,
            )
            ort_raw = write_binary(
                RAW_DIR
                / "python_ort_cpu"
                / f"{prefix}_ddim_{step_count}_final.bin",
                ort_bytes,
            )
            ddim_model_record["steps"][str(step_count)] = {
                "steps": step_count,
                "time_points": len(timesteps),
                "transitions": len(timesteps) - 1,
                "timestep_sequence": timesteps,
                "pytorch": tensor_summary(torch_final_np, torch_raw),
                "onnxruntime_cpu": tensor_summary(ort_final_np, ort_raw),
                "fixture": {
                    "sha256": sha256_bytes(fixture_bytes),
                    "byte_exact_with_pytorch": fixture_bytes == torch_bytes,
                },
                "comparisons": {
                    "pytorch_vs_onnxruntime_cpu": compare_arrays(
                        torch_final_np,
                        ort_final_np,
                    ),
                    "fixture_vs_pytorch": compare_arrays(
                        fixture_np,
                        torch_final_np,
                    ),
                },
            }
        python_record["experiment_c_full_ddim"]["models"][
            model_kind
        ] = ddim_model_record

    PYTHON_JSON.parent.mkdir(parents=True, exist_ok=True)
    PYTHON_JSON.write_text(
        json.dumps(python_record, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return python_record


def load_np_raw(record: dict[str, Any]) -> np.ndarray:
    raw_file = record.get("raw_file", record.get("raw_tensor_file"))
    expected_bytes = record.get(
        "raw_bytes",
        record.get("raw_tensor_bytes"),
    )
    expected_sha = record.get("sha256", record.get("raw_tensor_sha256"))
    if not raw_file or expected_bytes is None or not expected_sha:
        raise KeyError(
            "record must contain raw_file/raw_tensor_file, byte length, and SHA256"
        )
    path = PROJECT_ROOT / raw_file
    payload = path.read_bytes()
    if len(payload) != expected_bytes:
        raise RuntimeError(f"{path}: size mismatch")
    if sha256_bytes(payload) != expected_sha:
        raise RuntimeError(f"{path}: SHA256 mismatch")
    return bytes_to_float32(payload)


def map_tensor_to_uint8(array: np.ndarray) -> np.ndarray:
    # Browser linearToGrayscale uses JavaScript number arithmetic:
    # round((clamp(value, -1, 1) + 1) * 127.5).
    values = np.asarray(array, dtype=np.float32).reshape(32, 32)
    clamped = np.clip(values, np.float32(-1.0), np.float32(1.0)).astype(
        np.float64
    )
    scaled = (clamped + 1.0) * 127.5
    rounded = np.floor(scaled + 0.5)
    return np.clip(rounded, 0, 255).astype(np.uint8)


def compare_uint8_pixels(left: np.ndarray, right: np.ndarray) -> dict[str, Any]:
    if left.shape != (32, 32) or right.shape != (32, 32):
        raise ValueError(f"expected two 32x32 images, got {left.shape}, {right.shape}")
    difference = np.abs(left.astype(np.int16) - right.astype(np.int16))
    identical = difference == 0
    return {
        "mean_abs_pixel_difference": float(difference.mean(dtype=np.float64)),
        "max_pixel_difference": int(difference.max()),
        "identical_pixel_count": int(identical.sum()),
        "total_pixel_count": int(identical.size),
        "identical_pixel_fraction": float(identical.mean(dtype=np.float64)),
        "left_pixel_min": int(left.min()),
        "left_pixel_max": int(left.max()),
        "right_pixel_min": int(right.min()),
        "right_pixel_max": int(right.max()),
    }


def build_browser_report() -> dict[str, Any]:
    if not PYTHON_JSON.is_file():
        raise FileNotFoundError(
            f"{PYTHON_JSON} not found; run --phase python first"
        )
    if not BROWSER_JSON.is_file():
        raise FileNotFoundError(
            f"{BROWSER_JSON} not found; run tools/run_web_alignment_browser.mjs"
        )
    python_record = json.loads(PYTHON_JSON.read_text(encoding="utf-8"))
    browser_record = json.loads(BROWSER_JSON.read_text(encoding="utf-8"))
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {
        "schema_version": 1,
        "created_at_utc": utc_now(),
        "experiment": "web_alignment_browser_report",
        "evidence_files": {
            "python_layer_json": relative_posix(PYTHON_JSON),
            "browser_raw_json": relative_posix(BROWSER_JSON),
            "browser_report_json": relative_posix(BROWSER_REPORT_JSON),
            "error_vs_steps_png": relative_posix(ERROR_CHART_PNG),
        },
        "browser_environment": {
            "browser": browser_record["browser"],
            "browser_launch": browser_record["browser_launch"],
            "os": browser_record["os"],
            "webgpu_detection": browser_record["environment"]["gpuDetection"],
            "onnxruntime_web_version": browser_record[
                "onnxruntime_web_version"
            ],
            "models": browser_record["models"],
            "page_error_count": len(browser_record["page_errors"]),
            "console_messages": browser_record["console_messages"],
        },
        "experiment_a_web_seed": {},
        "experiment_b_single_step": {"models": {}},
        "experiment_c_full_ddim": {
            "method": "DDIM",
            "eta": ETA,
            "models": {},
        },
        "image_comparison": {"models": {}},
        "anomaly_flags": [],
        "error_chart_data": {},
    }

    # Experiment A: independently verify browser bytes and seed reproducibility.
    seed_runs = browser_record["experiment_a_web_seed"]["runs"]
    run_by_label = {run["label"]: run for run in seed_runs}
    same_a = load_np_raw(run_by_label["sameA"])
    same_b = load_np_raw(run_by_label["sameB"])
    different = load_np_raw(run_by_label["different"])
    same_a_bytes = (PROJECT_ROOT / run_by_label["sameA"]["raw_tensor_file"]).read_bytes()
    same_b_bytes = (PROJECT_ROOT / run_by_label["sameB"]["raw_tensor_file"]).read_bytes()
    different_bytes = (
        PROJECT_ROOT / run_by_label["different"]["raw_tensor_file"]
    ).read_bytes()
    initial_a = (
        PROJECT_ROOT / run_by_label["sameA"]["initial_noise_raw_file"]
    ).read_bytes()
    initial_b = (
        PROJECT_ROOT / run_by_label["sameB"]["initial_noise_raw_file"]
    ).read_bytes()
    initial_different = (
        PROJECT_ROOT / run_by_label["different"]["initial_noise_raw_file"]
    ).read_bytes()
    report["experiment_a_web_seed"] = {
        "context": browser_record["experiment_a_web_seed"]["context"],
        "runs": [
            {
                **run,
                "elapsed_ms": run["elapsedMs"],
            }
            for run in seed_runs
        ],
        "independent_byte_comparisons": {
            "same_seed_output_bit_exact": same_a_bytes == same_b_bytes,
            "same_seed_byte_difference_count": sum(
                left != right
                for left, right in zip(same_a_bytes, same_b_bytes)
            ),
            "same_seed_float32_exact": bool(np.array_equal(same_a, same_b)),
            "same_seed_initial_noise_byte_exact": initial_a == initial_b,
            "different_seed_initial_noise_differs": initial_a != initial_different,
            "different_seed_output_differs": same_a_bytes != different_bytes,
            "different_seed_float32_changed_elements": compare_arrays(
                same_a,
                different,
            )["different_element_count"],
            "same_seed_vs_different_seed": compare_arrays(same_a, different),
        },
        "interpretation": (
            "This checks reproducibility of the browser's explicit Mulberry32 "
            "PRNG. It is not a claim that the same numeric seed matches "
            "torch.manual_seed."
        ),
    }

    # Experiment B: PyTorch vs ORT CPU vs ORT Web WebGPU at t=999.
    for model_kind in ("unconditional", "conditional"):
        python_model = python_record["experiment_b_single_step"]["models"][
            model_kind
        ]
        browser_model = browser_record["experiment_b_single_step"][model_kind]
        torch_array = load_np_raw(python_model["pytorch"])
        ort_cpu_array = load_np_raw(python_model["onnxruntime_cpu"])
        browser_first = browser_model["firstRun"]
        browser_warm = browser_model["warmRun"]
        web_bytes_first = (
            PROJECT_ROOT / browser_first["raw_tensor_file"]
        ).read_bytes()
        web_bytes_warm = (
            PROJECT_ROOT / browser_warm["raw_tensor_file"]
        ).read_bytes()
        web_array_first = bytes_to_float32(web_bytes_first)
        web_array_warm = bytes_to_float32(web_bytes_warm)
        report["experiment_b_single_step"]["models"][model_kind] = {
            "class_label": browser_first["classLabel"],
            "timestep": SINGLE_TIMESTEP,
            "timings_ms": {
                "first_run": browser_first["elapsedMs"],
                "warm_run": browser_warm["elapsedMs"],
            },
            "browser_first_vs_warm": {
                "bit_exact": web_bytes_first == web_bytes_warm,
                "float32_comparison": compare_arrays(
                    web_array_first,
                    web_array_warm,
                ),
            },
            "layer_comparisons": {
                "pytorch_vs_onnxruntime_python_cpu": compare_arrays(
                    torch_array,
                    ort_cpu_array,
                ),
                "pytorch_vs_webgpu": compare_arrays(
                    torch_array,
                    web_array_warm,
                ),
                "onnxruntime_python_cpu_vs_webgpu": compare_arrays(
                    ort_cpu_array,
                    web_array_warm,
                ),
            },
            "webgpu_output": tensor_summary(
                web_array_warm,
                {
                    "raw_file": browser_warm["raw_tensor_file"],
                    "raw_bytes": browser_warm["raw_tensor_bytes"],
                    "sha256": browser_warm["raw_tensor_sha256"],
                },
            ),
            "fixture_expected_max_abs_difference_reported_by_browser": (
                browser_warm["fixtureExpectedMaxAbsDifference"]
            ),
            "provider_evidence": browser_record["models"][model_kind][
                "providerEvidence"
            ],
        }
        pytorch_vs_web = report["experiment_b_single_step"]["models"][
            model_kind
        ]["layer_comparisons"]["pytorch_vs_webgpu"]
        if (
            not pytorch_vs_web["all_finite"]
            or pytorch_vs_web["max_abs_error"]
            > LARGE_ERROR_DIAGNOSTIC_THRESHOLD
        ):
            report["anomaly_flags"].append(
                {
                    "experiment": "B_single_step",
                    "model_kind": model_kind,
                    "timestep": SINGLE_TIMESTEP,
                    "max_abs_error": pytorch_vs_web["max_abs_error"],
                    "reason": "error exceeds diagnostic threshold or non-finite",
                }
            )

    chart_series: dict[str, dict[str, list[float]]] = {
        "unconditional": {
            "tensor_mean_abs_error": [],
            "tensor_max_abs_error": [],
            "pixel_mean_abs_difference": [],
            "pixel_max_difference": [],
        },
        "conditional": {
            "tensor_mean_abs_error": [],
            "tensor_max_abs_error": [],
            "pixel_mean_abs_difference": [],
            "pixel_max_difference": [],
        },
    }

    # Experiment C: full DDIM plus exact uint8 PNG comparisons.
    for model_kind, class_label in (
        ("unconditional", None),
        ("conditional", 7),
    ):
        prefix = model_prefix(model_kind, class_label)
        report["experiment_c_full_ddim"]["models"][model_kind] = {
            "steps": {},
        }
        report["image_comparison"]["models"][model_kind] = {
            "mapping": (
                "uint8 = round((clamp(float32, -1, 1) + 1) * 127.5); "
                "PNG is 32x32 single-channel grayscale"
            ),
            "steps": {},
        }
        for step_count in STEPS:
            step_key = str(step_count)
            python_step = python_record["experiment_c_full_ddim"]["models"][
                model_kind
            ]["steps"][step_key]
            browser_step = browser_record["experiment_c_full_ddim"]["runs"][
                model_kind
            ][step_key]
            torch_array = load_np_raw(python_step["pytorch"])
            ort_cpu_array = load_np_raw(python_step["onnxruntime_cpu"])
            web_bytes = (
                PROJECT_ROOT / browser_step["raw_tensor_file"]
            ).read_bytes()
            web_array = bytes_to_float32(web_bytes)
            layer_comparisons = {
                "pytorch_vs_onnxruntime_python_cpu": compare_arrays(
                    torch_array,
                    ort_cpu_array,
                ),
                "pytorch_vs_webgpu": compare_arrays(torch_array, web_array),
                "onnxruntime_python_cpu_vs_webgpu": compare_arrays(
                    ort_cpu_array,
                    web_array,
                ),
            }

            torch_image = map_tensor_to_uint8(torch_array)
            web_image = map_tensor_to_uint8(web_array)
            torch_png = IMAGE_DIR / f"python_pytorch_{prefix}_ddim_{step_count}_32x32.png"
            web_png = IMAGE_DIR / f"browser_webgpu_{prefix}_ddim_{step_count}_32x32.png"
            Image.fromarray(torch_image).save(torch_png)
            Image.fromarray(web_image).save(web_png)
            pixel_comparison = compare_uint8_pixels(torch_image, web_image)

            report["experiment_c_full_ddim"]["models"][model_kind]["steps"][
                step_key
            ] = {
                "steps": step_count,
                "time_points": browser_step["transitions"] + 1,
                "transitions": browser_step["transitions"],
                "timestep_sequence": browser_step["timesteps"],
                "eta": browser_step["eta"],
                "initial_noise_sha256": browser_step["initialNoiseSha256"],
                "model_sha256": browser_step["modelSha256"],
                "browser_sampling_elapsed_ms": browser_step["elapsedMs"],
                "layer_comparisons": layer_comparisons,
                "webgpu_output": tensor_summary(
                    web_array,
                    {
                        "raw_file": browser_step["raw_tensor_file"],
                        "raw_bytes": browser_step["raw_tensor_bytes"],
                        "sha256": browser_step["raw_tensor_sha256"],
                    },
                ),
                "fixture_expected_max_abs_difference_reported_by_browser": (
                    browser_step["fixtureFinalMaxAbsDifference"]
                ),
            }
            report["image_comparison"]["models"][model_kind]["steps"][
                step_key
            ] = {
                "python_expected_png": relative_posix(torch_png),
                "browser_actual_png": relative_posix(web_png),
                **pixel_comparison,
            }

            pytorch_vs_web = layer_comparisons["pytorch_vs_webgpu"]
            chart_series[model_kind]["tensor_mean_abs_error"].append(
                pytorch_vs_web["mean_abs_error"]
            )
            chart_series[model_kind]["tensor_max_abs_error"].append(
                pytorch_vs_web["max_abs_error"]
            )
            chart_series[model_kind]["pixel_mean_abs_difference"].append(
                pixel_comparison["mean_abs_pixel_difference"]
            )
            chart_series[model_kind]["pixel_max_difference"].append(
                float(pixel_comparison["max_pixel_difference"])
            )
            if (
                not pytorch_vs_web["all_finite"]
                or pytorch_vs_web["max_abs_error"]
                > LARGE_ERROR_DIAGNOSTIC_THRESHOLD
            ):
                report["anomaly_flags"].append(
                    {
                        "experiment": "C_full_DDIM",
                        "model_kind": model_kind,
                        "steps": step_count,
                        "max_abs_error": pytorch_vs_web["max_abs_error"],
                        "reason": (
                            "error exceeds diagnostic threshold or non-finite; "
                            "per-transition localization is required"
                        ),
                    }
                )

    report["error_chart_data"] = {
        "steps": list(STEPS),
        "series": chart_series,
        "note": (
            "Tensor errors compare PyTorch reference with ONNX Runtime Web "
            "WebGPU final tensors. Pixel errors compare mapped uint8 32x32 "
            "images. No error is recomputed with a modified formula."
        ),
    }
    write_error_chart(report["error_chart_data"], ERROR_CHART_PNG)
    BROWSER_REPORT_JSON.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return report


def write_error_chart(chart_data: dict[str, Any], output_path: Path) -> None:
    os.environ.setdefault(
        "MPLCONFIGDIR",
        str(EXPERIMENTS_DIR / ".matplotlib_cache"),
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = chart_data["steps"]
    positions = np.arange(len(steps), dtype=np.float64)
    figure, (axis_tensor, axis_pixels) = plt.subplots(
        1,
        2,
        figsize=(10.5, 4.0),
        constrained_layout=True,
    )
    colors = {
        "unconditional": "#2f6f9f",
        "conditional": "#b4532a",
    }
    labels = {
        "unconditional": "Unconditional",
        "conditional": "Conditional (label=7)",
    }
    all_pixel_mean_differences: list[float] = []
    for model_kind in ("unconditional", "conditional"):
        series = chart_data["series"][model_kind]
        axis_tensor.plot(
            positions,
            series["tensor_max_abs_error"],
            marker="o",
            linewidth=1.8,
            color=colors[model_kind],
            label=f"{labels[model_kind]} max|Δ|",
        )
        axis_tensor.plot(
            positions,
            series["tensor_mean_abs_error"],
            marker="s",
            linewidth=1.4,
            linestyle="--",
            color=colors[model_kind],
            label=f"{labels[model_kind]} mean|Δ|",
        )
        axis_pixels.plot(
            positions,
            series["pixel_mean_abs_difference"],
            marker="o",
            linewidth=1.8,
            color=colors[model_kind],
            label=f"{labels[model_kind]} mean pixel |Δ|",
        )
        all_pixel_mean_differences.extend(series["pixel_mean_abs_difference"])
    axis_tensor.set_title("Final tensor error: PyTorch vs WebGPU")
    axis_tensor.set_ylabel("Absolute error (float32 units)")
    axis_tensor.set_yscale("log")
    axis_pixels.set_title("Mapped 32×32 image error")
    axis_pixels.set_ylabel("Mean absolute uint8 pixel difference")
    axis_pixels.set_ylim(bottom=0)
    if max(all_pixel_mean_differences, default=0.0) == 0.0:
        axis_pixels.set_ylim(0, 0.05)
        axis_pixels.text(
            0.5,
            0.88,
            "All 8 comparisons: 1024/1024 pixels identical",
            ha="center",
            va="top",
            transform=axis_pixels.transAxes,
            fontsize=9,
        )
    for axis in (axis_tensor, axis_pixels):
        axis.set_xticks(positions, [str(value) for value in steps])
        axis.set_xlabel("DDIM time points (transitions = steps − 1)")
        axis.grid(True, alpha=0.25)
        axis.legend(fontsize=7.5)
    figure.suptitle(
        "Cross-runtime alignment error vs DDIM steps (eta=0, same initial noise)",
        fontsize=11,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def print_summary_python(record: dict[str, Any]) -> None:
    print(f"python_json={PYTHON_JSON}")
    for model_kind in ("unconditional", "conditional"):
        single = record["experiment_b_single_step"]["models"][model_kind]
        comparison = single["comparisons"]["pytorch_vs_onnxruntime_cpu"]
        print(
            f"single_step[{model_kind}] "
            f"mae={comparison['mean_abs_error']:.9g} "
            f"max={comparison['max_abs_error']:.9g} "
            f"fixture_byte_exact={single['fixture']['byte_exact_with_pytorch']}"
        )
        for step_count in STEPS:
            step = record["experiment_c_full_ddim"]["models"][model_kind][
                "steps"
            ][str(step_count)]
            comparison = step["comparisons"]["pytorch_vs_onnxruntime_cpu"]
            print(
                f"ddim[{model_kind},{step_count}] "
                f"mae={comparison['mean_abs_error']:.9g} "
                f"max={comparison['max_abs_error']:.9g} "
                f"fixture_byte_exact={step['fixture']['byte_exact_with_pytorch']}"
            )


def print_summary_report(report: dict[str, Any]) -> None:
    print(f"browser_report_json={BROWSER_REPORT_JSON}")
    print(f"error_chart_png={ERROR_CHART_PNG}")
    seed = report["experiment_a_web_seed"]["independent_byte_comparisons"]
    print(f"web_seed_same_seed_bit_exact={seed['same_seed_output_bit_exact']}")
    print(
        f"web_seed_different_seed_differs="
        f"{seed['different_seed_output_differs']}"
    )
    for model_kind in ("unconditional", "conditional"):
        single = report["experiment_b_single_step"]["models"][model_kind][
            "layer_comparisons"
        ]["pytorch_vs_webgpu"]
        print(
            f"single_step_webgpu[{model_kind}] "
            f"mae={single['mean_abs_error']:.9g} "
            f"max={single['max_abs_error']:.9g}"
        )
        for step_count in STEPS:
            step = report["experiment_c_full_ddim"]["models"][model_kind][
                "steps"
            ][str(step_count)]
            comparison = step["layer_comparisons"]["pytorch_vs_webgpu"]
            pixels = report["image_comparison"]["models"][model_kind]["steps"][
                str(step_count)
            ]
            print(
                f"ddim_webgpu[{model_kind},{step_count}] "
                f"mae={comparison['mean_abs_error']:.9g} "
                f"max={comparison['max_abs_error']:.9g} "
                f"pixel_mae={pixels['mean_abs_pixel_difference']:.6g} "
                f"identical_pixels={pixels['identical_pixel_fraction']:.6f}"
            )
    print(f"anomaly_flags={len(report['anomaly_flags'])}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase",
        choices=("python", "report", "all"),
        default="all",
        help=(
            "python: compute PyTorch and ORT Python layers; "
            "report: compare browser raw output and create PNG/JSON report; "
            "all: run python phase, then report if browser JSON exists"
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.phase in ("python", "all"):
        python_record = run_python_layers()
        print_summary_python(python_record)
    if args.phase == "report" or (
        args.phase == "all" and BROWSER_JSON.is_file()
    ):
        report = build_browser_report()
        print_summary_report(report)
    elif args.phase == "all":
        print(
            "browser_json_not_found="
            f"{BROWSER_JSON}; run tools/run_web_alignment_browser.mjs next"
        )


if __name__ == "__main__":
    main()

