"""Build shared schedule constants and fixed cross-language alignment fixtures.

The browser must not try to reproduce PyTorch's random number stream from a
JavaScript seed.  This script generates the initial tensor once with PyTorch,
stores it as little-endian C-order float32 bytes, and records every derived
tensor in a manifest with byte offsets and SHA256 digests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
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
from src.unet import IMAGE_SHAPE  # noqa: E402


DEFAULT_MODELS_DIR = PROJECT_ROOT / "web" / "public" / "models"
DEFAULT_FIXTURE_DIR = PROJECT_ROOT / "web" / "public" / "fixtures"
DEFAULT_UNCONDITIONAL_CHECKPOINT = (
    PROJECT_ROOT / "artifacts" / "formal_cpu_b32_16ep" / "checkpoints" / "best.pt"
)
DEFAULT_CONDITIONAL_CHECKPOINT = (
    PROJECT_ROOT / "artifacts" / "conditional_cpu_b32_8ep" / "checkpoints" / "best.pt"
)

DEFAULT_SEED = 20261117
DEFAULT_STEPS = (10, 20, 50, 200)
DEFAULT_CONDITIONAL_LABEL = 7
SINGLE_STEP_TIMESTEP = 999
INITIAL_NOISE_FILE = "alignment_initial_noise.bin"

BYTE_ORDER = "little-endian"
MEMORY_ORDER = "C-order"
DTYPE = "float32"
DTYPE_NUMPY = np.dtype("<f4")


def file_sha256(path: str | Path) -> str:
    """Return a lowercase SHA256 for a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def bytes_sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def tensor_to_le_f32_bytes(tensor: Tensor) -> bytes:
    """Serialize one C-contiguous float32 tensor as little-endian bytes."""
    if tensor.dtype != torch.float32:
        raise TypeError(f"expected float32 tensor, got {tensor.dtype}")
    contiguous = tensor.detach().cpu().contiguous()
    array = contiguous.numpy().astype(DTYPE_NUMPY, copy=False)
    return array.tobytes(order="C")


def bytes_to_tensor(
    payload: bytes,
    *,
    shape: list[int],
    offset: int = 0,
    length_bytes: int | None = None,
) -> Tensor:
    """Read one little-endian C-order float32 tensor from a binary payload."""
    element_count = int(np.prod(shape, dtype=np.int64))
    expected_length = element_count * DTYPE_NUMPY.itemsize
    actual_length = expected_length if length_bytes is None else length_bytes
    if actual_length != expected_length:
        raise ValueError(
            f"shape {shape} requires {expected_length} bytes, got {actual_length}"
        )
    end = offset + actual_length
    if offset < 0 or end > len(payload):
        raise ValueError(
            f"tensor slice [{offset}, {end}) is outside {len(payload)} bytes"
        )
    array = np.frombuffer(
        payload,
        dtype=DTYPE_NUMPY,
        count=element_count,
        offset=offset,
    ).reshape(shape, order="C")
    return torch.from_numpy(array.copy()).to(dtype=torch.float32)


def generate_initial_noise(
    seed: int = DEFAULT_SEED,
    *,
    shape: tuple[int, ...] = (1, *IMAGE_SHAPE),
) -> Tensor:
    """Generate the single fixed initial tensor used by both model fixtures."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    return torch.randn(
        shape,
        generator=generator,
        dtype=torch.float32,
        device="cpu",
    )


def build_schedule_payload(
    *,
    schedule: DiffusionSchedule | None = None,
    steps: tuple[int, ...] = DEFAULT_STEPS,
) -> dict[str, Any]:
    """Serialize the exact float32 forward schedule and DDIM time tables."""
    schedule = DiffusionSchedule() if schedule is None else schedule
    alpha_bar_array = (
        schedule.alpha_bars.detach().cpu().numpy().astype(DTYPE_NUMPY, copy=False)
    )
    sampling_timesteps = {
        str(step_count): make_sampling_timesteps(
            step_count,
            schedule.num_timesteps,
        ).tolist()
        for step_count in steps
    }
    return {
        "schema_version": 1,
        "T": int(schedule.T),
        "num_timesteps": int(schedule.num_timesteps),
        "beta_start": float(schedule.beta_start),
        "beta_end": float(schedule.beta_end),
        "dtype": DTYPE,
        "byte_order": BYTE_ORDER,
        "alpha_bar_dtype": DTYPE,
        "alpha_bar_length": int(alpha_bar_array.size),
        "alpha_bar": alpha_bar_array.tolist(),
        "alpha_bar_note": (
            "Serialized from torch.float32 alpha_bars. Consumers should "
            "convert values to Float32Array before arithmetic."
        ),
        "timestep_domain": {
            "inclusive_min": 0,
            "inclusive_max": int(schedule.num_timesteps - 1),
            "count": int(schedule.num_timesteps),
        },
        "sampling_step_semantics": (
            "For num_steps >= 2, num_steps is the number of time points and "
            "the reverse loop performs num_steps - 1 transitions. "
            "The special num_steps=1 case returns [999, 0]."
        ),
        "sampling_timesteps": sampling_timesteps,
    }


def _tensor_entry(
    *,
    name: str,
    shape: list[int],
    offset: int,
    length_bytes: int,
    sha256: str,
) -> dict[str, Any]:
    return {
        "name": name,
        "shape": shape,
        "dtype": DTYPE,
        "byte_order": BYTE_ORDER,
        "order": MEMORY_ORDER,
        "offset": offset,
        "length_bytes": length_bytes,
        "sha256": sha256,
    }


def pack_tensor_bundle(
    named_tensors: list[tuple[str, Tensor]],
) -> tuple[bytes, list[dict[str, Any]]]:
    """Concatenate float32 tensors and return a manifest fragment."""
    chunks = []
    entries = []
    offset = 0
    for name, tensor in named_tensors:
        raw = tensor_to_le_f32_bytes(tensor)
        shape = [int(value) for value in tensor.shape]
        entries.append(
            _tensor_entry(
                name=name,
                shape=shape,
                offset=offset,
                length_bytes=len(raw),
                sha256=bytes_sha256(raw),
            )
        )
        chunks.append(raw)
        offset += len(raw)
    return b"".join(chunks), entries


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(payload)
    temporary.replace(path)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    _atomic_write_bytes(path, text.encode("utf-8"))


def _relative_path(target: Path, start: Path) -> str:
    return Path(os.path.relpath(target.resolve(), start.resolve())).as_posix()


def _model_metadata(
    models_dir: Path,
) -> tuple[dict[str, Any], str]:
    metadata_path = models_dir / "model_metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"model metadata not found: {metadata_path}; "
            "run tools.export_web_models first"
        )
    return (
        json.loads(metadata_path.read_text(encoding="utf-8")),
        file_sha256(metadata_path),
    )


def _model_fixture_record(
    *,
    kind: str,
    model: torch.nn.Module,
    schedule: DiffusionSchedule,
    initial_noise: Tensor,
    initial_noise_metadata: dict[str, Any],
    fixture_dir: Path,
    models_dir: Path,
    model_binary_file: str,
    model_record: dict[str, Any],
    steps: tuple[int, ...],
    seed: int,
    conditional_label: int | None,
    schedule_file: str,
    schedule_sha256: str,
) -> tuple[dict[str, Any], bytes, list[dict[str, Any]]]:
    timestep_tensor = torch.tensor(
        [SINGLE_STEP_TIMESTEP],
        dtype=torch.int64,
    )
    class_labels = (
        None
        if conditional_label is None
        else torch.tensor([conditional_label], dtype=torch.int64)
    )
    with torch.inference_mode():
        if class_labels is None:
            single_step_output = model(initial_noise, timestep_tensor)
        else:
            single_step_output = model(
                initial_noise,
                timestep_tensor,
                class_labels=class_labels,
            )
    single_step_output = single_step_output.detach().cpu().float()

    named_tensors: list[tuple[str, Tensor]] = [
        ("single_step_t999_predicted_noise", single_step_output),
    ]
    full_results: dict[str, Any] = {}
    expected_schedules = build_schedule_payload(
        schedule=schedule,
        steps=steps,
    )["sampling_timesteps"]
    for step_count in steps:
        result = ddim_sample(
            model,
            schedule,
            batch_size=1,
            num_steps=step_count,
            eta=0.0,
            seed=seed,
            device="cpu",
            initial_noise=initial_noise,
            class_labels=class_labels,
        )
        timestep_sequence = result.timesteps.tolist()
        if timestep_sequence != expected_schedules[str(step_count)]:
            raise RuntimeError(
                f"{kind} DDIM schedule mismatch for {step_count} steps"
            )
        output_tensor_name = f"ddim_{step_count}_final"
        named_tensors.append((output_tensor_name, result.samples))
        full_results[str(step_count)] = {
            "time_points": step_count,
            "transitions": len(timestep_sequence) - 1,
            "timestep_sequence": timestep_sequence,
            "output_tensor": output_tensor_name,
        }

    blob, tensor_entries = pack_tensor_bundle(named_tensors)
    if len(blob) != sum(entry["length_bytes"] for entry in tensor_entries):
        raise RuntimeError("packed tensor length mismatch")
    _atomic_write_bytes(
        fixture_dir / model_binary_file,
        blob,
    )
    entry_by_name = {entry["name"]: entry for entry in tensor_entries}
    for entry in tensor_entries:
        if entry["length_bytes"] != 4 * int(np.prod(entry["shape"])):
            raise RuntimeError(f"invalid tensor length for {entry['name']}")
    for step_name, value in full_results.items():
        value["output_tensor_metadata"] = entry_by_name[value["output_tensor"]]

    single_entry = entry_by_name["single_step_t999_predicted_noise"]
    return (
        {
            "kind": kind,
            "checkpoint": {
                "path": model_record["checkpoint_path"],
                "sha256": model_record["checkpoint_sha256"],
            },
            "onnx_model": {
                "path": _relative_path(
                    models_dir / model_record["onnx_file"],
                    fixture_dir,
                ),
                "sha256": model_record["onnx_sha256"],
            },
            "single_step": {
                "timestep": SINGLE_STEP_TIMESTEP,
                "input_tensor_file": INITIAL_NOISE_FILE,
                "input_tensor": initial_noise_metadata["name"],
                "input_shape": initial_noise_metadata["shape"],
                "expected_tensor_file": model_binary_file,
                "expected_tensor": single_entry["name"],
                "expected_tensor_offset": single_entry["offset"],
                "expected_tensor_length_bytes": single_entry["length_bytes"],
                "expected_tensor_sha256": single_entry["sha256"],
            },
            "full_ddim": {
                "eta": 0.0,
                "class_label": conditional_label,
                "initial_noise_file": INITIAL_NOISE_FILE,
                "initial_noise_sha256": initial_noise_metadata["sha256"],
                "checkpoint_sha256": model_record["checkpoint_sha256"],
                "schedule_file": schedule_file,
                "schedule_sha256": schedule_sha256,
                "dtype": DTYPE,
                "byte_order": BYTE_ORDER,
                "memory_order": MEMORY_ORDER,
                "steps": full_results,
            },
            "binary_file": model_binary_file,
        },
        blob,
        tensor_entries,
    )


def _verify_binary_roundtrip(
    *,
    path: Path,
    expected_payload: bytes,
    tensor_entries: list[dict[str, Any]],
) -> None:
    actual_payload = path.read_bytes()
    if actual_payload != expected_payload:
        raise RuntimeError(f"binary round-trip mismatch: {path}")
    for entry in tensor_entries:
        offset = int(entry["offset"])
        length = int(entry["length_bytes"])
        segment = actual_payload[offset : offset + length]
        if len(segment) != length:
            raise RuntimeError(f"invalid tensor slice: {path}:{entry['name']}")
        if bytes_sha256(segment) != entry["sha256"]:
            raise RuntimeError(f"tensor SHA mismatch: {path}:{entry['name']}")
        tensor = bytes_to_tensor(
            actual_payload,
            shape=list(entry["shape"]),
            offset=offset,
            length_bytes=length,
        )
        reencoded = tensor_to_le_f32_bytes(tensor)
        if reencoded != segment:
            raise RuntimeError(f"tensor byte round-trip failed: {entry['name']}")


def verify_manifest_roundtrip(
    manifest_path: Path,
    *,
    known_payloads: dict[str, bytes] | None = None,
) -> None:
    """Read manifest and binary files back and verify every byte and digest."""
    manifest_path = manifest_path.expanduser().resolve()
    fixture_dir = manifest_path.parent
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["dtype"] != DTYPE:
        raise ValueError("manifest dtype must be float32")
    if manifest["byte_order"] != BYTE_ORDER:
        raise ValueError("manifest byte order must be little-endian")
    if manifest["order"] != MEMORY_ORDER:
        raise ValueError("manifest memory order must be C-order")

    for filename, file_record in manifest["files"].items():
        path = fixture_dir / filename
        payload = path.read_bytes()
        if len(payload) != int(file_record["size_bytes"]):
            raise RuntimeError(f"file length mismatch: {filename}")
        if bytes_sha256(payload) != file_record["sha256"]:
            raise RuntimeError(f"file SHA mismatch: {filename}")
        if known_payloads is not None and payload != known_payloads[filename]:
            raise RuntimeError(f"known payload mismatch: {filename}")
        for entry in file_record["tensors"]:
            offset = int(entry["offset"])
            length = int(entry["length_bytes"])
            shape = [int(value) for value in entry["shape"]]
            expected_length = int(np.prod(shape, dtype=np.int64)) * 4
            if length != expected_length:
                raise RuntimeError(
                    f"shape/length mismatch for {filename}:{entry['name']}"
                )
            if offset < 0 or offset + length > len(payload):
                raise RuntimeError(
                    f"offset out of range for {filename}:{entry['name']}"
                )
            segment = payload[offset : offset + length]
            if bytes_sha256(segment) != entry["sha256"]:
                raise RuntimeError(
                    f"tensor SHA mismatch for {filename}:{entry['name']}"
                )
            tensor = bytes_to_tensor(
                payload,
                shape=shape,
                offset=offset,
                length_bytes=length,
            )
            if tensor_to_le_f32_bytes(tensor) != segment:
                raise RuntimeError(
                    f"tensor round-trip mismatch for {filename}:{entry['name']}"
                )


def build_alignment_fixtures(
    *,
    models_dir: Path = DEFAULT_MODELS_DIR,
    fixture_dir: Path = DEFAULT_FIXTURE_DIR,
    unconditional_checkpoint: Path = DEFAULT_UNCONDITIONAL_CHECKPOINT,
    conditional_checkpoint: Path = DEFAULT_CONDITIONAL_CHECKPOINT,
    seed: int = DEFAULT_SEED,
    steps: tuple[int, ...] = DEFAULT_STEPS,
    conditional_label: int = DEFAULT_CONDITIONAL_LABEL,
) -> dict[str, Any]:
    """Generate schedule, binary tensors, manifest, and verify round trips."""
    models_dir = Path(models_dir).expanduser().resolve()
    fixture_dir = Path(fixture_dir).expanduser().resolve()
    fixture_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    export_metadata, export_metadata_sha = _model_metadata(models_dir)

    schedule = DiffusionSchedule()
    schedule_payload = build_schedule_payload(schedule=schedule, steps=steps)
    schedule_path = models_dir / "schedule.json"
    _write_json(schedule_path, schedule_payload)
    schedule_sha256 = file_sha256(schedule_path)
    persisted_schedule = json.loads(schedule_path.read_text(encoding="utf-8"))
    persisted_alpha_bar = np.asarray(
        persisted_schedule["alpha_bar"],
        dtype=DTYPE_NUMPY,
    )
    actual_alpha_bar = (
        schedule.alpha_bars.detach().cpu().numpy().astype(DTYPE_NUMPY, copy=False)
    )
    if not np.array_equal(persisted_alpha_bar, actual_alpha_bar):
        raise RuntimeError("schedule.json alpha_bar float32 round-trip failed")

    initial_noise = generate_initial_noise(seed)
    regenerated_noise = generate_initial_noise(seed)
    if tensor_to_le_f32_bytes(initial_noise) != tensor_to_le_f32_bytes(
        regenerated_noise
    ):
        raise RuntimeError("initial noise generation is not reproducible")
    initial_blob, initial_entries = pack_tensor_bundle(
        [("initial_noise", initial_noise)]
    )
    initial_metadata = {
        **initial_entries[0],
        "seed": seed,
    }
    initial_noise_path = fixture_dir / INITIAL_NOISE_FILE
    _atomic_write_bytes(initial_noise_path, initial_blob)

    loaded_models = {}
    for kind, checkpoint_path, expected_num_classes in (
        ("unconditional", unconditional_checkpoint, 0),
        ("conditional", conditional_checkpoint, 10),
    ):
        model, _ = load_model_checkpoint(
            Path(checkpoint_path).expanduser().resolve(),
            torch.device("cpu"),
        )
        if model.num_classes != expected_num_classes:
            raise ValueError(
                f"{kind} checkpoint has num_classes={model.num_classes}, "
                f"expected {expected_num_classes}"
            )
        checkpoint_sha = file_sha256(checkpoint_path)
        expected_checkpoint_sha = export_metadata["models"][kind][
            "checkpoint_sha256"
        ]
        if checkpoint_sha != expected_checkpoint_sha:
            raise ValueError(
                f"{kind} checkpoint SHA256 does not match model_metadata.json: "
                f"{checkpoint_sha} != {expected_checkpoint_sha}"
            )
        onnx_path = models_dir / export_metadata["models"][kind][
            "onnx_file"
        ]
        onnx_sha = file_sha256(onnx_path)
        if onnx_sha != export_metadata["models"][kind]["onnx_sha256"]:
            raise ValueError(
                f"{kind} ONNX SHA256 does not match model_metadata.json"
            )
        loaded_models[kind] = {
            "model": model,
            "checkpoint_path": checkpoint_path,
            "checkpoint_sha256": checkpoint_sha,
            "onnx_sha256": onnx_sha,
        }

    model_fixtures = {}
    if (
        isinstance(conditional_label, bool)
        or not isinstance(conditional_label, int)
        or not 0 <= conditional_label <= 9
    ):
        raise ValueError(
            "conditional_label must be an integer in [0, 9], "
            f"got {conditional_label!r}"
        )
    model_binary_files = {
        "unconditional": "unconditional_alignment.bin",
        "conditional": f"conditional_label{conditional_label}_alignment.bin",
    }
    known_payloads = {INITIAL_NOISE_FILE: initial_blob}
    binary_records = {
        INITIAL_NOISE_FILE: {
            "dtype": DTYPE,
            "byte_order": BYTE_ORDER,
            "order": MEMORY_ORDER,
            "size_bytes": len(initial_blob),
            "sha256": bytes_sha256(initial_blob),
            "tensors": initial_entries,
        }
    }
    for kind in ("unconditional", "conditional"):
        loaded = loaded_models[kind]
        binary_name = model_binary_files[kind]
        label = None if kind == "unconditional" else conditional_label
        record, blob, tensor_entries = _model_fixture_record(
            kind=kind,
            model=loaded["model"],
            schedule=schedule,
            initial_noise=initial_noise,
            initial_noise_metadata=initial_metadata,
            fixture_dir=fixture_dir,
            models_dir=models_dir,
            model_binary_file=binary_name,
            model_record={
                "checkpoint_path": export_metadata["models"][kind][
                    "checkpoint_path"
                ],
                "checkpoint_sha256": loaded["checkpoint_sha256"],
                "onnx_file": export_metadata["models"][kind]["onnx_file"],
                "onnx_sha256": loaded["onnx_sha256"],
            },
            steps=steps,
            seed=seed,
            conditional_label=label,
            schedule_file=_relative_path(schedule_path, fixture_dir),
            schedule_sha256=schedule_sha256,
        )
        model_fixtures[kind] = record
        known_payloads[binary_name] = blob
        binary_records[binary_name] = {
            "dtype": DTYPE,
            "byte_order": BYTE_ORDER,
            "order": MEMORY_ORDER,
            "size_bytes": len(blob),
            "sha256": bytes_sha256(blob),
            "tensors": tensor_entries,
        }
        model_fixtures[kind]["binary_file_sha256"] = bytes_sha256(blob)
        model_fixtures[kind]["binary_file_size_bytes"] = len(blob)

    manifest = {
        "schema_version": 1,
        "seed": seed,
        "dtype": DTYPE,
        "byte_order": BYTE_ORDER,
        "order": MEMORY_ORDER,
        "batch_size": 1,
        "image_shape": [1, *IMAGE_SHAPE],
        "shared_initial_noise_file": INITIAL_NOISE_FILE,
        "shared_initial_noise_sha256": bytes_sha256(initial_blob),
        "schedule": {
            "path": _relative_path(schedule_path, fixture_dir),
            "sha256": schedule_sha256,
            "step_counts": {
                str(step_count): {
                    "time_points": len(
                        schedule_payload["sampling_timesteps"][str(step_count)]
                    ),
                    "transitions": len(
                        schedule_payload["sampling_timesteps"][str(step_count)]
                    )
                    - 1,
                }
                for step_count in steps
            },
        },
        "source_model_metadata": {
            "path": _relative_path(
                models_dir / "model_metadata.json",
                fixture_dir,
            ),
            "sha256": export_metadata_sha,
        },
        "files": binary_records,
        "models": model_fixtures,
        "generation_checks": {
            "initial_noise_regenerated_equal": True,
            "schedule_alpha_bar_roundtrip_equal": True,
            "binary_roundtrip_equal": True,
        },
        "environment": {
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "torch_num_threads": torch.get_num_threads(),
            "torch_num_interop_threads": torch.get_num_interop_threads(),
        },
    }
    manifest_path = fixture_dir / "manifest.json"
    _write_json(manifest_path, manifest)
    verify_manifest_roundtrip(
        manifest_path,
        known_payloads=known_payloads,
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--fixture-dir", type=Path, default=DEFAULT_FIXTURE_DIR)
    parser.add_argument(
        "--unconditional-checkpoint",
        type=Path,
        default=DEFAULT_UNCONDITIONAL_CHECKPOINT,
    )
    parser.add_argument(
        "--conditional-checkpoint",
        type=Path,
        default=DEFAULT_CONDITIONAL_CHECKPOINT,
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = build_alignment_fixtures(
        models_dir=args.models_dir,
        fixture_dir=args.fixture_dir,
        unconditional_checkpoint=args.unconditional_checkpoint,
        conditional_checkpoint=args.conditional_checkpoint,
        seed=args.seed,
    )
    print(f"schedule={Path(args.models_dir).resolve() / 'schedule.json'}")
    print(f"manifest={Path(args.fixture_dir).resolve() / 'manifest.json'}")
    for filename, record in manifest["files"].items():
        print(
            f"file={filename} bytes={record['size_bytes']} "
            f"sha256={record['sha256']}"
        )
    print("binary_roundtrip_ok=True")


if __name__ == "__main__":
    main()
