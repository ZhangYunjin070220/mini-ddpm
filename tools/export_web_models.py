"""Export the two trained DDPM denoisers to browser-oriented ONNX models.

The exported graph contains only one U-Net forward pass with static batch=1.
The DDIM reverse loop remains outside ONNX and is expected to run in the web
client.  ONNX Runtime's basic graph optimization is applied after export so
that static Shape/Constant nodes are folded and GroupNorm is represented by
the standard InstanceNormalization decomposition used by the project.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import sys
import tempfile
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import Tensor, nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.diffusion import DiffusionSchedule  # noqa: E402
from src.unet import IMAGE_SHAPE, UNet, validate_parameter_budget  # noqa: E402


DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "web" / "public" / "models"
DEFAULT_UNCONDITIONAL_CHECKPOINT = (
    PROJECT_ROOT / "artifacts" / "formal_cpu_b32_16ep" / "checkpoints" / "best.pt"
)
DEFAULT_CONDITIONAL_CHECKPOINT = (
    PROJECT_ROOT / "artifacts" / "conditional_cpu_b32_8ep" / "checkpoints" / "best.pt"
)

EXPORT_OPSET = 17
WEBGPU_SUPPORTED_OPS = frozenset(
    {
        "Add",
        "Cast",
        "Concat",
        "Conv",
        "Cos",
        "Gather",
        "Gemm",
        "InstanceNormalization",
        "MatMul",
        "Mul",
        "Reshape",
        "Resize",
        "Sigmoid",
        "Sin",
        "Slice",
        "Softmax",
        "Split",
        "Squeeze",
        "Transpose",
        "Unsqueeze",
    }
)

TIMESTEP_MIN = 0
TIMESTEP_MAX = 999
PUBLIC_LABEL_MIN = 0
PUBLIC_LABEL_MAX = 9
INTERNAL_NULL_LABEL = 10
VERIFICATION_SEED = 20261117

DTYPE_NAMES = {
    onnx.TensorProto.FLOAT: "float32",
    onnx.TensorProto.INT32: "int32",
    onnx.TensorProto.INT64: "int64",
    onnx.TensorProto.BOOL: "bool",
}


@dataclass(frozen=True)
class LoadedModel:
    """A model reconstructed from a training checkpoint."""

    model: UNet
    checkpoint_path: Path
    checkpoint_sha256: str
    checkpoint_payload: dict[str, Any]
    constructor_args: dict[str, int]
    parameter_count: int


@dataclass(frozen=True)
class VerificationCase:
    """One deterministic PyTorch-versus-ONNX comparison case."""

    name: str
    x_t: Tensor
    timestep: int
    class_label: int | None


class UnconditionalWebWrapper(nn.Module):
    """Thin batch=1 wrapper for the unconditional denoiser."""

    def __init__(self, model: UNet) -> None:
        super().__init__()
        self.model = model

    def forward(self, x_t: Tensor, timestep: Tensor) -> Tensor:
        return self.model(x_t, timestep)


class ConditionalWebWrapper(nn.Module):
    """Thin batch=1 wrapper for the class-conditional denoiser."""

    def __init__(self, model: UNet) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        x_t: Tensor,
        timestep: Tensor,
        class_label: Tensor,
    ) -> Tensor:
        return self.model(x_t, timestep, class_labels=class_label)


def file_sha256(path: str | Path) -> str:
    """Return a file's lowercase SHA256 digest."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def display_path(path: str | Path) -> str:
    """Return a project-relative path when possible."""
    resolved = Path(path).expanduser().resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return resolved.as_posix()


def validate_timestep(value: int) -> int:
    """Validate the public diffusion timestep range before export."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("timestep must be an integer")
    if not TIMESTEP_MIN <= value <= TIMESTEP_MAX:
        raise ValueError(
            f"timestep must be in [{TIMESTEP_MIN}, {TIMESTEP_MAX}], got {value}"
        )
    return value


def validate_public_label(value: int) -> int:
    """Validate the public browser label range before export."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("class_label must be an integer")
    if not PUBLIC_LABEL_MIN <= value <= PUBLIC_LABEL_MAX:
        raise ValueError(
            "class_label must be in "
            f"[{PUBLIC_LABEL_MIN}, {PUBLIC_LABEL_MAX}], got {value}"
        )
    return value


def validate_export_contract(
    model_kind: str,
    model: UNet,
    timesteps: Iterable[int] | None = None,
    labels: Iterable[int] | None = None,
) -> None:
    """Validate the static browser contract before an ONNX export starts."""
    if model_kind not in {"unconditional", "conditional"}:
        raise ValueError(f"unknown model kind: {model_kind}")
    if model.num_timesteps != TIMESTEP_MAX + 1:
        raise ValueError(
            f"expected {TIMESTEP_MAX + 1} timesteps, got {model.num_timesteps}"
        )
    checked_timesteps = (
        range(TIMESTEP_MIN, TIMESTEP_MAX + 1) if timesteps is None else timesteps
    )
    for timestep in checked_timesteps:
        validate_timestep(int(timestep))

    if model_kind == "unconditional":
        if model.num_classes != 0:
            raise ValueError("unconditional export requires num_classes=0")
        if labels is not None:
            raise ValueError("unconditional export does not accept class labels")
        return

    if model.num_classes != 10:
        raise ValueError("conditional export requires num_classes=10")
    if model.null_class_index != INTERNAL_NULL_LABEL:
        raise ValueError(
            f"expected internal null class {INTERNAL_NULL_LABEL}, "
            f"got {model.null_class_index}"
        )
    checked_labels = (
        range(PUBLIC_LABEL_MIN, PUBLIC_LABEL_MAX + 1) if labels is None else labels
    )
    for label in checked_labels:
        validate_public_label(int(label))


def reconstruct_model(checkpoint_path: str | Path) -> LoadedModel:
    """Reconstruct the exact U-Net configuration and load checkpoint weights."""
    path = Path(checkpoint_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "model_state_dict" not in payload:
        raise ValueError(
            f"checkpoint must contain model_state_dict and config: {path}"
        )
    config = payload.get("config", {})
    model_config = config.get("model", {})
    diffusion_config = config.get("diffusion", {})
    constructor_args = {
        "base_channels": int(model_config.get("base_channels", 32)),
        "time_embedding_dim": int(model_config.get("time_embedding_dim", 128)),
        "num_timesteps": int(diffusion_config.get("num_timesteps", 1000)),
        "num_classes": int(model_config.get("num_classes", 0)),
        "class_embedding_dim": int(model_config.get("class_embedding_dim", 64)),
    }
    model = UNet(**constructor_args)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval()
    parameter_count = validate_parameter_budget(model)
    return LoadedModel(
        model=model,
        checkpoint_path=path,
        checkpoint_sha256=file_sha256(path),
        checkpoint_payload=payload,
        constructor_args=constructor_args,
        parameter_count=parameter_count,
    )


def _example_inputs(kind: str) -> tuple[Tensor, ...]:
    x_t = torch.zeros((1, *IMAGE_SHAPE), dtype=torch.float32)
    timestep = torch.tensor([TIMESTEP_MAX], dtype=torch.int64)
    if kind == "unconditional":
        return (x_t, timestep)
    if kind == "conditional":
        class_label = torch.tensor([0], dtype=torch.int64)
        return (x_t, timestep, class_label)
    raise ValueError(f"unknown model kind: {kind}")


def _input_names(kind: str) -> list[str]:
    if kind == "unconditional":
        return ["x_t", "timestep"]
    if kind == "conditional":
        return ["x_t", "timestep", "class_label"]
    raise ValueError(f"unknown model kind: {kind}")


def _wrapper(kind: str, model: UNet) -> nn.Module:
    if kind == "unconditional":
        return UnconditionalWebWrapper(model).eval()
    if kind == "conditional":
        return ConditionalWebWrapper(model).eval()
    raise ValueError(f"unknown model kind: {kind}")


def _optimize_basic(raw_path: Path, optimized_path: Path) -> None:
    """Fold static graph metadata without introducing vendor-specific kernels."""
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    options.optimized_model_filepath = str(optimized_path)
    ort.InferenceSession(
        str(raw_path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    # ORT writes its full schema registry into opset_import even when those
    # domains are unused. Keep only imports actually needed by this graph so
    # the web artifact advertises a clean ai.onnx-only contract.
    model = onnx.load(str(optimized_path))
    used_domains = {node.domain for node in model.graph.node}
    if any(domain not in {"", "ai.onnx"} for domain in used_domains):
        raise ValueError(f"non-standard operator domains found: {used_domains}")
    kept_imports = [
        item
        for item in model.opset_import
        if (item.domain or "ai.onnx") == "ai.onnx"
    ]
    if len(kept_imports) != 1 or kept_imports[0].version != EXPORT_OPSET:
        raise ValueError(
            "optimized graph must declare exactly one ai.onnx opset import "
            f"at version {EXPORT_OPSET}"
        )
    del model.opset_import[:]
    model.opset_import.extend(kept_imports)
    onnx.save(model, str(optimized_path))


def _export_once(
    kind: str,
    loaded: LoadedModel,
    *,
    raw_path: Path,
    optimized_path: Path,
    opset_version: int,
) -> None:
    wrapper = _wrapper(kind, loaded.model)
    example_inputs = _example_inputs(kind)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=torch.jit.TracerWarning)
        warnings.filterwarnings(
            "ignore",
            message="You are using the legacy TorchScript-based ONNX export.*",
        )
        torch.onnx.export(
            wrapper,
            example_inputs,
            raw_path,
            export_params=True,
            keep_initializers_as_inputs=False,
            do_constant_folding=True,
            input_names=_input_names(kind),
            output_names=["predicted_noise"],
            opset_version=opset_version,
            dynamo=False,
            external_data=False,
            training=torch.onnx.TrainingMode.EVAL,
        )
    onnx.checker.check_model(str(raw_path), full_check=True)
    _optimize_basic(raw_path, optimized_path)
    onnx.checker.check_model(str(optimized_path), full_check=True)


def _attribute_value(node: onnx.NodeProto, name: str) -> Any | None:
    for attribute in node.attribute:
        if attribute.name == name:
            return onnx.helper.get_attribute_value(attribute)
    return None


def inspect_exported_graph(model_path: str | Path) -> dict[str, Any]:
    """Validate the ONNX graph contract and return machine-readable metadata."""
    path = Path(model_path).expanduser().resolve()
    model = onnx.load(str(path))
    onnx.checker.check_model(model, full_check=True)

    opset_imports = {
        item.domain or "ai.onnx": int(item.version)
        for item in model.opset_import
    }
    if opset_imports != {"ai.onnx": EXPORT_OPSET}:
        raise ValueError(
            f"expected only ai.onnx opset {EXPORT_OPSET}, got {opset_imports}"
        )

    domains = sorted({node.domain or "ai.onnx" for node in model.graph.node})
    if domains != ["ai.onnx"]:
        raise ValueError(f"non-standard ONNX operator domains found: {domains}")

    node_types = sorted({node.op_type for node in model.graph.node})
    unsupported = sorted(set(node_types) - WEBGPU_SUPPORTED_OPS)
    if unsupported:
        raise ValueError(
            "exported graph contains operators outside the WebGPU allowlist: "
            + ", ".join(unsupported)
        )
    if "GroupNormalization" in node_types:
        raise ValueError("GroupNormalization was not decomposed for WebGPU")
    if "InstanceNormalization" not in node_types:
        raise ValueError(
            "expected GroupNorm decomposition to InstanceNormalization"
        )

    resize_nodes = [
        node for node in model.graph.node if node.op_type == "Resize"
    ]
    if not resize_nodes:
        raise ValueError("expected nearest-neighbor Resize nodes")
    for node in resize_nodes:
        mode = _attribute_value(node, "mode")
        if isinstance(mode, bytes):
            mode = mode.decode("ascii")
        if mode != "nearest":
            raise ValueError(f"Resize must use nearest mode, got {mode!r}")
        align_corners = _attribute_value(node, "align_corners")
        if align_corners not in (None, 0):
            raise ValueError("Resize unexpectedly enables align_corners")

    if not all(
        node.op_type in WEBGPU_SUPPORTED_OPS for node in model.graph.node
    ):
        raise ValueError("WebGPU operator check failed")

    inputs = []
    for tensor in model.graph.input:
        tensor_type = tensor.type.tensor_type
        dims = [int(dim.dim_value) for dim in tensor_type.shape.dim]
        if not dims or any(dim <= 0 for dim in dims):
            raise ValueError(
                f"input {tensor.name} must have fully static positive shapes, "
                f"got {dims}"
            )
        inputs.append(
            {
                "name": tensor.name,
                "shape": dims,
                "dtype": DTYPE_NAMES[
                    tensor_type.elem_type
                ],
            }
        )

    outputs = []
    for tensor in model.graph.output:
        tensor_type = tensor.type.tensor_type
        dims = [int(dim.dim_value) for dim in tensor_type.shape.dim]
        if not dims or any(dim <= 0 for dim in dims):
            raise ValueError(
                f"output {tensor.name} must have fully static positive shapes, "
                f"got {dims}"
            )
        outputs.append(
            {
                "name": tensor.name,
                "shape": dims,
                "dtype": DTYPE_NAMES[
                    tensor_type.elem_type
                ],
            }
        )

    external_initializers = [
        initializer.name
        for initializer in model.graph.initializer
        if initializer.data_location == onnx.TensorProto.EXTERNAL
    ]
    if external_initializers:
        raise ValueError(
            "expected a self-contained ONNX file; external initializers: "
            + ", ".join(external_initializers)
        )

    return {
        "opset": EXPORT_OPSET,
        "opset_imports": opset_imports,
        "domains": domains,
        "node_count": len(model.graph.node),
        "initializer_count": len(model.graph.initializer),
        "node_types": node_types,
        "groupnorm_representation": "InstanceNormalization",
        "instance_normalization_nodes": sum(
            node.op_type == "InstanceNormalization"
            for node in model.graph.node
        ),
        "resize_nodes": len(resize_nodes),
        "resize_mode": "nearest",
        "attention_ops_present": sorted(
            {"MatMul", "Softmax", "Transpose"}.intersection(node_types)
        ),
        "webgpu_allowlist_ok": True,
        "self_contained": True,
        "inputs": inputs,
        "outputs": outputs,
    }


def _export_twice(
    kind: str,
    loaded: LoadedModel,
    output_path: Path,
    *,
    opset_version: int,
) -> dict[str, Any]:
    hashes = []
    sizes = []
    with tempfile.TemporaryDirectory(prefix=f"ddpm-{kind}-") as temp_dir:
        temp_root = Path(temp_dir)
        exported_paths = []
        for run_index in (1, 2):
            run_dir = temp_root / f"run_{run_index}"
            run_dir.mkdir()
            raw_path = run_dir / "raw.onnx"
            optimized_path = run_dir / "optimized.onnx"
            _export_once(
                kind,
                loaded,
                raw_path=raw_path,
                optimized_path=optimized_path,
                opset_version=opset_version,
            )
            exported_paths.append(optimized_path)
            hashes.append(file_sha256(optimized_path))
            sizes.append(optimized_path.stat().st_size)
        identical = hashes[0] == hashes[1]
        if not identical:
            raise RuntimeError(
                f"{kind} ONNX export was not deterministic: {hashes}"
            )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(exported_paths[0], output_path)
    return {
        "runs": 2,
        "sha256_runs": hashes,
        "identical": identical,
        "size_bytes": sizes[0],
    }


def _make_forward_case(
    schedule: DiffusionSchedule,
    *,
    timestep: int,
    class_label: int | None,
    seed_offset: int,
) -> VerificationCase:
    validate_timestep(timestep)
    if class_label is not None:
        validate_public_label(class_label)
    generator = torch.Generator().manual_seed(VERIFICATION_SEED + seed_offset)
    x_0 = torch.rand((1, *IMAGE_SHAPE), generator=generator) * 2.0 - 1.0
    noise = torch.randn((1, *IMAGE_SHAPE), generator=generator)
    timestep_tensor = torch.tensor([timestep], dtype=torch.int64)
    x_t = schedule.q_sample(x_0, timestep_tensor, noise)
    label_suffix = "" if class_label is None else f"_label{class_label}"
    return VerificationCase(
        name=f"t{timestep}{label_suffix}",
        x_t=x_t,
        timestep=timestep,
        class_label=class_label,
    )


def required_verification_cases() -> dict[str, list[VerificationCase]]:
    """Create the required deterministic comparison cases."""
    schedule = DiffusionSchedule()
    unconditional = [
        _make_forward_case(
            schedule,
            timestep=timestep,
            class_label=None,
            seed_offset=timestep,
        )
        for timestep in (10, 500, 999)
    ]
    conditional = [
        _make_forward_case(
            schedule,
            timestep=timestep,
            class_label=label,
            seed_offset=timestep,
        )
        for timestep in (10, 500, 999)
        for label in (0, 7, 9)
    ]
    return {
        "unconditional": unconditional,
        "conditional": conditional,
    }


def run_pytorch_case(
    model: UNet,
    case: VerificationCase,
) -> np.ndarray:
    """Run one original PyTorch U-Net forward pass."""
    timestep = torch.tensor([case.timestep], dtype=torch.int64)
    with torch.inference_mode():
        if case.class_label is None:
            output = model(case.x_t, timestep)
        else:
            class_label = torch.tensor([case.class_label], dtype=torch.int64)
            output = model(
                case.x_t,
                timestep,
                class_labels=class_label,
            )
    return output.detach().cpu().numpy()


def run_onnx_case(
    session: ort.InferenceSession,
    case: VerificationCase,
    *,
    output_name: str = "predicted_noise",
) -> np.ndarray:
    """Run one ONNX Runtime CPU inference."""
    feeds = {
        "x_t": np.ascontiguousarray(case.x_t.detach().cpu().numpy()),
        "timestep": np.asarray([case.timestep], dtype=np.int64),
    }
    if case.class_label is not None:
        feeds["class_label"] = np.asarray(
            [case.class_label],
            dtype=np.int64,
        )
    result = session.run([output_name], feeds)
    return np.asarray(result[0])


def compare_outputs(
    expected: np.ndarray,
    actual: np.ndarray,
) -> dict[str, float | bool]:
    """Compute concrete float32 parity metrics."""
    if expected.shape != actual.shape:
        raise ValueError(
            f"output shape mismatch: PyTorch {expected.shape}, ONNX {actual.shape}"
        )
    difference = np.abs(expected.astype(np.float64) - actual.astype(np.float64))
    return {
        "mean_absolute_error": float(difference.mean()),
        "max_absolute_error": float(difference.max()),
        "pytorch_finite": bool(np.isfinite(expected).all()),
        "onnx_finite": bool(np.isfinite(actual).all()),
    }


def verify_exported_model(
    kind: str,
    loaded: LoadedModel,
    onnx_path: Path,
    cases: list[VerificationCase],
) -> dict[str, Any]:
    """Compare original PyTorch and ONNX Runtime CPU outputs."""
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    session = ort.InferenceSession(
        str(onnx_path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    records = []
    for case in cases:
        pytorch_output = run_pytorch_case(loaded.model, case)
        onnx_output = run_onnx_case(session, case)
        metrics = compare_outputs(pytorch_output, onnx_output)
        repeated_output = run_onnx_case(session, case)
        metrics["repeat_max_absolute_error"] = float(
            np.max(np.abs(onnx_output - repeated_output))
        )
        records.append(
            {
                "name": case.name,
                "timestep": case.timestep,
                "class_label": case.class_label,
                **metrics,
                "finite": bool(
                    metrics["pytorch_finite"] and metrics["onnx_finite"]
                ),
            }
        )
        if not records[-1]["finite"]:
            raise RuntimeError(f"non-finite output detected in {kind}:{case.name}")
    max_error = max(float(record["max_absolute_error"]) for record in records)
    mean_error = max(float(record["mean_absolute_error"]) for record in records)
    if max_error > 1e-3 or mean_error > 2e-4:
        raise RuntimeError(
            f"{kind} PyTorch/ONNX mismatch is too large: "
            f"max={max_error:.8g}, mean={mean_error:.8g}"
        )
    return {
        "seed": VERIFICATION_SEED,
        "cases": records,
        "summary": {
            "case_count": len(records),
            "max_case_mean_absolute_error": mean_error,
            "max_case_max_absolute_error": max_error,
            "all_finite": all(record["finite"] for record in records),
            "all_repeats_equal": all(
                float(record["repeat_max_absolute_error"]) == 0.0
                for record in records
            ),
        },
    }


def _input_spec(kind: str) -> list[dict[str, Any]]:
    x_t = {
        "name": "x_t",
        "shape": [1, *IMAGE_SHAPE],
        "dtype": "float32",
        "value_range": [-1.0, 1.0],
        "value_range_note": (
            "Training clean images and final displayed samples use [-1,1]; "
            "intermediate reverse-process x_t is not clamped."
        ),
    }
    timestep = {
        "name": "timestep",
        "shape": [1],
        "dtype": "int64",
        "value_range": [TIMESTEP_MIN, TIMESTEP_MAX],
    }
    if kind == "unconditional":
        return [x_t, timestep]
    return [
        x_t,
        timestep,
        {
            "name": "class_label",
            "shape": [1],
            "dtype": "int64",
            "value_range": [PUBLIC_LABEL_MIN, PUBLIC_LABEL_MAX],
            "null_class_note": (
                "Index 10 is an internal learned null class for label dropout; "
                "the browser contract exposes only 0-9."
            ),
        },
    ]


def _output_spec() -> list[dict[str, Any]]:
    return [
        {
            "name": "predicted_noise",
            "shape": [1, *IMAGE_SHAPE],
            "dtype": "float32",
            "value_range": {
                "bounded": False,
                "min": None,
                "max": None,
            },
            "value_range_note": (
                "Unbounded float32 noise prediction; no clamp is applied by U-Net."
            ),
        }
    ]


def _model_metadata(
    kind: str,
    loaded: LoadedModel,
    onnx_path: Path,
    graph_info: dict[str, Any],
    determinism: dict[str, Any],
    verification: dict[str, Any],
) -> dict[str, Any]:
    payload = loaded.checkpoint_payload
    return {
        "kind": kind,
        "checkpoint_path": display_path(loaded.checkpoint_path),
        "checkpoint_sha256": loaded.checkpoint_sha256,
        "checkpoint_step": payload.get("global_step"),
        "training_seed": payload.get(
            "seed",
            payload.get("config", {}).get("seed"),
        ),
        "onnx_file": onnx_path.name,
        "onnx_path": display_path(onnx_path),
        "onnx_sha256": file_sha256(onnx_path),
        "onnx_size_bytes": onnx_path.stat().st_size,
        "opset": EXPORT_OPSET,
        "constructor_args": loaded.constructor_args,
        "parameter_count": loaded.parameter_count,
        "inputs": _input_spec(kind),
        "outputs": _output_spec(),
        "graph": graph_info,
        "deterministic_export": determinism,
        "verification": verification,
    }


def export_models(
    *,
    unconditional_checkpoint: Path,
    conditional_checkpoint: Path,
    output_dir: Path,
    opset_version: int = EXPORT_OPSET,
) -> dict[str, Any]:
    """Export both models, validate them, and write model_metadata.json."""
    if opset_version != EXPORT_OPSET:
        raise ValueError(
            f"this WebGPU graph profile is pinned to opset {EXPORT_OPSET}; "
            f"got {opset_version}"
        )

    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    loaded_models = {
        "unconditional": reconstruct_model(unconditional_checkpoint),
        "conditional": reconstruct_model(conditional_checkpoint),
    }
    validate_export_contract("unconditional", loaded_models["unconditional"].model)
    validate_export_contract("conditional", loaded_models["conditional"].model)

    cases = required_verification_cases()
    model_records = {}
    for kind, loaded in loaded_models.items():
        onnx_path = output_dir / f"{kind}.onnx"
        determinism = _export_twice(
            kind,
            loaded,
            onnx_path,
            opset_version=opset_version,
        )
        graph_info = inspect_exported_graph(onnx_path)
        verification = verify_exported_model(
            kind,
            loaded,
            onnx_path,
            cases[kind],
        )
        model_records[kind] = _model_metadata(
            kind,
            loaded,
            onnx_path,
            graph_info,
            determinism,
            verification,
        )

    metadata = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "opset": EXPORT_OPSET,
        "export_backend": "torch.onnx legacy TorchScript tracer (dynamo=False)",
        "graph_preparation": "ONNX Runtime ORT_ENABLE_BASIC constant folding",
        "export_note": (
            "U-Net equations and modules are unchanged. The wrapper only binds "
            "batch=1 inputs; input range checks are performed before export."
        ),
        "environment": {
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "onnx_version": onnx.__version__,
            "onnxruntime_version": ort.__version__,
        },
        "models": model_records,
    }
    metadata_path = output_dir / "model_metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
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
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )
    parser.add_argument("--opset", type=int, default=EXPORT_OPSET)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metadata = export_models(
        unconditional_checkpoint=args.unconditional_checkpoint,
        conditional_checkpoint=args.conditional_checkpoint,
        output_dir=args.output_dir,
        opset_version=args.opset,
    )
    output_dir = args.output_dir.expanduser().resolve()
    print(f"metadata={output_dir / 'model_metadata.json'}")
    for kind, record in metadata["models"].items():
        verification = record["verification"]["summary"]
        print(
            f"{kind}: file={output_dir / record['onnx_file']} "
            f"size_bytes={record['onnx_size_bytes']} "
            f"sha256={record['onnx_sha256']} "
            f"max_abs_error={verification['max_case_max_absolute_error']:.9g} "
            f"mean_abs_error={verification['max_case_mean_absolute_error']:.9g} "
            f"deterministic={record['deterministic_export']['identical']}"
        )


if __name__ == "__main__":
    main()
