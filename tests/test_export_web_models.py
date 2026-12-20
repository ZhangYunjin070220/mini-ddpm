from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch

from tools.export_web_models import (
    DEFAULT_CONDITIONAL_CHECKPOINT,
    DEFAULT_UNCONDITIONAL_CHECKPOINT,
    EXPORT_OPSET,
    WEBGPU_SUPPORTED_OPS,
    compare_outputs,
    reconstruct_model,
    required_verification_cases,
    run_onnx_case,
    run_pytorch_case,
    validate_export_contract,
    validate_public_label,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "web" / "public" / "models"
METADATA_PATH = MODELS_DIR / "model_metadata.json"

EXPECTED_ONNX_SHA256 = {
    "unconditional": "89ea977dc3d8fe7cbf2f4d2ca5b550546ac9042aac0378f7aff35e3c0ce93b9c",
    "conditional": "33751e36d17928b3cdb0a704b0dc356b640dd612927dde62e6538c054f60715b",
}
EXPECTED_INPUTS = {
    "unconditional": [("x_t", [1, 1, 32, 32]), ("timestep", [1])],
    "conditional": [
        ("x_t", [1, 1, 32, 32]),
        ("timestep", [1]),
        ("class_label", [1]),
    ],
}

DTYPE_NAMES = {
    onnx.TensorProto.FLOAT: "float32",
    onnx.TensorProto.INT64: "int64",
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_shape(value: onnx.ValueInfoProto) -> list[int]:
    return [int(dim.dim_value) for dim in value.type.tensor_type.shape.dim]


@pytest.fixture(scope="module")
def metadata() -> dict:
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def loaded_models():
    return {
        "unconditional": reconstruct_model(DEFAULT_UNCONDITIONAL_CHECKPOINT),
        "conditional": reconstruct_model(DEFAULT_CONDITIONAL_CHECKPOINT),
    }


@pytest.fixture(scope="module")
def ort_sessions():
    sessions = {}
    for kind in ("unconditional", "conditional"):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.log_severity_level = 3
        sessions[kind] = ort.InferenceSession(
            str(MODELS_DIR / f"{kind}.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
    return sessions


def test_exported_onnx_files_exist_and_hashes_are_stable(metadata: dict) -> None:
    assert metadata["opset"] == EXPORT_OPSET
    for kind in ("unconditional", "conditional"):
        record = metadata["models"][kind]
        onnx_path = MODELS_DIR / record["onnx_file"]
        assert onnx_path.is_file()
        assert onnx_path.stat().st_size == record["onnx_size_bytes"]
        actual_sha = file_sha256(onnx_path)
        assert actual_sha == record["onnx_sha256"]
        assert actual_sha == EXPECTED_ONNX_SHA256[kind]
        deterministic = record["deterministic_export"]
        assert deterministic["runs"] == 2
        assert deterministic["identical"] is True
        assert deterministic["sha256_runs"] == [actual_sha, actual_sha]


def test_onnx_input_output_names_shapes_and_dtypes(metadata: dict) -> None:
    for kind in ("unconditional", "conditional"):
        model = onnx.load(str(MODELS_DIR / f"{kind}.onnx"))
        onnx.checker.check_model(model, full_check=True)

        ai_onnx_opsets = [
            int(item.version)
            for item in model.opset_import
            if (item.domain or "ai.onnx") == "ai.onnx"
        ]
        assert ai_onnx_opsets == [EXPORT_OPSET]

        inputs = [(value.name, tensor_shape(value)) for value in model.graph.input]
        assert inputs == EXPECTED_INPUTS[kind]
        for value in model.graph.input:
            expected_dtype = (
                "float32" if value.name == "x_t" else "int64"
            )
            assert DTYPE_NAMES[value.type.tensor_type.elem_type] == expected_dtype

        assert len(model.graph.output) == 1
        output = model.graph.output[0]
        assert output.name == "predicted_noise"
        assert tensor_shape(output) == [1, 1, 32, 32]
        assert DTYPE_NAMES[output.type.tensor_type.elem_type] == "float32"

        node_types = {node.op_type for node in model.graph.node}
        assert node_types <= WEBGPU_SUPPORTED_OPS
        assert "GroupNormalization" not in node_types
        assert "InstanceNormalization" in node_types
        assert not {
            "MatMul",
            "Softmax",
            "Transpose",
        }.difference(node_types)
        assert all(not node.domain or node.domain == "ai.onnx" for node in model.graph.node)
        assert all(
            initializer.data_location != onnx.TensorProto.EXTERNAL
            for initializer in model.graph.initializer
        )
        assert metadata["models"][kind]["graph"]["node_types"] == sorted(node_types)


def test_pytorch_and_onnx_outputs_match_for_required_cases(
    loaded_models,
    ort_sessions,
) -> None:
    all_cases = required_verification_cases()
    for kind in ("unconditional", "conditional"):
        for case in all_cases[kind]:
            pytorch_output = run_pytorch_case(
                loaded_models[kind].model,
                case,
            )
            onnx_output = run_onnx_case(ort_sessions[kind], case)
            metrics = compare_outputs(pytorch_output, onnx_output)
            assert metrics["pytorch_finite"] is True
            assert metrics["onnx_finite"] is True
            assert metrics["max_absolute_error"] < 5e-5
            assert metrics["mean_absolute_error"] < 1e-5

            repeated = run_onnx_case(ort_sessions[kind], case)
            assert np.max(np.abs(onnx_output - repeated)) == 0.0


def test_every_public_conditional_label_0_to_9_is_inferable(
    loaded_models,
    ort_sessions,
) -> None:
    base_case = next(
        case
        for case in required_verification_cases()["conditional"]
        if case.timestep == 500 and case.class_label == 0
    )
    outputs = []
    for label in range(10):
        case = replace(
            base_case,
            name=f"t500_label{label}",
            class_label=label,
        )
        pytorch_output = run_pytorch_case(
            loaded_models["conditional"].model,
            case,
        )
        onnx_output = run_onnx_case(ort_sessions["conditional"], case)
        assert onnx_output.shape == (1, 1, 32, 32)
        assert onnx_output.dtype == np.float32
        assert np.isfinite(onnx_output).all()
        assert compare_outputs(pytorch_output, onnx_output)["max_absolute_error"] < 5e-5
        outputs.append(onnx_output)
    assert np.max(np.abs(outputs[0] - outputs[7])) > 0.0


@pytest.mark.parametrize("label", [-1, 10, 11, 99])
def test_out_of_range_public_labels_are_rejected_before_export(label: int) -> None:
    with pytest.raises(ValueError, match=r"\[0, 9\]"):
        validate_public_label(label)


@pytest.mark.parametrize("label", [0, 1, 7, 9])
def test_valid_public_labels_are_accepted(label: int) -> None:
    assert validate_public_label(label) == label


def test_export_contract_rejects_out_of_range_conditional_label(
    loaded_models,
) -> None:
    with pytest.raises(ValueError, match=r"\[0, 9\]"):
        validate_export_contract(
            "conditional",
            loaded_models["conditional"].model,
            timesteps=[10, 500, 999],
            labels=[0, 7, 10],
        )
