from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.diffusion import DiffusionSchedule
from src.sample import ddim_sample, load_model_checkpoint, make_sampling_timesteps
from tools.build_web_alignment_fixture import (
    DEFAULT_CONDITIONAL_CHECKPOINT,
    DEFAULT_UNCONDITIONAL_CHECKPOINT,
    DTYPE_NUMPY,
    INITIAL_NOISE_FILE,
    SINGLE_STEP_TIMESTEP,
    build_schedule_payload,
    bytes_sha256,
    bytes_to_tensor,
    generate_initial_noise,
    pack_tensor_bundle,
    tensor_to_le_f32_bytes,
    verify_manifest_roundtrip,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "web" / "public" / "models"
FIXTURE_DIR = PROJECT_ROOT / "web" / "public" / "fixtures"
MANIFEST_PATH = FIXTURE_DIR / "manifest.json"
SCHEDULE_PATH = MODELS_DIR / "schedule.json"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"

EXPECTED_BINARY_FILES = {
    "alignment_initial_noise.bin",
    "unconditional_alignment.bin",
    "conditional_label7_alignment.bin",
}
EXPECTED_MODEL_TENSORS = [
    "single_step_t999_predicted_noise",
    "ddim_10_final",
    "ddim_20_final",
    "ddim_50_final",
    "ddim_200_final",
]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@pytest.fixture(scope="module")
def manifest() -> dict:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def schedule_payload() -> dict:
    return json.loads(SCHEDULE_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def model_metadata() -> dict:
    return json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def loaded_models():
    return {
        "unconditional": load_model_checkpoint(
            DEFAULT_UNCONDITIONAL_CHECKPOINT,
            torch.device("cpu"),
        )[0],
        "conditional": load_model_checkpoint(
            DEFAULT_CONDITIONAL_CHECKPOINT,
            torch.device("cpu"),
        )[0],
    }


def test_schedule_constants_match_diffusion_schedule(schedule_payload: dict) -> None:
    assert schedule_payload["T"] == 1000
    assert schedule_payload["num_timesteps"] == 1000
    assert schedule_payload["beta_start"] == pytest.approx(1e-4)
    assert schedule_payload["beta_end"] == pytest.approx(0.02)
    assert schedule_payload["alpha_bar_dtype"] == "float32"
    assert schedule_payload["alpha_bar_length"] == 1000
    assert len(schedule_payload["alpha_bar"]) == 1000
    assert "num_steps - 1 transitions" in schedule_payload["sampling_step_semantics"]

    schedule = DiffusionSchedule()
    serialized = np.asarray(schedule_payload["alpha_bar"], dtype=DTYPE_NUMPY)
    expected = schedule.alpha_bars.detach().cpu().numpy().astype(
        DTYPE_NUMPY,
        copy=False,
    )
    assert np.array_equal(serialized, expected)
    assert float(serialized[0]) == pytest.approx(0.9998999834060669)
    assert float(serialized[-1]) == pytest.approx(4.0358307160204276e-05)


@pytest.mark.parametrize("step_count", [10, 20, 50, 200])
def test_sampling_timesteps_are_strict_and_include_endpoints(
    schedule_payload: dict,
    step_count: int,
) -> None:
    timesteps = schedule_payload["sampling_timesteps"][str(step_count)]
    assert timesteps[0] == 999
    assert timesteps[-1] == 0
    assert len(timesteps) == step_count
    assert len(set(timesteps)) == step_count
    assert all(
        later < earlier
        for earlier, later in zip(timesteps, timesteps[1:])
    )
    assert timesteps == make_sampling_timesteps(step_count).tolist()


def test_manifest_binary_shape_dtype_offsets_and_sha(manifest: dict) -> None:
    assert manifest["seed"] == 20261117
    assert manifest["dtype"] == "float32"
    assert manifest["byte_order"] == "little-endian"
    assert manifest["order"] == "C-order"
    assert manifest["batch_size"] == 1
    assert manifest["image_shape"] == [1, 1, 32, 32]
    assert set(manifest["files"]) == EXPECTED_BINARY_FILES
    assert manifest["shared_initial_noise_file"] == INITIAL_NOISE_FILE

    verify_manifest_roundtrip(MANIFEST_PATH)
    for filename, file_record in manifest["files"].items():
        path = FIXTURE_DIR / filename
        assert path.is_file()
        assert path.stat().st_size == file_record["size_bytes"]
        assert file_sha256(path) == file_record["sha256"]
        assert file_record["dtype"] == "float32"
        assert file_record["byte_order"] == "little-endian"
        assert file_record["order"] == "C-order"

        for tensor in file_record["tensors"]:
            assert tensor["dtype"] == "float32"
            assert tensor["byte_order"] == "little-endian"
            assert tensor["order"] == "C-order"
            assert tensor["shape"] == [1, 1, 32, 32]
            assert tensor["length_bytes"] == 4 * 32 * 32
            assert tensor["offset"] % 4 == 0

    initial = manifest["files"][INITIAL_NOISE_FILE]["tensors"]
    assert [tensor["name"] for tensor in initial] == ["initial_noise"]
    assert initial[0]["offset"] == 0
    assert len(initial[0]["sha256"]) == 64


def test_binary_payloads_decode_and_reencode_byte_exactly(manifest: dict) -> None:
    for filename, file_record in manifest["files"].items():
        payload = (FIXTURE_DIR / filename).read_bytes()
        for tensor in file_record["tensors"]:
            decoded = bytes_to_tensor(
                payload,
                shape=tensor["shape"],
                offset=tensor["offset"],
                length_bytes=tensor["length_bytes"],
            )
            assert decoded.dtype == torch.float32
            assert list(decoded.shape) == [1, 1, 32, 32]
            reencoded = tensor_to_le_f32_bytes(decoded)
            segment = payload[
                tensor["offset"] : tensor["offset"] + tensor["length_bytes"]
            ]
            assert reencoded == segment
            assert bytes_sha256(reencoded) == tensor["sha256"]


def test_manifest_models_match_checkpoints_and_onnx_models(
    manifest: dict,
    model_metadata: dict,
) -> None:
    for kind in ("unconditional", "conditional"):
        record = manifest["models"][kind]
        exported = model_metadata["models"][kind]
        checkpoint_path = PROJECT_ROOT / record["checkpoint"]["path"]
        assert checkpoint_path.is_file()
        assert file_sha256(checkpoint_path) == record["checkpoint"]["sha256"]
        assert record["checkpoint"]["sha256"] == exported["checkpoint_sha256"]

        onnx_path = (FIXTURE_DIR / record["onnx_model"]["path"]).resolve()
        assert onnx_path == (MODELS_DIR / f"{kind}.onnx").resolve()
        assert file_sha256(onnx_path) == record["onnx_model"]["sha256"]
        assert record["onnx_model"]["sha256"] == exported["onnx_sha256"]

        assert record["single_step"]["timestep"] == SINGLE_STEP_TIMESTEP
        assert record["single_step"]["input_tensor_file"] == INITIAL_NOISE_FILE
        assert record["single_step"]["input_shape"] == [1, 1, 32, 32]
        assert record["full_ddim"]["eta"] == 0.0
        assert record["full_ddim"]["initial_noise_file"] == INITIAL_NOISE_FILE
        assert record["full_ddim"]["dtype"] == "float32"
        assert record["full_ddim"]["byte_order"] == "little-endian"
        assert record["full_ddim"]["memory_order"] == "C-order"
        assert set(record["full_ddim"]["steps"]) == {"10", "20", "50", "200"}

        assert set(EXPECTED_MODEL_TENSORS) == {
            tensor["name"]
            for tensor in manifest["files"][record["binary_file"]]["tensors"]
        }
    assert manifest["models"]["unconditional"]["full_ddim"]["class_label"] is None
    assert manifest["models"]["conditional"]["full_ddim"]["class_label"] == 7


def test_schedule_and_initial_noise_regeneration_is_byte_reproducible(
    manifest: dict,
    schedule_payload: dict,
) -> None:
    assert build_schedule_payload() == schedule_payload

    first = generate_initial_noise(manifest["seed"])
    second = generate_initial_noise(manifest["seed"])
    first_blob, first_entries = pack_tensor_bundle([("initial_noise", first)])
    second_blob, second_entries = pack_tensor_bundle([("initial_noise", second)])
    assert first_blob == second_blob
    assert first_entries == second_entries
    assert first_blob == (FIXTURE_DIR / INITIAL_NOISE_FILE).read_bytes()
    assert bytes_sha256(first_blob) == manifest["shared_initial_noise_sha256"]


def test_recomputed_model_outputs_match_fixture_bytes_exactly(
    manifest: dict,
    loaded_models,
) -> None:
    initial_payload = (FIXTURE_DIR / INITIAL_NOISE_FILE).read_bytes()
    initial_noise = bytes_to_tensor(
        initial_payload,
        shape=[1, 1, 32, 32],
    )
    schedule = DiffusionSchedule()
    timestep = torch.tensor([SINGLE_STEP_TIMESTEP], dtype=torch.int64)
    for kind in ("unconditional", "conditional"):
        record = manifest["models"][kind]
        model = loaded_models[kind]
        label = record["full_ddim"]["class_label"]
        labels = (
            None
            if label is None
            else torch.tensor([label], dtype=torch.int64)
        )
        with torch.inference_mode():
            if labels is None:
                single = model(initial_noise, timestep)
            else:
                single = model(
                    initial_noise,
                    timestep,
                    class_labels=labels,
                )
        named_tensors = [
            ("single_step_t999_predicted_noise", single.detach().cpu().float())
        ]
        for step_count in (10, 20, 50, 200):
            result = ddim_sample(
                model,
                schedule,
                batch_size=1,
                num_steps=step_count,
                eta=0.0,
                seed=manifest["seed"],
                device="cpu",
                initial_noise=initial_noise,
                class_labels=labels,
            )
            named_tensors.append((f"ddim_{step_count}_final", result.samples))
        rebuilt, _ = pack_tensor_bundle(named_tensors)
        assert rebuilt == (FIXTURE_DIR / record["binary_file"]).read_bytes()
