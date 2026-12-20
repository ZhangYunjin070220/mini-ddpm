import assert from "node:assert/strict";
import { createHash, webcrypto } from "node:crypto";
import { readFileSync } from "node:fs";
import test from "node:test";

import {
  decodeFloat32LittleEndian,
  encodeFloat32LittleEndian,
  extractTensorFromFileBytes,
  findTensorMetadata,
  loadAlignmentFixture,
} from "../src/inference/fixtures.js";

const manifest = JSON.parse(
  readFileSync(
    new URL("../public/fixtures/manifest.json", import.meta.url),
    "utf8",
  ),
);
const initialBytes = new Uint8Array(
  readFileSync(
    new URL("../public/fixtures/alignment_initial_noise.bin", import.meta.url),
  ),
);

function sha256(bytes) {
  return createHash("sha256").update(bytes).digest("hex");
}

test("fixture initial noise decodes from little-endian bytes and round-trips", () => {
  const tensor = decodeFloat32LittleEndian(initialBytes, {
    shape: [1, 1, 32, 32],
  });
  assert.ok(tensor instanceof Float32Array);
  assert.equal(tensor.length, 1024);
  assert.equal(sha256(initialBytes), manifest.shared_initial_noise_sha256);
  assert.equal(
    sha256(
      Buffer.from(
        encodeFloat32LittleEndian(tensor).buffer,
        encodeFloat32LittleEndian(tensor).byteOffset,
        encodeFloat32LittleEndian(tensor).byteLength,
      ),
    ),
    manifest.shared_initial_noise_sha256,
  );
});

test("manifest tensor metadata matches actual model fixture bytes and SHA", async () => {
  for (const [kind, fileName] of [
    ["unconditional", "unconditional_alignment.bin"],
    ["conditional", "conditional_label7_alignment.bin"],
  ]) {
    const bytes = new Uint8Array(
      readFileSync(new URL(`../public/fixtures/${fileName}`, import.meta.url)),
    );
    const model = manifest.models[kind];
    assert.equal(sha256(bytes), model.binary_file_sha256);
    assert.equal(bytes.byteLength, 20480);

    const single = await extractTensorFromFileBytes({
      fileBytes: bytes,
      manifest,
      fileName,
      tensorName: "single_step_t999_predicted_noise",
      cryptoImpl: webcrypto,
    });
    assert.equal(single.value.constructor, Float32Array);
    assert.equal(single.value.length, 1024);
    assert.equal(single.tensor.shape.join(","), "1,1,32,32");
    assert.equal(single.tensor.sha256, model.single_step.expected_tensor_sha256);
    assert.equal(single.tensor.offset, 0);

    for (const [name, offset] of [
      ["ddim_10_final", 4096],
      ["ddim_20_final", 8192],
      ["ddim_50_final", 12288],
      ["ddim_200_final", 16384],
    ]) {
      const metadata = findTensorMetadata(manifest, fileName, name).tensor;
      assert.equal(metadata.offset, offset);
      assert.equal(metadata.length_bytes, 4096);
      const decoded = decodeFloat32LittleEndian(bytes, {
        offset: metadata.offset,
        lengthBytes: metadata.length_bytes,
        shape: metadata.shape,
      });
      assert.equal(decoded.length, 1024);
      assert.equal(
        sha256(bytes.subarray(metadata.offset, metadata.offset + 4096)),
        metadata.sha256,
      );
    }
  }
});

test("alignment fixture loader reads raw shared noise and expected tensor bytes", async () => {
  const manifestBytes = readFileSync(
    new URL("../public/fixtures/manifest.json", import.meta.url),
  );
  const uncondBytes = new Uint8Array(
    readFileSync(
      new URL("../public/fixtures/unconditional_alignment.bin", import.meta.url),
    ),
  );
  const files = new Map([
    [
      "https://example.test/fixtures/manifest.json",
      { json: manifest, bytes: manifestBytes },
    ],
    [
      "https://example.test/fixtures/alignment_initial_noise.bin",
      { bytes: initialBytes },
    ],
    [
      "https://example.test/fixtures/unconditional_alignment.bin",
      { bytes: uncondBytes },
    ],
  ]);
  const fixture = await loadAlignmentFixture({
    manifestUrl: "https://example.test/fixtures/manifest.json",
    modelKind: "unconditional",
    steps: 10,
    cryptoImpl: webcrypto,
    fetchImpl: async (url) => {
      const record = files.get(String(url));
      if (!record) {
        return { ok: false, status: 404, statusText: "Not Found" };
      }
      return {
        ok: true,
        status: 200,
        async json() {
          return record.json;
        },
        async arrayBuffer() {
          return record.bytes.slice().buffer;
        },
      };
    },
  });
  assert.deepEqual(fixture.initialNoise, decodeFloat32LittleEndian(initialBytes));
  assert.equal(fixture.singleStep.timestep, 999);
  assert.equal(fixture.fullDdim.steps, 10);
  assert.equal(fixture.fullDdim.timesteps.length, 10);
  assert.equal(fixture.fullDdim.finalTensor.constructor, Float32Array);
  assert.equal(fixture.fullDdim.finalTensor.length, 1024);
});
