import assert from "node:assert/strict";
import { createHash, webcrypto } from "node:crypto";
import test from "node:test";

import {
  configureOnnxRuntime,
  loadWebGpuModel,
} from "../src/inference/modelLoader.js";
import { WebGpuAppError } from "../src/inference/webgpuSupport.js";

const MODEL_BYTES = new Uint8Array([8, 6, 7, 5, 3, 0, 9]);
const MODEL_SHA = createHash("sha256").update(MODEL_BYTES).digest("hex");

function metadataFor(kind) {
  return {
    models: {
      [kind]: {
        kind,
        onnx_file: `${kind}.onnx`,
        onnx_sha256: MODEL_SHA,
        inputs:
          kind === "conditional"
            ? [
                { name: "x_t", shape: [1, 1, 32, 32], dtype: "float32" },
                { name: "timestep", shape: [1], dtype: "int64" },
                { name: "class_label", shape: [1], dtype: "int64" },
              ]
            : [
                { name: "x_t", shape: [1, 1, 32, 32], dtype: "float32" },
                { name: "timestep", shape: [1], dtype: "int64" },
              ],
        outputs: [
          {
            name: "predicted_noise",
            shape: [1, 1, 32, 32],
            dtype: "float32",
          },
        ],
        graph: {
          node_types: ["Conv", "InstanceNormalization", "Reshape", "Softmax"],
        },
      },
    },
  };
}

function fakeFetch(kind) {
  const metadata = metadataFor(kind);
  return async (url) => {
    const text = String(url);
    if (text.endsWith("/models/model_metadata.json")) {
      return {
        ok: true,
        status: 200,
        async json() {
          return metadata;
        },
      };
    }
    if (text.endsWith(`/models/${kind}.onnx`)) {
      return {
        ok: true,
        status: 200,
        async arrayBuffer() {
          return MODEL_BYTES.slice().buffer;
        },
      };
    }
    throw new Error(`unexpected URL ${url}`);
  };
}

function successfulDetection() {
  return {
    ok: true,
    code: "available",
    adapter: { info: { vendor: "fake" } },
    adapterInfo: {
      hasAdapter: true,
      info: {
        vendor: "fake",
        architecture: "fake-arch",
        device: "fake-device",
        description: "fake-gpu",
      },
    },
  };
}

function createFakeOrt(kind, { createError = null, reportedProviders = null } = {}) {
  const captures = {};
  class FakeSession {
    constructor() {
      this.inputNames = metadataFor(kind).models[kind].inputs.map((x) => x.name);
      this.outputNames = ["predicted_noise"];
      if (reportedProviders !== null) {
        this.executionProviders = reportedProviders;
      }
    }
  }
  const ort = {
    env: {
      wasm: { wasmPaths: "", numThreads: 0, proxy: false },
      webgpu: {
        powerPreference: "low-power",
        device: null,
        adapter: null,
      },
    },
    InferenceSession: {
      async create(bytes, options) {
        captures.bytes = bytes;
        captures.options = options;
        if (createError) {
          throw createError;
        }
        ort.env.webgpu.device = {
          adapterInfo: {
            vendor: "fake",
            architecture: "fake-arch",
            device: "fake-device",
            description: "fake-gpu",
          },
        };
        ort.env.webgpu.adapter = { info: { vendor: "fake" } };
        return new FakeSession();
      },
    },
  };
  return { ort, captures };
}

test("configureOnnxRuntime points at local runtime assets without CPU fallback", () => {
  const { ort } = createFakeOrt("unconditional");
  configureOnnxRuntime(ort, { wasmPaths: "https://example.test/ort/" });
  assert.equal(ort.env.wasm.wasmPaths, "https://example.test/ort/");
  assert.equal(ort.env.wasm.numThreads, 1);
  assert.equal(ort.env.wasm.proxy, false);
  assert.equal(ort.env.webgpu.powerPreference, "high-performance");
});

test("loadWebGpuModel creates a strict WebGPU-only session and returns evidence", async () => {
  const { ort, captures } = createFakeOrt("unconditional");
  let time = 100;
  const stages = [];
  const loaded = await loadWebGpuModel({
    modelKind: "unconditional",
    assetsBaseUrl: new URL("https://example.test/app/"),
    ort,
    fetchImpl: fakeFetch("unconditional"),
    cryptoImpl: webcrypto,
    detectGpu: async () => successfulDetection(),
    onStage: (event) => {
      stages.push(event.stage);
    },
    now: () => {
      const value = time;
      time += 10;
      return value;
    },
  });

  assert.equal(loaded.modelKind, "unconditional");
  assert.equal(loaded.modelBytes, MODEL_BYTES.byteLength);
  assert.equal(loaded.modelSha256, MODEL_SHA);
  assert.equal(loaded.loadMs, 30);
  assert.equal(loaded.fetchElapsedMs, 10);
  assert.equal(loaded.sessionInitMs, 10);
  assert.deepEqual(stages, ["downloading", "initializing-webgpu", "loaded"]);
  assert.deepEqual(loaded.inputNames, ["x_t", "timestep"]);
  assert.deepEqual(loaded.outputNames, ["predicted_noise"]);
  assert.equal(loaded.providerEvidence.verified, true);
  assert.equal(loaded.providerEvidence.webgpuDeviceCreated, true);
  assert.equal(
    loaded.providerEvidence.cpuOrWasmExecutionProviderRequested,
    false,
  );
  assert.equal(loaded.providerEvidence.otherExecutionProvidersRequested, false);
  assert.equal(loaded.providerEvidence.allNodesAssignedToWebGpu, false);
  assert.deepEqual(loaded.providerEvidence.cpuAssistedNodeTypes, ["Reshape"]);

  const options = captures.options;
  assert.equal(options.executionProviders.length, 1);
  assert.equal(options.executionProviders[0].name, "webgpu");
  assert.deepEqual(options.executionProviders[0].forceCpuNodeNames, []);
  assert.equal(options.graphOptimizationLevel, "basic");
  assert.equal(JSON.stringify(options).includes("wasm"), false);
});

test("loader rejects a session that reports a CPU/WASM fallback provider", async () => {
  const { ort } = createFakeOrt("unconditional", {
    reportedProviders: ["webgpu", "wasm"],
  });
  await assert.rejects(
    () =>
      loadWebGpuModel({
        modelKind: "unconditional",
        assetsBaseUrl: "https://example.test/app/",
        ort,
        fetchImpl: fakeFetch("unconditional"),
        cryptoImpl: webcrypto,
        detectGpu: async () => successfulDetection(),
      }),
    (error) =>
      error instanceof WebGpuAppError &&
      error.code === "provider-fallback-detected",
  );
});

test("loader classifies an unsupported ONNX operator explicitly", async () => {
  const { ort } = createFakeOrt("conditional", {
    createError: new Error(
      "No OpKernel was registered to support Op GroupNormalization",
    ),
  });
  await assert.rejects(
    () =>
      loadWebGpuModel({
        modelKind: "conditional",
        assetsBaseUrl: "https://example.test/app/",
        ort,
        fetchImpl: fakeFetch("conditional"),
        cryptoImpl: webcrypto,
        detectGpu: async () => successfulDetection(),
      }),
    (error) =>
      error instanceof WebGpuAppError &&
      error.code === "unsupported-operator",
  );
});

test("installed ONNX Runtime Web browser entry exposes the expected version", async () => {
  const ort = await import("onnxruntime-web/webgpu");
  assert.equal(ort.env.versions.web, "1.31.1");
  assert.equal(typeof ort.InferenceSession.create, "function");
  assert.equal(typeof ort.Tensor, "function");
});
