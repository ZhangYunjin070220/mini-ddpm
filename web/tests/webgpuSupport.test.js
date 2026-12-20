import assert from "node:assert/strict";
import test from "node:test";

import {
  WebGpuAppError,
  classifyModelLoadError,
  detectWebGpuSupport,
} from "../src/inference/webgpuSupport.js";

test("secure-context and navigator.gpu absence are distinct", async () => {
  const insecure = await detectWebGpuSupport({
    isSecureContext: false,
    gpu: {},
  });
  assert.equal(insecure.ok, false);
  assert.equal(insecure.code, "insecure-context");
  assert.match(insecure.action, /HTTPS|localhost/);

  const missing = await detectWebGpuSupport({
    isSecureContext: true,
    gpu: undefined,
  });
  assert.equal(missing.ok, false);
  assert.equal(missing.code, "navigator-gpu-unavailable");
  assert.match(missing.message, /navigator\.gpu/);
});

test("browser API with no adapter returns adapter-unavailable", async () => {
  const result = await detectWebGpuSupport({
    gpu: {
      async requestAdapter() {
        return null;
      },
    },
  });
  assert.equal(result.ok, false);
  assert.equal(result.code, "adapter-unavailable");
  assert.match(result.action, /hardware acceleration|driver/i);
});

test("permission errors and adapter request failures are classified separately", async () => {
  const denied = await detectWebGpuSupport({
    gpu: {
      async requestAdapter() {
        const error = new Error("permission denied by policy");
        error.name = "NotAllowedError";
        throw error;
      },
    },
  });
  assert.equal(denied.ok, false);
  assert.equal(denied.code, "permission-or-security");

  const failed = await detectWebGpuSupport({
    gpu: {
      async requestAdapter() {
        throw new Error("driver reset");
      },
    },
  });
  assert.equal(failed.ok, false);
  assert.equal(failed.code, "adapter-request-failed");
});

test("available adapter includes adapter evidence", async () => {
  const adapter = {
    info: {
      vendor: "test-vendor",
      architecture: "test-arch",
      device: "test-device",
      description: "test-gpu",
    },
  };
  const result = await detectWebGpuSupport({
    gpu: {
      async requestAdapter() {
        return adapter;
      },
    },
  });
  assert.equal(result.ok, true);
  assert.equal(result.adapter, adapter);
  assert.equal(result.adapterInfo.info.vendor, "test-vendor");
});

test("ORT session failures distinguish unsupported operators and WebGPU init", () => {
  const operator = classifyModelLoadError(
    new Error("No OpKernel was registered to support Op GroupNormalization"),
    { modelKind: "unconditional" },
  );
  assert.ok(operator instanceof WebGpuAppError);
  assert.equal(operator.code, "unsupported-operator");
  assert.match(operator.action, /operator table/);

  const session = classifyModelLoadError(
    new Error("WebGPU device initialization failed: adapter lost"),
    { modelKind: "conditional" },
  );
  assert.equal(session.code, "webgpu-session-init-failed");
});
