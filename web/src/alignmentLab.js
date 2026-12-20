import * as ort from "onnxruntime-web/webgpu";

import { loadAlignmentFixture, sha256Hex } from "./inference/fixtures.js";
import {
  configureOnnxRuntime,
  loadWebGpuModel,
  ONNX_RUNTIME_WEB_VERSION,
} from "./inference/modelLoader.js";
import { generateGaussianNoise } from "./inference/prng.js";
import {
  runOnnxDenoiserStep,
  sampleWithWebGpuModel,
} from "./inference/sampler.js";
import { fetchSchedule } from "./inference/schedule.js";
import { detectWebGpuSupport } from "./inference/webgpuSupport.js";

const baseUrl = new URL("./", window.location.href);
const statusElement = document.querySelector("#labStatus");
const loadedModels = new Map();
let schedulePromise = null;

configureOnnxRuntime(ort, {
  wasmPaths: new URL("ort/", baseUrl).href,
});

function setStatus(message) {
  if (statusElement) {
    statusElement.textContent = message;
  }
}

function bytesToBase64(bytes) {
  const input = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  let binary = "";
  const chunkSize = 0x8000;
  for (let offset = 0; offset < input.length; offset += chunkSize) {
    binary += String.fromCharCode(
      ...input.subarray(offset, offset + chunkSize),
    );
  }
  return btoa(binary);
}

function float32ToLittleEndianBytes(tensor) {
  if (!(tensor instanceof Float32Array)) {
    throw new TypeError("expected Float32Array");
  }
  const buffer = new ArrayBuffer(tensor.length * 4);
  const view = new DataView(buffer);
  for (let index = 0; index < tensor.length; index += 1) {
    view.setFloat32(index * 4, tensor[index], true);
  }
  return new Uint8Array(buffer);
}

function tensorSummary(tensor) {
  let minimum = Infinity;
  let maximum = -Infinity;
  let finite = true;
  for (const value of tensor) {
    if (!Number.isFinite(value)) {
      finite = false;
      continue;
    }
    if (value < minimum) {
      minimum = value;
    }
    if (value > maximum) {
      maximum = value;
    }
  }
  return {
    length: tensor.length,
    finite,
    min: finite ? minimum : null,
    max: finite ? maximum : null,
  };
}

function maxAbsDifference(left, right) {
  if (left.length !== right.length) {
    throw new Error("tensor length mismatch");
  }
  let result = 0;
  for (let index = 0; index < left.length; index += 1) {
    result = Math.max(result, Math.abs(left[index] - right[index]));
  }
  return result;
}

function validateModelRequest(modelKind, classLabel) {
  if (modelKind !== "unconditional" && modelKind !== "conditional") {
    throw new Error(`unknown modelKind: ${modelKind}`);
  }
  if (modelKind === "unconditional") {
    if (classLabel !== null && classLabel !== undefined) {
      throw new Error("classLabel must be null for unconditional mode");
    }
    return null;
  }
  if (!Number.isInteger(classLabel) || classLabel < 0 || classLabel > 9) {
    throw new Error(`conditional classLabel must be in [0, 9], got ${classLabel}`);
  }
  return classLabel;
}

function validateSteps(steps) {
  if (![10, 20, 50, 200].includes(steps)) {
    throw new Error(`unsupported alignment steps: ${steps}`);
  }
}

async function getSchedule() {
  if (!schedulePromise) {
    schedulePromise = fetchSchedule(new URL("models/schedule.json", baseUrl));
  }
  return schedulePromise;
}

async function getModel(modelKind) {
  if (loadedModels.has(modelKind)) {
    return { loaded: loadedModels.get(modelKind), cacheReused: true };
  }
  setStatus(`Loading ${modelKind} with strict WebGPU...`);
  const loaded = await loadWebGpuModel({
    modelKind,
    assetsBaseUrl: baseUrl,
    ort,
  });
  loadedModels.set(modelKind, loaded);
  return { loaded, cacheReused: false };
}

async function exportTensor(tensor) {
  const bytes = float32ToLittleEndianBytes(tensor);
  return {
    tensorBase64: bytesToBase64(bytes),
    sha256: await sha256Hex(bytes),
    summary: tensorSummary(tensor),
  };
}

async function getEnvironment() {
  let gpuDetection;
  try {
    gpuDetection = await detectWebGpuSupport();
  } catch (error) {
    gpuDetection = {
      ok: false,
      code: "probe-error",
      message: error?.message ?? String(error),
    };
  }
  return {
    userAgent: navigator.userAgent,
    platform: navigator.platform,
    language: navigator.language,
    hardwareConcurrency: navigator.hardwareConcurrency,
    devicePixelRatio: window.devicePixelRatio,
    secureContext: window.isSecureContext,
    crossOriginIsolated: window.crossOriginIsolated,
    onnxRuntimeWebVersion: ONNX_RUNTIME_WEB_VERSION,
    wasmPaths: new URL("ort/", baseUrl).href,
    gpuDetection,
  };
}

async function getModelInfo(modelKind) {
  const entry = loadedModels.get(modelKind);
  if (!entry) {
    return null;
  }
  return {
    modelKind,
    loadMs: entry.loadMs,
    fetchElapsedMs: entry.fetchElapsedMs,
    sessionInitMs: entry.sessionInitMs,
    modelBytes: entry.modelBytes,
    modelSha256: entry.modelSha256,
    inputNames: entry.inputNames,
    outputNames: entry.outputNames,
    providerEvidence: entry.providerEvidence,
    gpu: entry.gpu,
  };
}

async function loadModelForExperiment(modelKind) {
  const { loaded, cacheReused } = await getModel(modelKind);
  return {
    ...(await getModelInfo(modelKind)),
    cacheReused,
    modelType: loaded.modelKind,
  };
}

async function singleStepFixture({ modelKind, classLabel = null }) {
  const validatedLabel = validateModelRequest(modelKind, classLabel);
  const { loaded } = await getModel(modelKind);
  const fixture = await loadAlignmentFixture({
    manifestUrl: new URL("fixtures/manifest.json", baseUrl).href,
    modelKind,
    steps: null,
  });
  const timestep = fixture.singleStep.timestep;
  const started = performance.now();
  const predictedNoise = await runOnnxDenoiserStep({
    ort,
    session: loaded.session,
    sessionInterface: loaded.sessionInterface,
    xTensor: fixture.initialNoise,
    timestep,
    classLabel: validatedLabel,
  });
  const elapsedMs = performance.now() - started;
  const output = await exportTensor(predictedNoise);
  return {
    modelKind,
    classLabel: validatedLabel,
    timestep,
    elapsedMs,
    fixtureInitialNoiseSha256: fixture.manifest.shared_initial_noise_sha256,
    fixtureExpectedSha256: fixture.singleStep.expected_tensor_sha256 ?? null,
    fixtureExpectedMaxAbsDifference: maxAbsDifference(
      predictedNoise,
      fixture.singleStep.predictedNoise,
    ),
    ...output,
  };
}

async function fullDdimFixture({
  modelKind,
  classLabel = null,
  steps,
  initialNoiseOverride = null,
}) {
  const validatedLabel = validateModelRequest(modelKind, classLabel);
  validateSteps(steps);
  const { loaded } = await getModel(modelKind);
  const schedule = await getSchedule();
  const fixture = await loadAlignmentFixture({
    manifestUrl: new URL("fixtures/manifest.json", baseUrl).href,
    modelKind,
    steps,
  });
  if (fixture.fullDdim.classLabel !== validatedLabel) {
    throw new Error(
      `fixture label mismatch: expected ${fixture.fullDdim.classLabel}, ` +
        `got ${validatedLabel}`,
    );
  }
  const initialNoise =
    initialNoiseOverride ?? fixture.initialNoise;
  if (!(initialNoise instanceof Float32Array) || initialNoise.length !== 1024) {
    throw new Error("initialNoiseOverride must be Float32Array(1024)");
  }
  const initialBytes = float32ToLittleEndianBytes(initialNoise);
  const sampling = await sampleWithWebGpuModel({
    ort,
    loadedModel: loaded,
    schedule,
    initialNoise,
    numSteps: steps,
    classLabel: validatedLabel,
  });
  const output = await exportTensor(sampling.tensor);
  return {
    modelKind,
    classLabel: validatedLabel,
    steps,
    transitions: sampling.transitions,
    timesteps: sampling.timesteps,
    eta: sampling.eta,
    elapsedMs: sampling.elapsedMs,
    initialNoiseSha256: await sha256Hex(initialBytes),
    modelSha256: loaded.modelSha256,
    fixtureFinalSha256: fixture.fullDdim.sourceTensorSha256,
    fixtureFinalMaxAbsDifference: maxAbsDifference(
      sampling.tensor,
      fixture.fullDdim.finalTensor,
    ),
    ...output,
  };
}

async function seededSample({
  modelKind,
  classLabel = null,
  steps,
  seed,
}) {
  const validatedLabel = validateModelRequest(modelKind, classLabel);
  validateSteps(steps);
  if (!Number.isSafeInteger(seed)) {
    throw new Error(`seed must be a safe integer, got ${seed}`);
  }
  const { loaded } = await getModel(modelKind);
  const schedule = await getSchedule();
  const initialNoise = generateGaussianNoise(seed, 1024);
  const initialBytes = float32ToLittleEndianBytes(initialNoise);
  const sampling = await sampleWithWebGpuModel({
    ort,
    loadedModel: loaded,
    schedule,
    initialNoise,
    numSteps: steps,
    classLabel: validatedLabel,
  });
  const output = await exportTensor(sampling.tensor);
  return {
    modelKind,
    classLabel: validatedLabel,
    steps,
    transitions: sampling.transitions,
    seed,
    elapsedMs: sampling.elapsedMs,
    initialNoiseBase64: bytesToBase64(initialBytes),
    initialNoiseSha256: await sha256Hex(initialBytes),
    modelSha256: loaded.modelSha256,
    ...output,
  };
}

const api = {
  version: 1,
  getEnvironment,
  loadModel: loadModelForExperiment,
  singleStepFixture,
  fullDdimFixture,
  seededSample,
};

Object.defineProperty(window, "__alignmentLab", {
  value: api,
  configurable: false,
  writable: false,
});

setStatus("Experiment runtime is ready.");
window.__alignmentLabReady = true;

