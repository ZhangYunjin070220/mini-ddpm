import {
  IMAGE_ELEMENT_COUNT,
  OnnxInputError,
  validateSessionInterface,
} from "./onnxInputs.js";
import { sha256Hex } from "./fixtures.js";
import {
  classifyModelLoadError,
  detectWebGpuSupport,
  WebGpuAppError,
} from "./webgpuSupport.js";

export const ONNX_RUNTIME_WEB_VERSION = "1.31.1";

function normalizeBaseUrl(baseUrl) {
  const fallback = globalThis.location?.href ?? "http://localhost/";
  const resolved = new URL(baseUrl ?? "./", fallback);
  if (!resolved.pathname.endsWith("/")) {
    resolved.pathname += "/";
  }
  return resolved;
}

function responseError(url, response) {
  return new WebGpuAppError({
    code: "asset-fetch-failed",
    title: "A static model asset could not be loaded",
    message: `Fetching ${url} failed with HTTP ${response.status} ${response.statusText}.`,
    action:
      "Verify that the Vite/public asset paths are correct and that the static " +
      "server returns the ONNX, metadata, and WASM files.",
    details: { url: String(url), status: response.status },
  });
}

async function loadJson(url, fetchImpl) {
  const response = await fetchImpl(url);
  if (!response.ok) {
    throw responseError(url, response);
  }
  return response.json();
}

async function loadModelBytes(url, fetchImpl) {
  const response = await fetchImpl(url);
  if (!response.ok) {
    throw responseError(url, response);
  }
  return new Uint8Array(await response.arrayBuffer());
}

/**
 * Configure ONNX Runtime Web before the first WebGPU session is created.
 *
 * WebGPU still uses a WASM loader, so wasmPaths must point at the
 * same-version runtime files used by the current package's WebGPU entry,
 * copied by
 * scripts/copy-ort-assets.mjs. No wasm/cpu execution provider is requested.
 */
export function configureOnnxRuntime(
  ort,
  { wasmPaths = "./ort/", powerPreference = "high-performance" } = {},
) {
  if (!ort?.env?.wasm || !ort?.env?.webgpu) {
    throw new WebGpuAppError({
      code: "ort-runtime-invalid",
      title: "Invalid ONNX Runtime Web module",
      message: "Expected onnxruntime-web/webgpu with env.wasm and env.webgpu.",
      action: "Import the browser entry as `import * as ort from 'onnxruntime-web/webgpu'`.",
    });
  }
  ort.env.wasm.wasmPaths = wasmPaths;
  // Single-thread WASM avoids requiring COOP/COEP solely for WASM workers.
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;
  ort.env.webgpu.powerPreference = powerPreference;
}

function asProviderNames(value) {
  if (!Array.isArray(value)) {
    return null;
  }
  return value.map((entry) => (typeof entry === "string" ? entry : entry?.name));
}

function normalizeAdapterInfo(info) {
  if (!info) {
    return null;
  }
  const normalized = {};
  for (const key of ["vendor", "architecture", "device", "description"]) {
    const value = info[key];
    if (value !== undefined && value !== null && value !== "") {
      normalized[key] = value;
    }
  }
  return Object.keys(normalized).length > 0 ? normalized : null;
}

async function inspectProviderEvidence({
  ort,
  session,
  modelKind,
  requestedProvider,
  gpuDetection,
  modelMetadata,
}) {
  const sessionReportedProviders = asProviderNames(session.executionProviders);
  if (sessionReportedProviders !== null) {
    const nonWebGpu = sessionReportedProviders.filter(
      (provider) =>
        provider !== "webgpu" && provider !== "cpu" && provider !== "wasm",
    );
    const hasWebGpu = sessionReportedProviders.includes("webgpu");
    const hasFallback = sessionReportedProviders.some(
      (provider) => provider === "wasm" || provider === "cpu",
    );
    if (!hasWebGpu || hasFallback || nonWebGpu.length > 0) {
      throw new WebGpuAppError({
        code: "provider-fallback-detected",
        title: "The ONNX session did not remain WebGPU-only",
        message:
          `Session reported execution providers ` +
          `${JSON.stringify(sessionReportedProviders)} for ${modelKind}.`,
        action:
          "Do not use this session for WebGPU output. Remove all CPU/WASM " +
          "execution providers and inspect unsupported operators.",
        details: { sessionReportedProviders },
      });
    }
  }

  let device = null;
  let adapter = null;
  try {
    device = await Promise.resolve(ort.env.webgpu.device);
    adapter = await Promise.resolve(ort.env.webgpu.adapter);
  } catch (error) {
    throw classifyModelLoadError(error, { modelKind });
  }
  const deviceAdapterInfo = normalizeAdapterInfo(device?.adapterInfo);
  const adapterObjectInfo = normalizeAdapterInfo(adapter?.info);
  const detectedAdapterInfo = normalizeAdapterInfo(
    gpuDetection.adapterInfo?.info,
  );
  const adapterInfo =
    deviceAdapterInfo ?? adapterObjectInfo ?? detectedAdapterInfo;

  if (!device) {
    throw new WebGpuAppError({
      code: "provider-verification-failed",
      title: "WebGPU provider could not be verified",
      message:
        `The ${modelKind} session was created, but ONNX Runtime did not expose ` +
        "a WebGPU device after initialization.",
      action:
        "Treat this as a WebGPU initialization failure. Do not relabel a " +
        "WASM/CPU result as WebGPU.",
      details: {
        sessionReportedProviders,
        requestedExecutionProviders: [requestedProvider],
      },
    });
  }

  // The ORT WebGPU operator table marks Reshape as a metadata/layout operation
  // with no GPU kernel. ORT can assign those shape-only nodes to its CPU
  // support path while the actual U-Net arithmetic remains on the WebGPU EP.
  // Surface that delegation explicitly instead of claiming every node is GPU.
  const cpuAssistedNodeTypes = (
    modelMetadata.graph?.node_types ?? ["Reshape"]
  ).filter((operator) => operator === "Reshape" || operator === "Shape");

  return {
    requestedExecutionProviders: [requestedProvider],
    sessionReportedProviders,
    webgpuDeviceCreated: true,
    webgpuAdapterAvailable: Boolean(adapter || adapterInfo),
    adapterInfo,
    cpuOrWasmExecutionProviderRequested: false,
    forceCpuNodeNames: [],
    otherExecutionProvidersRequested: false,
    cpuAssistedNodeTypes,
    allNodesAssignedToWebGpu: cpuAssistedNodeTypes.length === 0,
    verificationScope:
      "WebGPU execution provider is active. Shape/metadata nodes listed in " +
      "cpuAssistedNodeTypes may be delegated internally by ONNX Runtime.",
    verified: true,
  };
}

/**
 * Load one model with a strict WebGPU-only session.
 *
 * Returns the real ORT session, model kind, load time, integrity hashes,
 * verified session metadata, and provider evidence. If the `webgpu` backend
 * is unavailable, ORT throws; this function never retries with WASM/CPU.
 */
export async function loadWebGpuModel({
  modelKind,
  assetsBaseUrl = "./",
  ort,
  fetchImpl = globalThis.fetch,
  cryptoImpl = globalThis.crypto,
  detectGpu = detectWebGpuSupport,
  detectGpuOptions = {},
  onStage = null,
  now = () => performance.now(),
}) {
  if (modelKind !== "unconditional" && modelKind !== "conditional") {
    throw new WebGpuAppError({
      code: "invalid-model-kind",
      title: "Unknown model kind",
      message: `modelKind must be "unconditional" or "conditional", got ${modelKind}.`,
      action: "Choose one of the exported browser models.",
    });
  }
  if (!ort?.InferenceSession || typeof ort.InferenceSession.create !== "function") {
    throw new WebGpuAppError({
      code: "ort-runtime-invalid",
      title: "ONNX Runtime Web is unavailable",
      message: "The WebGPU ONNX Runtime module was not provided to the loader.",
      action:
        "Import `onnxruntime-web/webgpu` and pass it to loadWebGpuModel.",
    });
  }
  if (typeof fetchImpl !== "function") {
    throw new WebGpuAppError({
      code: "fetch-unavailable",
      title: "Fetch API is unavailable",
      message: "The browser cannot fetch static ONNX assets.",
      action: "Use a modern browser and serve the application over HTTP(S).",
    });
  }

  const baseUrl = normalizeBaseUrl(assetsBaseUrl);
  const gpuDetection = await detectGpu(detectGpuOptions);
  if (!gpuDetection.ok) {
    throw new WebGpuAppError(gpuDetection);
  }

  if (onStage) {
    await onStage({
      stage: "downloading",
      modelKind,
      message: `Fetching ${modelKind}.onnx`,
    });
  }
  const metadataUrl = new URL("models/model_metadata.json", baseUrl);
  const metadata = await loadJson(metadataUrl, fetchImpl);
  const modelMetadata = metadata.models?.[modelKind];
  if (!modelMetadata) {
    throw new WebGpuAppError({
      code: "model-metadata-missing",
      title: "The model metadata does not describe this model",
      message: `model_metadata.json has no entry for ${modelKind}.`,
      action: "Rebuild the browser ONNX artifacts and metadata.",
    });
  }

  const modelUrl = new URL(`models/${modelMetadata.onnx_file}`, baseUrl);
  const modelLoadStarted = now();
  const modelBytes = await loadModelBytes(modelUrl, fetchImpl);
  const fetchDone = now();
  const fetchElapsedMs = fetchDone - modelLoadStarted;
  const modelSha256 = await sha256Hex(modelBytes, { cryptoImpl });
  if (modelSha256 !== modelMetadata.onnx_sha256) {
    throw new WebGpuAppError({
      code: "model-sha-mismatch",
      title: "ONNX model integrity check failed",
      message:
        `Fetched ${modelKind}.onnx SHA256 ${modelSha256} does not match ` +
        `model_metadata.json ${modelMetadata.onnx_sha256}.`,
      action:
        "Replace the static ONNX asset or regenerate the metadata and fixtures.",
      details: {
        expected: modelMetadata.onnx_sha256,
        actual: modelSha256,
      },
    });
  }

  if (onStage) {
    await onStage({
      stage: "initializing-webgpu",
      modelKind,
      message: `Initializing ONNX Runtime WebGPU for ${modelKind}`,
    });
  }
  const requestedProvider = {
    name: "webgpu",
    preferredLayout: "NCHW",
    forceCpuNodeNames: [],
    validationMode: "basic",
  };
  const sessionStarted = now();
  let session;
  try {
    session = await ort.InferenceSession.create(modelBytes, {
      executionProviders: [requestedProvider],
      graphOptimizationLevel: "basic",
    });
  } catch (error) {
    throw classifyModelLoadError(error, { modelKind });
  }
  const sessionDone = now();
  const modelLoadMs = sessionDone - modelLoadStarted;
  const sessionInitMs = sessionDone - sessionStarted;

  let sessionInterface;
  try {
    sessionInterface = validateSessionInterface(
      session,
      modelKind,
      modelMetadata,
    );
  } catch (error) {
    if (error instanceof OnnxInputError) {
      throw new WebGpuAppError({
        code: "model-interface-mismatch",
        title: "ONNX input/output contract is unexpected",
        message: error.message,
        action:
          "Regenerate the ONNX model from the audited exporter and verify the " +
          "session's real inputNames/outputNames.",
        details: { originalCode: error.code },
      });
    }
    throw error;
  }

  if (
    modelMetadata.inputs[0].dtype !== "float32" ||
    modelMetadata.inputs[0].shape[0] !== 1 ||
    modelMetadata.inputs[0].shape.reduce((a, b) => a * b, 1) !==
      IMAGE_ELEMENT_COUNT
  ) {
    throw new WebGpuAppError({
      code: "model-input-contract",
      title: "The browser input contract is not batch-1 float32",
      message: "The model metadata does not describe [1,1,32,32] float32 x_t.",
      action: "Re-export the fixed batch=1 Web ONNX models.",
    });
  }

  const providerEvidence = await inspectProviderEvidence({
    ort,
    session,
    modelKind,
    requestedProvider,
    gpuDetection,
    modelMetadata,
  });
  if (onStage) {
    await onStage({
      stage: "loaded",
      modelKind,
      message: `${modelKind} WebGPU session is ready`,
      loadMs: modelLoadMs,
      providerEvidence,
    });
  }

  return {
    session,
    modelKind,
    loadMs: modelLoadMs,
    fetchElapsedMs,
    sessionInitMs,
    modelBytes: modelBytes.byteLength,
    modelSha256,
    metadata,
    modelMetadata,
    sessionInterface,
    inputNames: [...session.inputNames],
    outputNames: [...session.outputNames],
    providerEvidence,
    gpu: {
      code: gpuDetection.code,
      adapterInfo: gpuDetection.adapterInfo,
    },
  };
}
