export class WebGpuAppError extends Error {
  constructor({ code, title, message, action, details = null, cause = null }) {
    super(message);
    this.name = "WebGpuAppError";
    this.code = code;
    this.title = title;
    this.action = action;
    this.details = details;
    if (cause) {
      this.cause = cause;
    }
  }

  toJSON() {
    return {
      name: this.name,
      code: this.code,
      title: this.title,
      message: this.message,
      action: this.action,
      details: this.details,
    };
  }
}

function errorDetails(error) {
  if (!error) {
    return {};
  }
  return {
    name: error.name ?? "Error",
    message: error.message ?? String(error),
  };
}

function permissionLike(error) {
  const name = String(error?.name ?? "");
  const message = String(error?.message ?? "").toLowerCase();
  return (
    /notallowed|security/i.test(name) ||
    /permission|denied|security|not allowed/.test(message)
  );
}

function adapterSummary(adapter) {
  if (!adapter) {
    return null;
  }
  const info = adapter.info ?? adapter.adapterInfo ?? null;
  return {
    hasAdapter: true,
    info: info
      ? {
          vendor: info.vendor ?? null,
          architecture: info.architecture ?? null,
          device: info.device ?? null,
          description: info.description ?? null,
        }
      : null,
  };
}

/**
 * Distinguish the browser-level WebGPU failure modes before ORT is created.
 */
export async function detectWebGpuSupport({
  gpu = globalThis.navigator?.gpu,
  isSecureContext = globalThis.isSecureContext ?? true,
} = {}) {
  if (isSecureContext === false) {
    return {
      ok: false,
      code: "insecure-context",
      title: "WebGPU requires a secure context",
      message:
        "This page is not in a secure context, so navigator.gpu cannot be used.",
      action:
        "Serve the application over HTTPS or open it through http://localhost / " +
        "http://127.0.0.1.",
      details: {},
    };
  }
  if (!gpu) {
    return {
      ok: false,
      code: "navigator-gpu-unavailable",
      title: "navigator.gpu is unavailable",
      message:
        "This browser does not expose navigator.gpu, so WebGPU generation is " +
        "not available in this browser.",
      action:
        "Use a current Chrome or Edge build with WebGPU enabled, or check the " +
        "WebGPU browser status and GPU driver settings.",
      details: {},
    };
  }
  if (typeof gpu.requestAdapter !== "function") {
    return {
      ok: false,
      code: "webgpu-api-incomplete",
      title: "WebGPU API is incomplete",
      message: "navigator.gpu exists but requestAdapter() is unavailable.",
      action: "Update the browser or use a browser build with WebGPU enabled.",
      details: {},
    };
  }

  let adapter;
  try {
    adapter = await gpu.requestAdapter({ powerPreference: "high-performance" });
  } catch (error) {
    if (permissionLike(error)) {
      return {
        ok: false,
        code: "permission-or-security",
        title: "WebGPU access was blocked",
        message:
          "The browser blocked access to WebGPU, or the current security policy " +
          "denied it.",
        action:
          "Check site permissions, browser policy, and that the page uses HTTPS " +
          "or localhost.",
        details: errorDetails(error),
      };
    }
    return {
      ok: false,
      code: "adapter-request-failed",
      title: "WebGPU adapter request failed",
      message: `Requesting a WebGPU adapter failed: ${error?.message ?? error}`,
      action:
        "Update the browser and GPU driver, then retry in a normal browser tab.",
      details: errorDetails(error),
    };
  }
  if (!adapter) {
    return {
      ok: false,
      code: "adapter-unavailable",
      title: "No WebGPU adapter is available",
      message:
        "The browser supports navigator.gpu, but requestAdapter() returned null.",
      action:
        "Enable hardware acceleration, update the GPU driver, and check whether " +
        "this browser/OS combination exposes a compatible WebGPU adapter.",
      details: {},
    };
  }

  return {
    ok: true,
    code: "available",
    title: "WebGPU is available",
    message: "A WebGPU adapter was obtained successfully.",
    action: null,
    adapter,
    adapterInfo: adapterSummary(adapter),
    details: {},
  };
}

export function classifyModelLoadError(error, { modelKind }) {
  if (error instanceof WebGpuAppError) {
    return error;
  }
  const message = String(error?.message ?? error);
  const lower = message.toLowerCase();
  if (permissionLike(error)) {
    return new WebGpuAppError({
      code: "permission-or-security",
      title: "WebGPU permission or security failure",
      message: `The browser denied WebGPU initialization for ${modelKind}: ${message}`,
      action:
        "Check browser permissions and run the app from HTTPS or localhost. " +
        "Do not enable WASM/CPU fallback while reporting WebGPU.",
      details: errorDetails(error),
      cause: error,
    });
  }
  if (
    /no opkernel|not implemented|unsupported op|unsupported operator|failed to create kernel|kernel.*not found|operator.*not supported/.test(
      lower,
    )
  ) {
    return new WebGpuAppError({
      code: "unsupported-operator",
      title: "The WebGPU backend does not support a model operator",
      message:
        `ONNX Runtime WebGPU could not create a kernel for a node in ` +
        `${modelKind}.onnx: ${message}`,
      action:
        "Inspect the exported opset-17 graph and ORT WebGPU operator table. " +
        "Keep the model on WebGPU or fail explicitly; do not silently label a " +
        "WASM/CPU result as WebGPU.",
      details: errorDetails(error),
      cause: error,
    });
  }
  if (/webgpu|gpu device|gpuadapter|adapter|wgsl|shader|jsep/.test(lower)) {
    return new WebGpuAppError({
      code: "webgpu-session-init-failed",
      title: "ONNX Runtime WebGPU session initialization failed",
      message:
        `ONNX Runtime could not initialize the WebGPU execution provider for ` +
        `${modelKind}.onnx: ${message}`,
      action:
        "Check the browser console for WebGPU validation errors, update the " +
        "browser/GPU driver, and retry. No WASM fallback was requested.",
      details: errorDetails(error),
      cause: error,
    });
  }
  return new WebGpuAppError({
    code: "session-init-failed",
    title: "ONNX Runtime session initialization failed",
    message: `The ${modelKind} ONNX session failed to initialize: ${message}`,
    action:
      "Check that the ONNX file is intact, the WebGPU JS/WASM assets are served, " +
      "and the console does not report a network or decoding error.",
    details: errorDetails(error),
    cause: error,
  });
}
