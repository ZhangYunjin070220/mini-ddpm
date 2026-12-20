import * as ort from "onnxruntime-web/webgpu";

import { drawTensorToCanvas } from "./inference/canvas.js";
import { loadAlignmentFixture } from "./inference/fixtures.js";
import {
  configureOnnxRuntime,
  loadWebGpuModel,
} from "./inference/modelLoader.js";
import { generateGaussianNoise } from "./inference/prng.js";
import { sampleWithWebGpuModel } from "./inference/sampler.js";
import { fetchSchedule } from "./inference/schedule.js";
import {
  detectWebGpuSupport,
  WebGpuAppError,
} from "./inference/webgpuSupport.js";

const elements = {
  workspace: document.querySelector(".workspace"),
  modelKind: document.querySelector("#modelKind"),
  classLabel: document.querySelector("#classLabel"),
  steps: document.querySelector("#steps"),
  seed: document.querySelector("#seed"),
  alignmentMode: document.querySelector("#alignmentMode"),
  modeHint: document.querySelector("#modeHint"),
  seedEcho: document.querySelector("#seedEcho"),
  generateButton: document.querySelector("#generateButton"),
  clearButton: document.querySelector("#clearButton"),
  progress: document.querySelector("#progress"),
  progressText: document.querySelector("#progressText"),
  status: document.querySelector("#status"),
  errorBox: document.querySelector("#errorBox"),
  unconditionalModelState: document.querySelector("#unconditionalModelState"),
  conditionalModelState: document.querySelector("#conditionalModelState"),
  sampleCanvas: document.querySelector("#sampleCanvas"),
  canvasDescription: document.querySelector("#canvasDescription"),
  requestedSummary: document.querySelector("#requestedSummary"),
  loadedModel: document.querySelector("#loadedModel"),
  loadTime: document.querySelector("#loadTime"),
  runKind: document.querySelector("#runKind"),
  firstRunTime: document.querySelector("#firstRunTime"),
  warmRunTime: document.querySelector("#warmRunTime"),
  generationTime: document.querySelector("#generationTime"),
  sampleTime: document.querySelector("#sampleTime"),
  canvasTime: document.querySelector("#canvasTime"),
  transitionCount: document.querySelector("#transitionCount"),
  providerStatus: document.querySelector("#providerStatus"),
  alignmentError: document.querySelector("#alignmentError"),
  providerDetails: document.querySelector("#providerDetails"),
};

const baseUrl = new URL(import.meta.env.BASE_URL, window.location.href);
const modelStates = {
  unconditional: createModelState("unconditional"),
  conditional: createModelState("conditional"),
};

let schedule = null;
let gpuProbe = null;
let fixtureSeed = null;
let generationInFlight = false;
let lastResult = null;

configureOnnxRuntime(ort, {
  wasmPaths: new URL("ort/", baseUrl).href,
});

function createModelState(modelKind) {
  return {
    modelKind,
    status: "not-loaded",
    loaded: null,
    error: null,
    generationCount: 0,
    firstRunMs: null,
    warmRunMs: null,
  };
}

function formatMs(value) {
  return Number.isFinite(value) ? `${value.toFixed(1)} ms` : "—";
}

function modelStatusText(state) {
  switch (state.status) {
    case "checking-webgpu":
      return "正在检测 WebGPU";
    case "downloading":
      return "正在下载";
    case "initializing-webgpu":
      return "正在初始化 WebGPU";
    case "loaded":
      return `已加载${state.loaded ? ` · ${(state.loaded.loadMs / 1000).toFixed(2)} s` : ""}`;
    case "error":
      return "加载失败";
    default:
      return "尚未加载";
  }
}

function updateModelStateBadges() {
  for (const [kind, element] of [
    ["unconditional", elements.unconditionalModelState],
    ["conditional", elements.conditionalModelState],
  ]) {
    const state = modelStates[kind];
    element.dataset.state = state.status;
    element.textContent = modelStatusText(state);
    element.title =
      state.status === "error"
        ? state.error?.message ?? "模型加载失败"
        : modelStatusText(state);
  }
}

function setProgress(percent, text = null) {
  const clamped = Math.min(100, Math.max(0, Number(percent) || 0));
  elements.progress.value = clamped;
  elements.progressText.textContent =
    text ?? `${clamped.toFixed(0)}% · 0/0`;
}

function setStatus(message, state = "idle") {
  elements.status.textContent = message;
  elements.status.dataset.state = state;
}

function clearError() {
  elements.errorBox.hidden = true;
  elements.errorBox.textContent = "";
}

function showError(error) {
  const isKnown = error instanceof WebGpuAppError || Boolean(error?.code);
  const title = isKnown ? error.title ?? "WebGPU 错误" : "生成失败";
  const message = error?.message ?? String(error);
  const code = error?.code ? `\n错误码：${error.code}` : "";
  const action = error?.action ? `\n处理建议：${error.action}` : "";
  elements.errorBox.hidden = false;
  elements.errorBox.textContent = `${title}\n${message}${code}${action}`;
  setStatus(title, "error");
}

function parseSeed() {
  const value = Number(elements.seed.value);
  if (!Number.isSafeInteger(value)) {
    return null;
  }
  return value;
}

function requestSummary() {
  const modelKind = elements.modelKind.value;
  const conditional = modelKind === "conditional";
  const alignment = elements.alignmentMode.checked;
  const steps = elements.steps.value;
  const label = conditional
    ? alignment
      ? 7
      : Number(elements.classLabel.value)
    : null;
  const seed = alignment ? fixtureSeed ?? "fixture" : parseSeed();
  return (
    `${modelKind} · label=${label === null ? "不送入网络" : label} · ` +
    `steps=${steps} · seed=${seed ?? "非法"}`
  );
}

function updateControlState() {
  const modelKind = elements.modelKind.value;
  const conditional = modelKind === "conditional";
  const alignment = elements.alignmentMode.checked;
  const seed = parseSeed();

  if (conditional) {
    if (alignment) {
      elements.classLabel.value = "7";
      elements.classLabel.disabled = true;
    } else {
      elements.classLabel.disabled = generationInFlight;
    }
    elements.modeHint.textContent = alignment
      ? "条件模式：对齐 fixture 固定 label=7，class_label 以 BigInt64Array [1] 送入网络。"
      : "条件模式：目标数字会作为 class_label（BigInt64Array [1]）送入条件 U-Net。";
  } else {
    elements.classLabel.disabled = true;
    elements.modeHint.textContent =
      "无条件模式：标签 0–9 不会送入网络，也不会创建 class_label ONNX 输入。";
  }

  elements.modelKind.disabled = generationInFlight;
  elements.steps.disabled = generationInFlight;
  elements.alignmentMode.disabled = generationInFlight;
  elements.seed.disabled = generationInFlight || alignment;
  elements.clearButton.disabled = generationInFlight;
  elements.generateButton.disabled =
    generationInFlight || gpuProbe?.ok !== true;

  if (alignment) {
    elements.seedEcho.textContent =
      "当前初始噪声：固定 fixture 字节；上方 seed 输入被忽略" +
      (fixtureSeed === null ? "。" : `（fixture seed=${fixtureSeed}）。`);
  } else if (seed === null) {
    elements.seedEcho.textContent =
      "当前 seed 无效：必须输入安全整数。";
  } else {
    elements.seedEcho.textContent =
      `当前 seed：${seed}（JavaScript PRNG；不等同于 torch.manual_seed）。`;
  }
  elements.requestedSummary.textContent = requestSummary();
}

function drawCanvasPlaceholder(message) {
  const canvas = elements.sampleCanvas;
  canvas.width = 256;
  canvas.height = 256;
  const context = canvas.getContext("2d");
  if (!context) {
    return;
  }
  context.fillStyle = "#101616";
  context.fillRect(0, 0, canvas.width, canvas.height);
  context.fillStyle = "#9db0ac";
  context.font = "600 14px system-ui, sans-serif";
  context.textAlign = "center";
  context.textBaseline = "middle";
  context.fillText(message, 128, 128);
  canvas.style.imageRendering = "pixelated";
  canvas.dataset.generated = "false";
}

function clearResultPresentation(description = "尚未生成图片。Canvas 只显示真实模型输出。") {
  lastResult = null;
  drawCanvasPlaceholder("等待生成");
  elements.canvasDescription.textContent = description;
  elements.canvasTime.textContent = "—";
  elements.generationTime.textContent = "—";
  elements.sampleTime.textContent = "—";
  elements.transitionCount.textContent = "—";
  elements.runKind.textContent = "—";
  elements.alignmentError.textContent = "—";
  setProgress(0, "0% · 0/0");
}

function refreshSelectedModelPresentation() {
  const modelKind = elements.modelKind.value;
  const state = modelStates[modelKind];
  elements.loadedModel.textContent = state.loaded
    ? `${modelKind} · ${(state.loaded.modelBytes / 1024 / 1024).toFixed(2)} MiB`
    : `${modelKind} · 尚未加载`;
  elements.loadTime.textContent = state.loaded
    ? `${formatMs(state.loaded.loadMs)}（fetch + WebGPU init）`
    : "—";
  elements.firstRunTime.textContent = formatMs(state.firstRunMs);
  elements.warmRunTime.textContent = formatMs(state.warmRunMs);

  if (state.loaded) {
    const cpuAssisted =
      state.loaded.providerEvidence.cpuAssistedNodeTypes ?? [];
    elements.providerStatus.textContent = cpuAssisted.length
      ? `WebGPU EP 已启用 · CPU 辅助: ${cpuAssisted.join(", ")}`
      : "WebGPU EP 已启用";
    elements.providerDetails.textContent = JSON.stringify(
      {
        stage: "WebGPU session loaded",
        modelKind,
        modelSha256: state.loaded.modelSha256,
        loadMs: state.loaded.loadMs,
        fetchElapsedMs: state.loaded.fetchElapsedMs,
        sessionInitMs: state.loaded.sessionInitMs,
        inputNames: state.loaded.inputNames,
        outputNames: state.loaded.outputNames,
        providerEvidence: state.loaded.providerEvidence,
      },
      null,
      2,
    );
  } else if (gpuProbe?.ok) {
    elements.providerStatus.textContent = "WebGPU 可用 / session 尚未创建";
    elements.providerDetails.textContent = JSON.stringify(
      {
        stage: "browser WebGPU capability probe",
        code: gpuProbe.code,
        adapterInfo: gpuProbe.adapterInfo,
        sessionCreated: false,
      },
      null,
      2,
    );
  } else {
    elements.providerStatus.textContent = "WebGPU 不可用";
    elements.providerDetails.textContent = gpuProbe
      ? JSON.stringify(
          {
            stage: "browser WebGPU capability probe",
            code: gpuProbe.code,
            message: gpuProbe.message,
            action: gpuProbe.action,
          },
          null,
          2,
        )
      : "";
  }
}

function resetForConfigurationChange() {
  clearResultPresentation("配置已改变，尚未生成新的真实样本。");
  refreshSelectedModelPresentation();
}

async function initializeEnvironment() {
  clearError();
  updateControlState();
  drawCanvasPlaceholder("等待生成");
  setStatus("正在检测浏览器 WebGPU 能力…");
  try {
    gpuProbe = await detectWebGpuSupport();
  } catch (error) {
    gpuProbe = {
      ok: false,
      code: "webgpu-probe-failed",
      title: "WebGPU capability detection failed",
      message: error?.message ?? String(error),
      action: "Update the browser and GPU driver, then reload the page.",
      details: {},
    };
  }

  if (!gpuProbe.ok) {
    const error = new WebGpuAppError({
      code: gpuProbe.code,
      title: gpuProbe.title,
      message: gpuProbe.message,
      action: gpuProbe.action,
      details: gpuProbe.details,
    });
    showError(error);
    updateControlState();
    refreshSelectedModelPresentation();
    return;
  }

  const info = gpuProbe.adapterInfo?.info;
  const adapterDescription = info?.description || info?.vendor || "detected";
  setStatus(
    `WebGPU 可用（${adapterDescription}）。模型尚未加载，点击“生成样本”开始。`,
  );
  updateControlState();
  refreshSelectedModelPresentation();
}

async function ensureSchedule() {
  if (!schedule) {
    schedule = await fetchSchedule(
      new URL("models/schedule.json", baseUrl),
    );
  }
  return schedule;
}

async function getOrLoadModel(modelKind) {
  const state = modelStates[modelKind];
  if (state.loaded) {
    return { loaded: state.loaded, cached: true };
  }

  state.status = "checking-webgpu";
  state.error = null;
  updateModelStateBadges();
  refreshSelectedModelPresentation();
  setStatus(`正在为 ${modelKind} 检测 WebGPU 并准备 session…`);

  try {
    const loaded = await loadWebGpuModel({
      modelKind,
      assetsBaseUrl: baseUrl,
      ort,
      onStage: (event) => {
        if (
          event.stage === "downloading" ||
          event.stage === "initializing-webgpu" ||
          event.stage === "loaded"
        ) {
          state.status = event.stage;
          if (event.stage === "downloading") {
            setStatus(
              `正在下载 ${modelKind}.onnx；下载阶段不显示伪造百分比。`,
            );
          } else if (event.stage === "initializing-webgpu") {
            setStatus(`正在初始化 ${modelKind} 的 WebGPU session…`);
          } else {
            setStatus(`${modelKind} WebGPU session 已加载。`);
          }
          updateModelStateBadges();
          refreshSelectedModelPresentation();
        }
      },
    });
    state.loaded = loaded;
    state.status = "loaded";
    state.error = null;
    updateModelStateBadges();
    refreshSelectedModelPresentation();
    return { loaded, cached: false };
  } catch (error) {
    state.loaded = null;
    state.status = "error";
    state.error = error;
    updateModelStateBadges();
    refreshSelectedModelPresentation();
    throw error;
  }
}

function maxAbsDifference(left, right) {
  let max = 0;
  for (let index = 0; index < left.length; index += 1) {
    max = Math.max(max, Math.abs(left[index] - right[index]));
  }
  return max;
}

async function generate() {
  if (generationInFlight) {
    return;
  }
  generationInFlight = true;
  clearError();
  clearResultPresentation("正在生成；完成后这里会显示真实模型输出。");
  updateControlState();
  elements.workspace.setAttribute("aria-busy", "true");

  try {
    const modelKind = elements.modelKind.value;
    const conditional = modelKind === "conditional";
    const alignmentMode = elements.alignmentMode.checked;
    const steps = Number(elements.steps.value);
    const label = conditional ? Number(elements.classLabel.value) : null;
    const seed = alignmentMode ? null : parseSeed();
    if (!alignmentMode && seed === null) {
      throw new Error("seed 必须是安全整数。");
    }
    if (alignmentMode && conditional && label !== 7) {
      throw new Error(
        "当前固定条件 fixture 对应 label=7；请选择 7 或取消对齐模式。",
      );
    }

    const { loaded, cached } = await getOrLoadModel(modelKind);
    const parsedSchedule = await ensureSchedule();
    const timesteps = parsedSchedule.getTimesteps(steps);
    const transitions = timesteps.length - 1;
    setProgress(0, `0% · 0/${transitions}`);

    let fixture = null;
    let initialNoise;
    let initialNoiseMs = 0;
    if (alignmentMode) {
      setStatus("正在读取固定对齐 fixture 原始字节…");
      fixture = await loadAlignmentFixture({
        manifestUrl: new URL("fixtures/manifest.json", baseUrl).href,
        modelKind,
        steps,
      });
      fixtureSeed = fixture.manifest.seed;
      initialNoise = fixture.initialNoise;
    } else {
      const noiseStarted = performance.now();
      initialNoise = generateGaussianNoise(seed, 1024);
      initialNoiseMs = performance.now() - noiseStarted;
    }

    const state = modelStates[modelKind];
    const runKind =
      state.generationCount === 0 ? "first-run" : "warm-run";
    setStatus(
      `正在运行 ${steps} 个时间点的 DDIM（${runKind}，` +
        `${transitions} 次 transition）…`,
    );

    const sampling = await sampleWithWebGpuModel({
      ort,
      loadedModel: loaded,
      schedule: parsedSchedule,
      initialNoise,
      numSteps: steps,
      classLabel: label,
      onProgress: (event) => {
        setProgress(
          event.percent,
          `${event.percent.toFixed(0)}% · ` +
            `${event.completed}/${event.total}` +
            (event.nextTimestep === null
              ? ""
              : ` · ${event.timestep}→${event.nextTimestep}`),
        );
      },
    });

    const generationMs = initialNoiseMs + sampling.elapsedMs;
    state.generationCount += 1;
    if (runKind === "first-run") {
      state.firstRunMs = generationMs;
    } else {
      state.warmRunMs = generationMs;
    }

    const drawStarted = performance.now();
    const rendered = drawTensorToCanvas(
      elements.sampleCanvas,
      sampling.tensor,
      { displaySize: 256 },
    );
    const canvasDrawMs = performance.now() - drawStarted;
    elements.sampleCanvas.dataset.generated = "true";

    lastResult = {
      ...sampling,
      rawTensor: rendered.rawTensor,
      runKind,
      generationMs,
      initialNoiseMs,
      canvasDrawMs,
      requested: {
        modelKind,
        label,
        steps,
        seed: alignmentMode ? fixture.manifest.seed : seed,
        alignmentMode,
      },
      providerEvidence: loaded.providerEvidence,
    };

    let alignmentMessage = "—";
    if (fixture?.fullDdim) {
      const error = maxAbsDifference(
        rendered.rawTensor,
        fixture.fullDdim.finalTensor,
      );
      alignmentMessage = `max|Δ| = ${error.toExponential(4)}`;
    }

    elements.requestedSummary.textContent = requestSummary();
    elements.loadedModel.textContent =
      `${modelKind} · ${(loaded.modelBytes / 1024 / 1024).toFixed(2)} MiB`;
    elements.loadTime.textContent =
      `${formatMs(loaded.loadMs)}（fetch + WebGPU init）` +
      (cached ? " · 复用缓存" : "");
    elements.runKind.textContent =
      runKind === "first-run"
        ? "first-run（含首次推理/shader 编译）"
        : "warm-run（复用已编译 session）";
    elements.firstRunTime.textContent = formatMs(state.firstRunMs);
    elements.warmRunTime.textContent = formatMs(state.warmRunMs);
    elements.generationTime.textContent =
      `${formatMs(generationMs)}（初始噪声 ${formatMs(initialNoiseMs)}）`;
    elements.sampleTime.textContent = formatMs(sampling.elapsedMs);
    elements.canvasTime.textContent = formatMs(canvasDrawMs);
    elements.transitionCount.textContent =
      `${sampling.transitions}（${steps} 个时间点）`;
    elements.providerStatus.textContent =
      sampling.providerEvidence.verified
        ? sampling.providerEvidence.cpuAssistedNodeTypes?.length
          ? `WebGPU EP 已启用 · CPU 辅助: ` +
            sampling.providerEvidence.cpuAssistedNodeTypes.join(", ")
          : "WebGPU EP 已启用"
        : "unverified";
    elements.alignmentError.textContent = alignmentMessage;
    elements.canvasDescription.textContent =
      `模型：${modelKind}；label：${label ?? "未输入网络"}；` +
      `DDIM 时间点：${steps}；seed：` +
      `${alignmentMode ? fixture.manifest.seed : seed}；` +
      `运行类型：${runKind}；像素范围 clamp 到 [-1,1]，最近邻放大到 256×256。`;
    elements.providerDetails.textContent = JSON.stringify(
      {
        modelKind,
        modelSha256: loaded.modelSha256,
        cacheReused: cached,
        loadMs: loaded.loadMs,
        fetchElapsedMs: loaded.fetchElapsedMs,
        sessionInitMs: loaded.sessionInitMs,
        runKind,
        generationMs,
        initialNoiseMs,
        samplingMs: sampling.elapsedMs,
        canvasDrawMs,
        inputNames: loaded.inputNames,
        outputNames: loaded.outputNames,
        requested: lastResult.requested,
        providerEvidence: loaded.providerEvidence,
      },
      null,
      2,
    );
    setStatus(
      `完成：${steps} 个时间点、${transitions} 次 transition，` +
        `${runKind} 耗时 ${generationMs.toFixed(1)} ms；Canvas 绘制 ` +
        `${canvasDrawMs.toFixed(1)} ms。`,
      "success",
    );
  } catch (error) {
    clearResultPresentation("生成未完成，页面不保留旧的替代结果。");
    drawCanvasPlaceholder("生成失败");
    elements.providerStatus.textContent = "失败 / 未生成";
    showError(error);
    console.error(error);
  } finally {
    generationInFlight = false;
    elements.workspace.setAttribute("aria-busy", "false");
    updateControlState();
    updateModelStateBadges();
  }
}

function resetPageState() {
  if (generationInFlight) {
    return;
  }
  clearError();
  clearResultPresentation();
  setStatus(
    gpuProbe?.ok
      ? "状态已清空。已加载 session 仍保留在页面缓存中。"
      : "WebGPU 不可用；未生成任何样本。",
    gpuProbe?.ok ? "idle" : "error",
  );
  refreshSelectedModelPresentation();
}

for (const element of [
  elements.modelKind,
  elements.classLabel,
  elements.steps,
  elements.seed,
  elements.alignmentMode,
]) {
  element.addEventListener("change", () => {
    updateControlState();
    resetForConfigurationChange();
  });
  element.addEventListener("input", updateControlState);
}
elements.generateButton.addEventListener("click", generate);
elements.clearButton.addEventListener("click", resetPageState);

updateModelStateBadges();
updateControlState();
refreshSelectedModelPresentation();
initializeEnvironment();

// Keeps the raw float32 sample and timing evidence available for local checks.
Object.defineProperty(window, "__miniDdpmLastResult", {
  get: () => lastResult,
});
