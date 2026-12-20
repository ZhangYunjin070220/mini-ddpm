#!/usr/bin/env node
/**
 * Verify the deployed GitHub Pages application in a real Chrome WebGPU browser.
 *
 * The script records:
 * - HTTPS HTTP status and direct asset/MIME checks;
 * - unconditional DDIM at 10/20/50/200 steps and fixed-seed repeatability;
 * - conditional generation for every label 0-9 and all four step settings;
 * - unconditional/conditional alignment fixture loading;
 * - model status, progress, Canvas, and timing presentation;
 * - page reload behavior;
 * - Network evidence that all inference assets are same-origin GET requests;
 * - the no-WebGPU warning path using a browser context where navigator.gpu is absent.
 */

import { spawn } from "node:child_process";
import {
  existsSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { mkdir } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const PROJECT_ROOT = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "..",
);
const OUTPUT_DIR = path.join(
  PROJECT_ROOT,
  "artifacts",
  "deployment",
  "github_pages_online",
);
const REPORT_PATH = path.join(OUTPUT_DIR, "online_verification.json");

function parseArgs(argv) {
  const result = {
    url: process.env.PAGES_URL || "",
    commitSha: process.env.GITHUB_COMMIT_SHA || "",
    workflowRunUrl: process.env.GITHUB_WORKFLOW_RUN_URL || "",
  };
  for (let index = 0; index < argv.length; index += 1) {
    const value = argv[index];
    if (value === "--url") result.url = argv[++index] ?? "";
    else if (value === "--commit-sha") result.commitSha = argv[++index] ?? "";
    else if (value === "--workflow-run-url") {
      result.workflowRunUrl = argv[++index] ?? "";
    } else {
      throw new Error(`unknown argument: ${value}`);
    }
  }
  if (!result.url) {
    throw new Error(
      "pass --url https://<user>.github.io/mini-ddpm/ or set PAGES_URL",
    );
  }
  return result;
}

function assert(condition, message) {
  if (!condition) {
    throw new Error(`Live Pages verification failed: ${message}`);
  }
}

function findChromeExecutable() {
  const candidates = [
    process.env.CHROME_PATH,
    "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
    "C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe",
    "C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe",
    "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe",
  ].filter(Boolean);
  const found = candidates.find((candidate) => existsSync(candidate));
  assert(found, `no Chrome/Edge executable found: ${candidates.join(", ")}`);
  return found;
}

async function waitUntil(description, check, timeoutMs = 60000, intervalMs = 200) {
  const started = Date.now();
  let lastError = null;
  while (Date.now() - started < timeoutMs) {
    try {
      const value = await check();
      if (value) return value;
    } catch (error) {
      lastError = error;
    }
    await new Promise((resolve) => setTimeout(resolve, intervalMs));
  }
  throw new Error(
    `Timed out waiting for ${description}` +
      (lastError ? `: ${lastError.message}` : ""),
  );
}

class CdpSession {
  constructor(webSocketUrl) {
    this.webSocketUrl = webSocketUrl;
    this.nextId = 1;
    this.pending = new Map();
    this.events = [];
    this.socket = null;
  }

  async connect() {
    assert(typeof WebSocket === "function", "Node.js WebSocket is unavailable");
    this.socket = new WebSocket(this.webSocketUrl);
    await new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error("CDP connection timeout")), 15000);
      this.socket.addEventListener(
        "open",
        () => {
          clearTimeout(timer);
          resolve();
        },
        { once: true },
      );
      this.socket.addEventListener(
        "error",
        () => {
          clearTimeout(timer);
          reject(new Error("CDP WebSocket failed"));
        },
        { once: true },
      );
    });
    this.socket.addEventListener("message", (event) => {
      const message = JSON.parse(String(event.data));
      if (message.id) {
        const pending = this.pending.get(message.id);
        if (!pending) return;
        this.pending.delete(message.id);
        if (message.error) {
          pending.reject(new Error(message.error.message ?? "CDP command failed"));
        } else {
          pending.resolve(message.result ?? {});
        }
        return;
      }
      this.events.push(message);
    });
    this.socket.addEventListener("close", (event) => {
      for (const pending of this.pending.values()) {
        pending.reject(
          new Error(
            `CDP closed (code=${event.code ?? "?"}, ` +
              `reason=${event.reason || "<none>"}) during ${pending.method}`,
          ),
        );
      }
      this.pending.clear();
    });
    this.socket.addEventListener("error", () => {
      for (const pending of this.pending.values()) {
        pending.reject(new Error(`CDP errored during ${pending.method}`));
      }
      this.pending.clear();
    });
  }

  send(method, params = {}) {
    const id = this.nextId;
    this.nextId += 1;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { method, resolve, reject });
      this.socket.send(JSON.stringify({ id, method, params }));
    });
  }

  async evaluate(expression) {
    const response = await this.send("Runtime.evaluate", {
      expression,
      awaitPromise: true,
      returnByValue: true,
      userGesture: true,
      timeout: 300000,
    });
    if (response.exceptionDetails) {
      throw new Error(
        response.exceptionDetails.exception?.description ??
          response.exceptionDetails.text ??
          "browser evaluation failed",
      );
    }
    return response.result?.value;
  }

  close() {
    this.socket?.close();
  }
}

function launchProcess(command, args, options = {}) {
  const child = spawn(command, args, { stdio: ["ignore", "pipe", "pipe"], ...options });
  child.stdoutText = "";
  child.stderrText = "";
  child.stdout.on("data", (chunk) => (child.stdoutText += chunk.toString()));
  child.stderr.on("data", (chunk) => (child.stderrText += chunk.toString()));
  return child;
}

async function stopProcess(child, { tree = false } = {}) {
  if (!child || child.exitCode !== null) return;
  if (tree && process.platform === "win32") {
    spawn("taskkill", ["/pid", String(child.pid), "/t", "/f"], {
      stdio: "ignore",
      windowsHide: true,
    });
  }
  child.kill();
  await Promise.race([
    new Promise((resolve) => child.once("exit", resolve)),
    new Promise((resolve) => setTimeout(resolve, 3000)),
  ]);
  if (child.exitCode === null) child.kill("SIGKILL");
}

async function removeProfileDirectory(directory) {
  if (!directory) return;
  for (let attempt = 0; attempt < 8; attempt += 1) {
    try {
      rmSync(directory, { recursive: true, force: true, maxRetries: 3 });
      return;
    } catch {
      await new Promise((resolve) => setTimeout(resolve, 300));
    }
  }
}

async function launchChrome(chromePath) {
  const profileDir = mkdtempSync(path.join(os.tmpdir(), "mini-ddpm-live-"));
  const child = launchProcess(chromePath, [
    "--headless=new",
    "--enable-unsafe-webgpu",
    "--ignore-gpu-blocklist",
    "--remote-allow-origins=*",
    "--remote-debugging-port=0",
    `--user-data-dir=${profileDir}`,
    "--no-first-run",
    "--no-default-browser-check",
    "--disable-background-networking",
    "--disable-component-update",
    "--disable-sync",
    "--disable-extensions",
    "about:blank",
  ]);
  const activePortPath = path.join(profileDir, "DevToolsActivePort");
  const portText = await waitUntil(
    "Chrome DevToolsActivePort",
    () => {
      assert(child.exitCode === null, `Chrome exited early:\n${child.stderrText}`);
      return existsSync(activePortPath) ? readFileSync(activePortPath, "utf8") : null;
    },
    30000,
    150,
  );
  const debugPort = Number(portText.split(/\r?\n/)[0]);
  const version = await waitUntil(
    "Chrome /json/version",
    async () => {
      assert(child.exitCode === null, `Chrome exited early:\n${child.stderrText}`);
      const response = await fetch(`http://127.0.0.1:${debugPort}/json/version`);
      return response.ok ? response.json() : null;
    },
    15000,
    150,
  );
  return { child, debugPort, profileDir, version };
}

async function connectNewPage(debugPort, { initScript = null } = {}) {
  const response = await fetch(
    `http://127.0.0.1:${debugPort}/json/new?about%3Ablank`,
    { method: "PUT" },
  );
  assert(response.ok, `could not create CDP page: HTTP ${response.status}`);
  const target = await response.json();
  const session = new CdpSession(target.webSocketDebuggerUrl);
  await session.connect();
  await session.send("Runtime.enable");
  await session.send("Page.enable");
  await session.send("Network.enable");
  await session.send("Emulation.setDeviceMetricsOverride", {
    width: 1280,
    height: 1100,
    deviceScaleFactor: 1,
    mobile: false,
  });
  if (initScript) {
    await session.send("Page.addScriptToEvaluateOnNewDocument", {
      source: initScript,
    });
  }
  return { session, targetId: target.id };
}

function captureScreenshot(session) {
  return session.send("Page.captureScreenshot", {
    format: "png",
    captureBeyondViewport: false,
  });
}

async function waitForMainReady(session) {
  await waitUntil(
    "GitHub Pages WebGPU UI",
    () =>
      session.evaluate(
        `document.readyState === "complete" && ` +
          `document.querySelector("#status")?.textContent.includes("WebGPU 可用")`,
      ),
    60000,
    250,
  );
}

async function openMainPage(session, url) {
  session.events.length = 0;
  await session.send("Page.navigate", { url });
  await waitForMainReady(session);
  await session.evaluate(`(() => {
    window.__verifyProgress = [];
    const progress = document.querySelector("#progressText");
    if (progress) {
      new MutationObserver(() => {
        window.__verifyProgress.push(progress.textContent);
      }).observe(progress, { childList: true, subtree: true, characterData: true });
    }
    return true;
  })()`);
}

function resultReadbackExpression(expected) {
  return `(() => {
    const expected = ${JSON.stringify(expected)};
    const errorBox = document.querySelector("#errorBox");
    if (!errorBox.hidden) return { error: errorBox.textContent };
    const result = window.__miniDdpmLastResult;
    const canvas = document.querySelector("#sampleCanvas");
    if (!result || canvas?.dataset.generated !== "true") return null;
    const requested = result.requested;
    if (
      requested.modelKind !== expected.modelKind ||
      requested.label !== expected.label ||
      requested.steps !== expected.steps ||
      requested.alignmentMode !== expected.alignmentMode
    ) return null;
    const providerDetails = JSON.parse(
      document.querySelector("#providerDetails").textContent
    );
    const tensor = Array.from(result.rawTensor);
    return {
      requested,
      runKind: result.runKind,
      generationMs: result.generationMs,
      samplingMs: result.elapsedMs,
      canvasDrawMs: result.canvasDrawMs,
      providerEvidence: result.providerEvidence,
      transitionCount: result.transitions,
      finite: tensor.every(Number.isFinite),
      min: Math.min(...tensor),
      max: Math.max(...tensor),
      tensor,
      canvas: {
        width: canvas.width,
        height: canvas.height,
        generated: canvas.dataset.generated
      },
      progressText: document.querySelector("#progressText").textContent,
      progressHistory: Array.isArray(window.__verifyProgress)
        ? window.__verifyProgress.slice()
        : [],
      status: document.querySelector("#status").textContent,
      statusState: document.querySelector("#status").dataset.state,
      modelStates: {
        unconditional: document.querySelector("#unconditionalModelState").textContent,
        conditional: document.querySelector("#conditionalModelState").textContent
      },
      metrics: {
        loadedModel: document.querySelector("#loadedModel").textContent,
        loadTime: document.querySelector("#loadTime").textContent,
        firstRunTime: document.querySelector("#firstRunTime").textContent,
        warmRunTime: document.querySelector("#warmRunTime").textContent,
        generationTime: document.querySelector("#generationTime").textContent,
        sampleTime: document.querySelector("#sampleTime").textContent,
        canvasTime: document.querySelector("#canvasTime").textContent,
        transitionCount: document.querySelector("#transitionCount").textContent,
        providerStatus: document.querySelector("#providerStatus").textContent,
        alignmentError: document.querySelector("#alignmentError").textContent
      },
      providerDetails
    };
  })()`;
}

async function runGeneration(session, {
  modelKind,
  label = null,
  steps,
  seed = 20261117,
  alignmentMode = false,
}) {
  const expected = { modelKind, label, steps, alignmentMode };
  await session.evaluate(`(() => {
    const setValue = (selector, value) => {
      const element = document.querySelector(selector);
      element.value = String(value);
      element.dispatchEvent(new Event("change", { bubbles: true }));
    };
    const alignment = document.querySelector("#alignmentMode");
    alignment.checked = ${alignmentMode ? "true" : "false"};
    alignment.dispatchEvent(new Event("change", { bubbles: true }));
    setValue("#modelKind", ${JSON.stringify(modelKind)});
    setValue("#steps", ${JSON.stringify(String(steps))});
    setValue("#seed", ${JSON.stringify(String(seed))});
    if (${modelKind === "conditional"}) {
      setValue("#classLabel", ${JSON.stringify(String(label))});
    }
    document.querySelector("#generateButton").click();
    return true;
  })()`);
  const result = await waitUntil(
    `${modelKind} label=${label} steps=${steps}`,
    () => session.evaluate(resultReadbackExpression(expected)),
    120000,
    200,
  );
  assert(!result.error, result.error);
  assert(result.finite, `${modelKind} output contains non-finite values`);
  assert(result.transitionCount === steps - 1, "transition count mismatch");
  assert(result.canvas.generated === "true", "Canvas was not marked generated");
  assert(
    result.progressText.startsWith("100%") &&
      result.progressText.includes(`${steps - 1}/${steps - 1}`),
    `progress display mismatch: ${result.progressText}`,
  );
  assert(result.statusState === "success", `status state is ${result.statusState}`);
  assert(result.providerEvidence.verified, "WebGPU provider was not verified");
  return result;
}

function compactRunResult(result, includeTensor = false) {
  const copy = { ...result };
  delete copy.tensor;
  if (includeTensor) copy.tensor = result.tensor;
  return copy;
}

function compareFloat32Arrays(left, right) {
  assert(left.length === right.length, "float32 array lengths differ");
  let differingElements = 0;
  let maxAbsDifference = 0;
  for (let index = 0; index < left.length; index += 1) {
    if (!Object.is(Math.fround(left[index]), Math.fround(right[index]))) {
      differingElements += 1;
    }
    maxAbsDifference = Math.max(
      maxAbsDifference,
      Math.abs(left[index] - right[index]),
    );
  }
  return {
    identical: differingElements === 0,
    differing_elements: differingElements,
    max_abs_difference: maxAbsDifference,
  };
}

function headersToObject(headers) {
  return Object.fromEntries(
    Object.entries(headers ?? {}).map(([key, value]) => [key.toLowerCase(), String(value)]),
  );
}

async function directHttpsChecks(siteUrl) {
  const rootResponse = await fetch(siteUrl, { redirect: "follow" });
  assert(rootResponse.status === 200, `site root returned ${rootResponse.status}`);
  const html = await rootResponse.text();
  const references = [...html.matchAll(/\b(?:src|href)="([^"]+)"/g)]
    .map((match) => match[1])
    .filter((value) => !value.startsWith("data:") && !value.startsWith("#"));
  const base = new URL(siteUrl);
  const assets = references.map((reference) => new URL(reference, base).href);
  const paths = [
    "",
    "models/unconditional.onnx",
    "models/conditional.onnx",
    "models/model_metadata.json",
    "models/schedule.json",
    "ort/ort-wasm-simd-threaded.asyncify.mjs",
    "ort/ort-wasm-simd-threaded.asyncify.wasm",
    "fixtures/manifest.json",
    "fixtures/alignment_initial_noise.bin",
    "fixtures/unconditional_alignment.bin",
    "fixtures/conditional_label7_alignment.bin",
  ].map((relative) => new URL(relative, siteUrl).href);
  const checks = {};
  for (const url of [...new Set([...paths, ...assets])]) {
    const response = await fetch(url, { method: "HEAD", redirect: "follow" });
    checks[new URL(url).pathname] = {
      url,
      status: response.status,
      content_type: response.headers.get("content-type"),
      content_length: Number(response.headers.get("content-length")),
      cache_control: response.headers.get("cache-control"),
      age: response.headers.get("age"),
      server: response.headers.get("server"),
      x_cache: response.headers.get("x-cache"),
    };
    assert(response.status === 200, `${url} returned HTTP ${response.status}`);
  }
  assert(
    assets.every((asset) => asset.startsWith(siteUrl)),
    "built HTML references leave the /mini-ddpm/ base",
  );
  return {
    root_status: rootResponse.status,
    final_url: rootResponse.url,
    https: new URL(rootResponse.url).protocol === "https:",
    html_references: references,
    checks,
  };
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const siteUrl = args.url.endsWith("/") ? args.url : `${args.url}/`;
  assert(new URL(siteUrl).protocol === "https:", "deployment URL must use HTTPS");
  await mkdir(OUTPUT_DIR, { recursive: true });

  const httpChecks = await directHttpsChecks(siteUrl);
  const chromePath = findChromeExecutable();
  const launched = await launchChrome(chromePath);
  let mainSession = null;
  let noGpuSession = null;
  let profileDir = launched.profileDir;

  try {
    const mainPage = await connectNewPage(launched.debugPort);
    mainSession = mainPage.session;
    await openMainPage(mainSession, siteUrl);
    const initial = await mainSession.evaluate(`({
      status: document.querySelector("#status").textContent,
      providerStatus: document.querySelector("#providerStatus").textContent,
      generateDisabled: document.querySelector("#generateButton").disabled,
      unconditionalState: document.querySelector("#unconditionalModelState").textContent,
      conditionalState: document.querySelector("#conditionalModelState").textContent
    })`);
    assert(!initial.generateDisabled, "generate button is disabled before loading");

    const unconditionalSteps = {};
    for (const steps of [10, 20, 50, 200]) {
      unconditionalSteps[String(steps)] = compactRunResult(
        await runGeneration(mainSession, {
          modelKind: "unconditional",
          steps,
          seed: 20261117,
        }),
      );
    }
    assert(
      unconditionalSteps["10"].progressHistory.length >= 10,
      "unconditional progress did not update during transitions",
    );
    assert(
      unconditionalSteps["10"].modelStates.unconditional.includes("已加载"),
      "unconditional model status did not become loaded",
    );
    const uncondScreenshot = await captureScreenshot(mainSession);
    writeFileSync(
      path.join(OUTPUT_DIR, "online_webgpu_unconditional.png"),
      Buffer.from(uncondScreenshot.data, "base64"),
    );

    const seedRepeatA = await runGeneration(mainSession, {
      modelKind: "unconditional",
      steps: 10,
      seed: 20261117,
    });
    const seedRepeatB = await runGeneration(mainSession, {
      modelKind: "unconditional",
      steps: 10,
      seed: 20261117,
    });
    const seedComparison = compareFloat32Arrays(
      seedRepeatA.tensor,
      seedRepeatB.tensor,
    );
    assert(seedComparison.identical, "same fixed seed was not reproducible");

    const conditionalLabels = {};
    for (let label = 0; label <= 9; label += 1) {
      conditionalLabels[String(label)] = compactRunResult(
        await runGeneration(mainSession, {
          modelKind: "conditional",
          label,
          steps: 10,
          seed: 20261117,
        }),
      );
    }
    assert(
      conditionalLabels["0"].modelStates.conditional.includes("已加载"),
      "conditional model status did not become loaded",
    );

    const conditionalSteps = {};
    for (const steps of [20, 50, 200]) {
      conditionalSteps[String(steps)] = compactRunResult(
        await runGeneration(mainSession, {
          modelKind: "conditional",
          label: 7,
          steps,
          seed: 20261117,
        }),
      );
    }
    const condScreenshot = await captureScreenshot(mainSession);
    writeFileSync(
      path.join(OUTPUT_DIR, "online_webgpu_conditional.png"),
      Buffer.from(condScreenshot.data, "base64"),
    );

    const alignmentUnconditional = compactRunResult(
      await runGeneration(mainSession, {
        modelKind: "unconditional",
        steps: 10,
        seed: 20261117,
        alignmentMode: true,
      }),
    );
    const alignmentConditional = compactRunResult(
      await runGeneration(mainSession, {
        modelKind: "conditional",
        label: 7,
        steps: 10,
        seed: 20261117,
        alignmentMode: true,
      }),
    );
    assert(
      alignmentConditional.metrics.alignmentError.includes("max|Δ|"),
      "conditional alignment error was not displayed",
    );
    await mainSession.evaluate(`window.scrollTo(0, 0)`);

    await mainSession.send("Emulation.setDeviceMetricsOverride", {
      width: 390,
      height: 844,
      deviceScaleFactor: 1,
      mobile: true,
    });
    const mobileLayout = await mainSession.evaluate(`({
      innerWidth: window.innerWidth,
      scrollWidth: document.documentElement.scrollWidth,
      controlsVisible: Boolean(document.querySelector("#generateButton")?.getClientRects().length),
      canvasWidth: document.querySelector("#sampleCanvas")?.width,
      canvasHeight: document.querySelector("#sampleCanvas")?.height
    })`);
    assert(
      mobileLayout.scrollWidth <= mobileLayout.innerWidth + 1,
      `mobile horizontal overflow: ${JSON.stringify(mobileLayout)}`,
    );
    const mobileScreenshot = await captureScreenshot(mainSession);
    writeFileSync(
      path.join(OUTPUT_DIR, "online_mobile_layout.png"),
      Buffer.from(mobileScreenshot.data, "base64"),
    );
    await mainSession.send("Emulation.setDeviceMetricsOverride", {
      width: 1280,
      height: 1100,
      deviceScaleFactor: 1,
      mobile: false,
    });

    const eventsBeforeReload = mainSession.events.length;
    const requestsBeforeReload = mainSession.events
      .filter((event) => event.method === "Network.requestWillBeSent")
      .map((event) => event.params.request);
    const responsesBeforeReload = mainSession.events
      .filter((event) => event.method === "Network.responseReceived")
      .map((event) => event.params.response);
    const failedBeforeReload = mainSession.events.filter(
      (event) => event.method === "Network.loadingFailed",
    );
    const pageErrorsBeforeReload = mainSession.events.filter(
      (event) => event.method === "Runtime.exceptionThrown",
    );
    assert(failedBeforeReload.length === 0, "network failures occurred");
    assert(pageErrorsBeforeReload.length === 0, "page exceptions occurred");

    await mainSession.send("Page.reload", { ignoreCache: false });
    await waitForMainReady(mainSession);
    const refreshGeneration = compactRunResult(
      await runGeneration(mainSession, {
        modelKind: "unconditional",
        steps: 10,
        seed: 20261117,
      }),
    );

    const noGpuPage = await connectNewPage(launched.debugPort, {
      initScript: `
        Object.defineProperty(Navigator.prototype, "gpu", {
          configurable: true,
          get() { return undefined; }
        });
      `,
    });
    noGpuSession = noGpuPage.session;
    await noGpuSession.send("Emulation.setDeviceMetricsOverride", {
      width: 1280,
      height: 900,
      deviceScaleFactor: 1,
      mobile: false,
    });
    await noGpuSession.send("Page.navigate", { url: siteUrl });
    const noWebGpu = await waitUntil(
      "no-WebGPU warning",
      () =>
        noGpuSession.evaluate(`(() => {
          const error = document.querySelector("#errorBox");
          if (!error || error.hidden) return null;
          return {
            errorVisible: !error.hidden,
            errorText: error.textContent,
            status: document.querySelector("#status").textContent,
            generateDisabled: document.querySelector("#generateButton").disabled,
            canvasGenerated: document.querySelector("#sampleCanvas").dataset.generated,
            canvasDescription: document.querySelector("#canvasDescription").textContent
          };
        })()`),
      60000,
      200,
    );
    assert(
      noWebGpu.errorText.includes("navigator.gpu is unavailable") &&
        noWebGpu.errorText.includes("navigator-gpu-unavailable"),
      `unexpected no-WebGPU text: ${noWebGpu.errorText}`,
    );
    assert(noWebGpu.generateDisabled, "generate button remained enabled without WebGPU");
    assert(noWebGpu.canvasGenerated === "false", "Canvas showed a fake result without WebGPU");
    const noGpuScreenshot = await captureScreenshot(noGpuSession);
    writeFileSync(
      path.join(OUTPUT_DIR, "online_no_webgpu.png"),
      Buffer.from(noGpuScreenshot.data, "base64"),
    );

    const postReloadEvents = mainSession.events.slice(eventsBeforeReload);
    const allRequests = [
      ...requestsBeforeReload,
      ...postReloadEvents
        .filter((event) => event.method === "Network.requestWillBeSent")
        .map((event) => event.params.request),
    ];
    const allResponses = [
      ...responsesBeforeReload,
      ...postReloadEvents
        .filter((event) => event.method === "Network.responseReceived")
        .map((event) => event.params.response),
    ];
    const siteOrigin = new URL(siteUrl).origin;
    const sitePrefix = new URL(siteUrl).pathname;
    const externalResponses = allResponses.filter(
      (response) =>
        new URL(response.url).origin !== siteOrigin ||
        !new URL(response.url).pathname.startsWith(sitePrefix),
    );
    const badStatuses = allResponses.filter(
      (response) => response.status < 200 || response.status >= 400,
    );
    const nonGetRequests = allRequests.filter(
      (request) => request.method !== "GET",
    );
    assert(externalResponses.length === 0, "external runtime dependency detected");
    assert(badStatuses.length === 0, "browser observed a non-success HTTP response");
    assert(nonGetRequests.length === 0, "browser sent a non-GET request");

    const responsePaths = new Set(
      allResponses.map((response) => new URL(response.url).pathname),
    );
    const requiredPaths = [
      "models/model_metadata.json",
      "models/unconditional.onnx",
      "models/conditional.onnx",
      "models/schedule.json",
      "ort/ort-wasm-simd-threaded.asyncify.mjs",
      "ort/ort-wasm-simd-threaded.asyncify.wasm",
      "fixtures/manifest.json",
      "fixtures/alignment_initial_noise.bin",
      "fixtures/unconditional_alignment.bin",
      "fixtures/conditional_label7_alignment.bin",
    ];
    const requiredRequests = Object.fromEntries(
      requiredPaths.map((relative) => [
        relative,
        responsePaths.has(`${sitePrefix}${relative}`),
      ]),
    );
    assert(
      Object.values(requiredRequests).every(Boolean),
      `missing browser request: ${JSON.stringify(requiredRequests)}`,
    );

    const responseSummaries = allResponses.map((response) => ({
      url: response.url,
      status: response.status,
      mime_type: response.mimeType,
      from_disk_cache: Boolean(response.fromDiskCache),
      headers: headersToObject(response.headers),
    }));
    const mimeChecks = {
      javascript: allResponses
        .filter((response) => /\.(?:js|mjs)$/.test(new URL(response.url).pathname))
        .every((response) => response.mimeType.includes("javascript")),
      css: allResponses
        .filter((response) => response.url.endsWith(".css"))
        .every((response) => response.mimeType.includes("css")),
      json: allResponses
        .filter((response) => response.url.endsWith(".json"))
        .every((response) => response.mimeType.includes("json")),
      wasm: allResponses
        .filter((response) => response.url.endsWith(".wasm"))
        .every((response) => response.mimeType === "application/wasm"),
      onnx: allResponses
        .filter((response) => response.url.endsWith(".onnx"))
        .every(
          (response) =>
            response.mimeType === "application/octet-stream" ||
            response.mimeType === "model/onnx",
        ),
    };
    assert(
      Object.values(mimeChecks).every(Boolean),
      `browser MIME checks failed: ${JSON.stringify(mimeChecks)}`,
    );
    const methodCounts = {};
    for (const request of allRequests) {
      methodCounts[request.method] = (methodCounts[request.method] ?? 0) + 1;
    }
    const origins = [...new Set(allResponses.map((response) => new URL(response.url).origin))];

    const payload = {
      schema_version: 1,
      created_at_utc: new Date().toISOString(),
      url: siteUrl,
      commit_sha: args.commitSha || null,
      workflow_run_url: args.workflowRunUrl || null,
      browser: {
        executable: chromePath,
        version: launched.version.Browser,
        user_agent: await mainSession.evaluate("navigator.userAgent"),
        platform: await mainSession.evaluate("navigator.platform"),
        hardware_concurrency: await mainSession.evaluate("navigator.hardwareConcurrency"),
      },
      os: {
        platform: os.platform(),
        release: os.release(),
        architecture: os.arch(),
        cpu_model: os.cpus()?.[0]?.model ?? null,
      },
      direct_https: httpChecks,
      webgpu: {
        initial_status: initial.status,
        provider_status: unconditionalSteps["10"].metrics.providerStatus,
        unconditional_provider: unconditionalSteps["10"].providerEvidence,
        conditional_provider: conditionalLabels["0"].providerEvidence,
        verified: true,
      },
      model_status: {
        after_unconditional: unconditionalSteps["10"].modelStates,
        after_conditional: conditionalLabels["0"].modelStates,
      },
      timings: {
        unconditional: Object.fromEntries(
          Object.entries(unconditionalSteps).map(([steps, value]) => [
            steps,
            {
              run_kind: value.runKind,
              generation_ms: value.generationMs,
              sampling_ms: value.samplingMs,
              canvas_draw_ms: value.canvasDrawMs,
              load_ms: value.providerDetails.loadMs,
              fetch_ms: value.providerDetails.fetchElapsedMs,
              session_init_ms: value.providerDetails.sessionInitMs,
              model_sha256: value.providerDetails.modelSha256,
            },
          ]),
        ),
        conditional: Object.fromEntries(
          [
            ["10", conditionalLabels["0"]],
            ...Object.entries(conditionalSteps),
          ].map(([steps, value]) => [
            steps,
            {
              run_kind: value.runKind,
              generation_ms: value.generationMs,
              sampling_ms: value.samplingMs,
              canvas_draw_ms: value.canvasDrawMs,
              load_ms: value.providerDetails.loadMs,
              fetch_ms: value.providerDetails.fetchElapsedMs,
              session_init_ms: value.providerDetails.sessionInitMs,
              model_sha256: value.providerDetails.modelSha256,
            },
          ]),
        ),
      },
      unconditional_steps: unconditionalSteps,
      fixed_seed_repeat: {
        seed: 20261117,
        steps: 10,
        comparison: seedComparison,
        run_a_ms: seedRepeatA.generationMs,
        run_b_ms: seedRepeatB.generationMs,
      },
      conditional_labels: conditionalLabels,
      conditional_steps: conditionalSteps,
      alignment: {
        unconditional: alignmentUnconditional,
        conditional_label7: alignmentConditional,
      },
      refresh: {
        generation: refreshGeneration,
      },
      mobile_layout: mobileLayout,
      no_webgpu: noWebGpu,
      network: {
        request_count: allRequests.length,
        response_count: allResponses.length,
        method_counts: methodCounts,
        origins,
        external_origin_count: externalResponses.length,
        all_requests_get: nonGetRequests.length === 0,
        all_responses_success: badStatuses.length === 0,
        page_error_count: pageErrorsBeforeReload.length,
        failed_load_count: failedBeforeReload.length,
        mime_checks: mimeChecks,
        required_requests: requiredRequests,
        responses: responseSummaries,
      },
      screenshots: {
        unconditional: "artifacts/deployment/github_pages_online/online_webgpu_unconditional.png",
        conditional: "artifacts/deployment/github_pages_online/online_webgpu_conditional.png",
        mobile: "artifacts/deployment/github_pages_online/online_mobile_layout.png",
        no_webgpu: "artifacts/deployment/github_pages_online/online_no_webgpu.png",
      },
      verification_passed: true,
    };
    writeFileSync(REPORT_PATH, `${JSON.stringify(payload, null, 2)}\n`);
    console.log(`online_url=${siteUrl}`);
    console.log(`report=${REPORT_PATH}`);
    console.log(`commit_sha=${args.commitSha || "<not provided>"}`);
    console.log(`workflow_run=${args.workflowRunUrl || "<not provided>"}`);
    console.log(`unconditional_steps=${Object.keys(unconditionalSteps).join(",")}`);
    console.log(`conditional_labels=${Object.keys(conditionalLabels).join(",")}`);
    console.log(`fixed_seed_identical=${seedComparison.identical}`);
    console.log(`network_requests=${allRequests.length} all_get=${nonGetRequests.length === 0} external=0`);
    console.log(`no_webgpu_warning=True`);
    console.log("live_pages_verification=passed");
  } finally {
    noGpuSession?.close();
    mainSession?.close();
    await stopProcess(launched.child, { tree: true });
    await removeProfileDirectory(profileDir);
  }
}

try {
  await main();
} catch (error) {
  console.error(error?.stack ?? String(error));
  process.exitCode = 1;
}
