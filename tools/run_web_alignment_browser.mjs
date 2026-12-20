#!/usr/bin/env node
/**
Run the cross-runtime alignment fixtures in a real Chrome WebGPU browser.

The script starts Vite and Chrome with remote debugging, drives the local
alignment page over the Chrome DevTools Protocol, and writes both JSON
metadata and raw little-endian float32 tensors.  It never requests a WASM/CPU
execution provider for ONNX Runtime Web; if WebGPU is unavailable the
experiment fails and the missing browser evidence is reported explicitly.
*/

import { spawn } from "node:child_process";
import { createHash } from "node:crypto";
import {
  existsSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { mkdir } from "node:fs/promises";
import { createServer } from "node:net";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const PROJECT_ROOT = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "..",
);
const WEB_DIR = path.join(PROJECT_ROOT, "web");
const EXPERIMENTS_DIR = path.join(PROJECT_ROOT, "experiments");
const RAW_DIR = path.join(
  EXPERIMENTS_DIR,
  "web_alignment_raw",
  "browser_webgpu",
);
const BROWSER_JSON = path.join(
  EXPERIMENTS_DIR,
  "web_alignment_browser.json",
);

const SEED_SAME_A = 20261117;
const SEED_SAME_B = 20261117;
const SEED_OTHER = 20261118;
const SEED_STEPS = 10;
const SEED_MODEL_KIND = "conditional";
const SEED_CLASS_LABEL = 7;
const ALIGNMENT_STEPS = [10, 20, 50, 200];

function sha256Bytes(bytes) {
  return createHash("sha256").update(bytes).digest("hex");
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
  if (!found) {
    throw new Error(
      `No Chrome/Edge executable found. Checked: ${candidates.join(", ")}`,
    );
  }
  return found;
}

async function freePort() {
  return await new Promise((resolve, reject) => {
    const server = createServer();
    server.unref();
    server.on("error", reject);
    server.listen(0, "127.0.0.1", () => {
      const address = server.address();
      const port = typeof address === "object" && address ? address.port : null;
      server.close((error) => (error ? reject(error) : resolve(port)));
    });
  });
}

async function waitUntil(description, check, timeoutMs = 30000, intervalMs = 150) {
  const started = Date.now();
  let lastError = null;
  while (Date.now() - started < timeoutMs) {
    try {
      const value = await check();
      if (value) {
        return value;
      }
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
    if (typeof WebSocket !== "function") {
      throw new Error("This Node.js runtime does not expose WebSocket");
    }
    this.socket = new WebSocket(this.webSocketUrl);
    await new Promise((resolve, reject) => {
      const timer = setTimeout(
        () => reject(new Error("CDP WebSocket connection timed out")),
        15000,
      );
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
          reject(new Error("CDP WebSocket connection failed"));
        },
        { once: true },
      );
    });
    this.socket.addEventListener("message", (event) => {
      const message = JSON.parse(String(event.data));
      if (message.id) {
        const pending = this.pending.get(message.id);
        if (!pending) {
          return;
        }
        this.pending.delete(message.id);
        if (message.error) {
          pending.reject(
            new Error(
              `CDP ${pending.method} failed: ` +
                `${message.error.message ?? JSON.stringify(message.error)}`,
            ),
          );
        } else {
          pending.resolve(message.result ?? {});
        }
        return;
      }
      this.events.push(message);
    });
    this.socket.addEventListener("close", (event) => {
      const closeDetail =
        `code=${event.code ?? "?"} reason=${event.reason || "<none>"}`;
      for (const pending of this.pending.values()) {
        pending.reject(
          new Error(
            `CDP connection closed (${closeDetail}) while waiting for ` +
              pending.method,
          ),
        );
      }
      this.pending.clear();
    });
    this.socket.addEventListener("error", () => {
      for (const pending of this.pending.values()) {
        pending.reject(
          new Error(`CDP connection errored while waiting for ${pending.method}`),
        );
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
      const details = response.exceptionDetails;
      const message =
        details.exception?.description ??
        details.text ??
        JSON.stringify(details);
      throw new Error(`Browser evaluation failed: ${message}`);
    }
    return response.result?.value;
  }

  close() {
    if (this.socket) {
      this.socket.close();
    }
  }
}

function launchProcess(command, args, options = {}) {
  const child = spawn(command, args, {
    stdio: ["ignore", "pipe", "pipe"],
    ...options,
  });
  child.stdoutText = "";
  child.stderrText = "";
  child.stdout.on("data", (chunk) => {
    child.stdoutText += chunk.toString();
  });
  child.stderr.on("data", (chunk) => {
    child.stderrText += chunk.toString();
  });
  return child;
}

async function stopProcess(child, { tree = false } = {}) {
  if (!child || child.exitCode !== null) {
    return;
  }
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
  if (child.exitCode === null) {
    child.kill("SIGKILL");
  }
}

async function removeProfileDirectory(profileDir) {
  if (!profileDir) {
    return;
  }
  for (let attempt = 0; attempt < 8; attempt += 1) {
    try {
      rmSync(profileDir, { recursive: true, force: true, maxRetries: 3 });
      return;
    } catch (error) {
      if (attempt === 7) {
        console.error(
          `[alignment] could not remove temporary Chrome profile: ${error.message}`,
        );
        return;
      }
      await new Promise((resolve) => setTimeout(resolve, 300));
    }
  }
}

async function startVite(port) {
  const viteBin = path.join(WEB_DIR, "node_modules", "vite", "bin", "vite.js");
  if (!existsSync(viteBin)) {
    throw new Error(`Vite is not installed at ${viteBin}`);
  }
  const child = launchProcess(
    process.execPath,
    [
      viteBin,
      "--host",
      "127.0.0.1",
      "--port",
      String(port),
      "--strictPort",
    ],
    { cwd: WEB_DIR },
  );
  const url = `http://127.0.0.1:${port}/alignment-lab.html`;
  await waitUntil(
    `Vite at ${url}`,
    async () => {
      if (child.exitCode !== null) {
        throw new Error(
          `Vite exited before startup:\n${child.stdoutText}\n${child.stderrText}`,
        );
      }
      const response = await fetch(url);
      return response.ok;
    },
    30000,
    200,
  );
  return { child, url };
}

const BROWSER_FLAG_PROFILES = [
  {
    name: "headless-default-webgpu",
    args: [
      "--headless=new",
      "--enable-unsafe-webgpu",
      "--ignore-gpu-blocklist",
    ],
  },
  {
    name: "headless-vulkan-webgpu",
    args: [
      "--headless=new",
      "--enable-unsafe-webgpu",
      "--ignore-gpu-blocklist",
      "--enable-features=Vulkan,UseSkiaRenderer",
      "--use-angle=vulkan",
      "--disable-vulkan-surface",
    ],
  },
];

async function launchChrome(chromePath, flagProfile, profileDir) {
  const child = launchProcess(chromePath, [
    ...flagProfile.args,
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
      if (child.exitCode !== null) {
        throw new Error(
          `Chrome exited before opening CDP:\n${child.stderrText}`,
        );
      }
      if (!existsSync(activePortPath)) {
        return null;
      }
      return readFileSync(activePortPath, "utf8");
    },
    30000,
    150,
  );
  const debugPort = Number(portText.split(/\r?\n/)[0]);
  if (!Number.isInteger(debugPort) || debugPort <= 0) {
    throw new Error(`Invalid Chrome DevToolsActivePort: ${portText}`);
  }
  const version = await waitUntil(
    "Chrome /json/version",
    async () => {
      const response = await fetch(`http://127.0.0.1:${debugPort}/json/version`);
      return response.ok ? response.json() : null;
    },
    15000,
    150,
  );
  return { child, debugPort, version };
}

async function findPageWebSocket(debugPort, pageUrl) {
  return await waitUntil(
    `page target for ${pageUrl}`,
    async () => {
      const response = await fetch(`http://127.0.0.1:${debugPort}/json/list`);
      if (!response.ok) {
        return null;
      }
      const targets = await response.json();
      const page = targets.find(
        (target) => target.type === "page" && target.url !== "",
      );
      return page?.webSocketDebuggerUrl ?? null;
    },
    15000,
    150,
  );
}

async function connectToPage(debugPort, targetUrl) {
  const createResponse = await fetch(
    `http://127.0.0.1:${debugPort}/json/new?${encodeURIComponent(targetUrl)}`,
    { method: "PUT" },
  );
  if (!createResponse.ok) {
    throw new Error(
      `Could not create CDP page: HTTP ${createResponse.status}`,
    );
  }
  const pageTarget = await createResponse.json();
  const session = new CdpSession(pageTarget.webSocketDebuggerUrl);
  await session.connect();
  await session.send("Runtime.enable");
  await session.send("Page.enable");
  try {
    await session.send("Log.enable");
  } catch {
    // Log domain is optional on some Chromium builds.
  }
  return { session, targetId: pageTarget.id };
}

function decodeResultTensor(result, label) {
  if (typeof result.tensorBase64 !== "string") {
    throw new Error(`${label}: browser did not return tensorBase64`);
  }
  const bytes = Buffer.from(result.tensorBase64, "base64");
  if (bytes.length !== 4096) {
    throw new Error(
      `${label}: expected 4096 float32 bytes, got ${bytes.length}`,
    );
  }
  const digest = sha256Bytes(bytes);
  if (result.sha256 !== digest) {
    throw new Error(
      `${label}: SHA256 mismatch (${result.sha256} != ${digest})`,
    );
  }
  return bytes;
}

function persistBinary(relativePath, bytes) {
  const absolutePath = path.join(PROJECT_ROOT, relativePath);
  writeFileSync(absolutePath, bytes);
  return relativePath.replaceAll(path.sep, "/");
}

function addRawTensorArtifacts(record, name) {
  const outputBytes = decodeResultTensor(record, name);
  const outputRelative = path.join(
    "experiments",
    "web_alignment_raw",
    "browser_webgpu",
    `${name}.bin`,
  );
  record.raw_tensor_file = persistBinary(outputRelative, outputBytes);
  record.raw_tensor_bytes = outputBytes.length;
  record.raw_tensor_sha256 = sha256Bytes(outputBytes);

  if (typeof record.initialNoiseBase64 === "string") {
    const initialBytes = Buffer.from(record.initialNoiseBase64, "base64");
    if (initialBytes.length !== 4096) {
      throw new Error(`${name}: initial noise is not 4096 bytes`);
    }
    if (record.initialNoiseSha256 !== sha256Bytes(initialBytes)) {
      throw new Error(`${name}: initial noise SHA256 mismatch`);
    }
    const initialRelative = path.join(
      "experiments",
      "web_alignment_raw",
      "browser_webgpu",
      `${name}_initial_noise.bin`,
    );
    record.initial_noise_raw_file = persistBinary(initialRelative, initialBytes);
    record.initial_noise_raw_bytes = initialBytes.length;
  }
  return record;
}

async function waitForLabReady(session) {
  await waitUntil(
    "alignment lab module",
    async () => {
      const ready = await session.evaluate(
        `({ ready: window.__alignmentLabReady === true, ` +
          `status: document.querySelector("#labStatus")?.textContent ?? "" })`,
      );
      if (ready.ready) {
        return true;
      }
      if (/error|failed/i.test(ready.status)) {
        throw new Error(ready.status);
      }
      return false;
    },
    30000,
    250,
  );
}

async function buildLocalBrowserRecord() {
  return {
    name: "Chrome/Edge headless with real WebGPU",
    userAgent: navigator.userAgent,
    platform: navigator.platform,
    hardwareConcurrency: navigator.hardwareConcurrency,
    userAgentData: navigator.userAgentData
      ? {
          platform: navigator.userAgentData.platform,
          mobile: navigator.userAgentData.mobile,
          brands: navigator.userAgentData.brands,
        }
      : null,
  };
}

async function runExperiment() {
  await mkdir(RAW_DIR, { recursive: true });
  await mkdir(EXPERIMENTS_DIR, { recursive: true });

  const chromePath = findChromeExecutable();
  const vitePort = await freePort();
  console.error(`[alignment] starting Vite on 127.0.0.1:${vitePort}`);
  const { child: viteChild, url } = await startVite(vitePort);

  let profileDir = null;
  let chromeChild = null;
  let session = null;
  let flagProfileUsed = null;
  let chromeVersion = null;

  try {
    let environment = null;
    let launchError = null;
    for (const flagProfile of BROWSER_FLAG_PROFILES) {
      console.error(
        `[alignment] launching browser profile: ${flagProfile.name}`,
      );
      profileDir = mkdtempSync(path.join(os.tmpdir(), "mini-ddpm-chrome-"));
      try {
        const launched = await launchChrome(
          chromePath,
          flagProfile,
          profileDir,
        );
        chromeChild = launched.child;
        chromeVersion = launched.version;
        const connected = await connectToPage(launched.debugPort, url);
        session = connected.session;
        await session.send("Page.navigate", { url });
        await waitUntil(
          "alignment page load",
          () => session.evaluate(`document.readyState === "complete"`),
          30000,
          200,
        );
        environment = await waitUntil(
          "experiment runtime",
          async () =>
            await session.evaluate(
              `window.__alignmentLabReady === true ` +
                `? window.__alignmentLab.getEnvironment() : null`,
            ),
          30000,
          250,
        );
        console.error(
          `[alignment] WebGPU probe ok=${environment.gpuDetection?.ok}`,
        );
        if (!environment.gpuDetection?.ok) {
          throw new Error(
            `WebGPU is unavailable in ${flagProfile.name}: ` +
              JSON.stringify(environment.gpuDetection),
          );
        }
        flagProfileUsed = flagProfile.name;
        launchError = null;
        break;
      } catch (error) {
        console.error(
          `[alignment] browser profile failed: ${error?.message ?? error}` +
            (chromeChild?.stderrText
              ? `\nChrome stderr:\n${chromeChild.stderrText.slice(-3000)}`
              : ""),
        );
        launchError = error;
        if (session) {
          session.close();
          session = null;
        }
        await stopProcess(chromeChild, { tree: true });
        chromeChild = null;
        await removeProfileDirectory(profileDir);
        profileDir = null;
        if (flagProfile === BROWSER_FLAG_PROFILES.at(-1)) {
          throw launchError;
        }
      }
    }
    if (!environment || !session) {
      throw launchError ?? new Error("Could not start WebGPU browser session");
    }
    await waitForLabReady(session);
    console.error("[alignment] alignment lab ready");

    const browserRecord = await session.evaluate(
      `(${buildLocalBrowserRecord.toString()})()`,
    );
    const navigationInfo = await session.evaluate(
      `({ href: window.location.href, secureContext: window.isSecureContext })`,
    );

    const modelResults = {};
    const experimentB = {};
    for (const [modelKind, classLabel] of [
      ["unconditional", null],
      ["conditional", 7],
    ]) {
      const modelInfo = await session.evaluate(
        `window.__alignmentLab.loadModel(${JSON.stringify(modelKind)})`,
      );
      console.error(
        `[alignment] loaded ${modelKind} model via WebGPU ` +
          `(${modelInfo.modelSha256.slice(0, 12)}...)`,
      );
      modelResults[modelKind] = modelInfo;
      const first = await session.evaluate(
        `window.__alignmentLab.singleStepFixture(${JSON.stringify({
          modelKind,
          classLabel,
        })})`,
      );
      const warm = await session.evaluate(
        `window.__alignmentLab.singleStepFixture(${JSON.stringify({
          modelKind,
          classLabel,
        })})`,
      );
      addRawTensorArtifacts(
        first,
        `${modelKind}${classLabel === null ? "" : `_label${classLabel}`}_single_t999_first`,
      );
      addRawTensorArtifacts(
        warm,
        `${modelKind}${classLabel === null ? "" : `_label${classLabel}`}_single_t999_warm`,
      );
      experimentB[modelKind] = { firstRun: first, warmRun: warm };
      console.error(`[alignment] completed B/${modelKind}`);
    }

    const experimentC = {};
    for (const [modelKind, classLabel] of [
      ["unconditional", null],
      ["conditional", 7],
    ]) {
      experimentC[modelKind] = {};
      for (const steps of ALIGNMENT_STEPS) {
        const result = await session.evaluate(
          `window.__alignmentLab.fullDdimFixture(${JSON.stringify({
            modelKind,
            classLabel,
            steps,
          })})`,
        );
        const prefix = `${modelKind}${classLabel === null ? "" : `_label${classLabel}`}`;
        addRawTensorArtifacts(result, `${prefix}_ddim_${steps}_final`);
        experimentC[modelKind][String(steps)] = result;
        console.error(`[alignment] completed C/${prefix}/${steps}`);
      }
    }

    const seedRuns = [];
    for (const [label, seed] of [
      ["sameA", SEED_SAME_A],
      ["sameB", SEED_SAME_B],
      ["different", SEED_OTHER],
    ]) {
      const result = await session.evaluate(
        `window.__alignmentLab.seededSample(${JSON.stringify({
          modelKind: SEED_MODEL_KIND,
          classLabel: SEED_CLASS_LABEL,
          steps: SEED_STEPS,
          seed,
        })})`,
      );
      addRawTensorArtifacts(result, `seed_experiment_${label}_seed${seed}`);
      seedRuns.push({ label, ...result });
    }

    const protocolEvents = session.events.filter(
      (event) =>
        event.method === "Runtime.exceptionThrown" ||
        event.method === "Log.entryAdded" ||
        event.method === "Runtime.consoleAPICalled",
    );
    const pageErrors = protocolEvents.filter(
      (event) => event.method === "Runtime.exceptionThrown",
    );
    const consoleMessages = protocolEvents
      .filter((event) => event.method !== "Runtime.exceptionThrown")
      .map((event) => {
        if (event.method === "Runtime.consoleAPICalled") {
          return {
            level: event.params.type,
            text: (event.params.args ?? [])
              .map((arg) => arg.value ?? arg.description ?? "")
              .join(" "),
          };
        }
        return {
          level: event.params.entry?.level ?? "log",
          text: event.params.entry?.text ?? "",
        };
      });

    const sameA = seedRuns.find((run) => run.label === "sameA");
    const sameB = seedRuns.find((run) => run.label === "sameB");
    const different = seedRuns.find((run) => run.label === "different");
    const sameABytes = readFileSync(
      path.join(PROJECT_ROOT, sameA.raw_tensor_file),
    );
    const sameBBytes = readFileSync(
      path.join(PROJECT_ROOT, sameB.raw_tensor_file),
    );
    const differentBytes = readFileSync(
      path.join(PROJECT_ROOT, different.raw_tensor_file),
    );

    let differentElementCount = 0;
    let differentMaxAbs = 0;
    for (let offset = 0; offset < sameABytes.length; offset += 4) {
      const left = sameABytes.readFloatLE(offset);
      const right = differentBytes.readFloatLE(offset);
      if (left !== right) {
        differentElementCount += 1;
      }
      differentMaxAbs = Math.max(differentMaxAbs, Math.abs(left - right));
    }

    const payload = {
      schema_version: 1,
      created_at_utc: new Date().toISOString(),
      experiment: "web_alignment_browser",
      browser_launch: {
        executable: chromePath,
        flag_profile: flagProfileUsed,
        flags: BROWSER_FLAG_PROFILES.find(
          (profile) => profile.name === flagProfileUsed,
        )?.args,
        cdp_version: chromeVersion,
      },
      browser: browserRecord,
      os: {
        platform: os.platform(),
        release: os.release(),
        arch: os.arch(),
        cpu_model: os.cpus()?.[0]?.model ?? null,
      },
      navigation: navigationInfo,
      onnxruntime_web_version: environment.onnxRuntimeWebVersion,
      environment,
      models: modelResults,
      experiment_a_web_seed: {
        context: {
          model_kind: SEED_MODEL_KIND,
          class_label: SEED_CLASS_LABEL,
          steps: SEED_STEPS,
          transitions: SEED_STEPS - 1,
          seed_same_a: SEED_SAME_A,
          seed_same_b: SEED_SAME_B,
          seed_different: SEED_OTHER,
          note: "JavaScript Mulberry32 PRNG; not intended to match torch.manual_seed.",
        },
        runs: seedRuns,
        comparisons: {
          same_seed_bit_exact: sameABytes.equals(sameBBytes),
          same_seed_output_sha256_equal: sameA.sha256 === sameB.sha256,
          same_seed_initial_noise_sha256_equal:
            sameA.initialNoiseSha256 === sameB.initialNoiseSha256,
          same_seed_byte_difference_count: (() => {
            let count = 0;
            for (let i = 0; i < sameABytes.length; i += 1) {
              if (sameABytes[i] !== sameBBytes[i]) count += 1;
            }
            return count;
          })(),
          different_seed_output_differs: !sameABytes.equals(differentBytes),
          different_seed_changed_float32_elements: differentElementCount,
          different_seed_max_abs_difference: differentMaxAbs,
        },
      },
      experiment_b_single_step: experimentB,
      experiment_c_full_ddim: {
        method: "DDIM",
        eta: 0,
        model: "same loaded WebGPU sessions; no weight updates",
        runs: experimentC,
      },
      protocol_events: protocolEvents,
      page_errors: pageErrors,
      console_messages: consoleMessages,
    };

    writeFileSync(BROWSER_JSON, `${JSON.stringify(payload, null, 2)}\n`);
    return payload;
  } finally {
    if (session) {
      session.close();
    }
    await stopProcess(chromeChild, { tree: true });
    await stopProcess(viteChild);
    await removeProfileDirectory(profileDir);
  }
}

try {
  const result = await runExperiment();
  console.log(`browser_json=${BROWSER_JSON}`);
  console.log(`webgpu_verified=${result.models.unconditional.providerEvidence.verified}`);
  console.log(
    `same_seed_bit_exact=${result.experiment_a_web_seed.comparisons.same_seed_bit_exact}`,
  );
  console.log(
    `different_seed_differs=${result.experiment_a_web_seed.comparisons.different_seed_output_differs}`,
  );
  console.log(`page_errors=${result.page_errors.length}`);
} catch (error) {
  console.error(error?.stack ?? String(error));
  process.exitCode = 1;
}

