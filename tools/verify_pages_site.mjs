#!/usr/bin/env node
/**
 * Serve web/dist under /mini-ddpm/ and verify the production site in Chrome.
 *
 * This checks the actual built bundle, not the development server:
 * - index, JS and CSS load from the GitHub Pages project subpath;
 * - both ONNX files, ORT Web JS/WASM, schedule and fixtures load with HTTP 200;
 * - MIME types and file sizes are valid;
 * - no request leaves the local Pages origin and no request returns 4xx/5xx;
 * - the page obtains a real WebGPU session and completes two generations.
 */

import { spawn } from "node:child_process";
import { createReadStream, existsSync, mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { mkdir } from "node:fs/promises";
import { createServer } from "node:http";
import { createServer as createNetServer } from "node:net";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const PROJECT_ROOT = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "..",
);
const DIST_DIR = path.join(PROJECT_ROOT, "web", "dist");
const OUTPUT_DIR = path.join(
  PROJECT_ROOT,
  "artifacts",
  "debug",
  "pages_deploy",
);
const REPORT_PATH = path.join(OUTPUT_DIR, "static_site_verification.json");
const SCREENSHOT_PATH = path.join(OUTPUT_DIR, "site_conditional_generated.png");
const PAGES_PREFIX = "/mini-ddpm/";

const MIME_TYPES = new Map([
  [".html", "text/html; charset=utf-8"],
  [".js", "text/javascript; charset=utf-8"],
  [".mjs", "text/javascript; charset=utf-8"],
  [".css", "text/css; charset=utf-8"],
  [".json", "application/json; charset=utf-8"],
  [".onnx", "application/octet-stream"],
  [".wasm", "application/wasm"],
  [".bin", "application/octet-stream"],
  [".png", "image/png"],
  [".svg", "image/svg+xml"],
  [".txt", "text/plain; charset=utf-8"],
]);

function assert(condition, message) {
  if (!condition) {
    throw new Error(`Pages verification failed: ${message}`);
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

async function freePort() {
  return await new Promise((resolve, reject) => {
    const server = createNetServer();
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

function contentTypeFor(filePath) {
  if (path.basename(filePath) === ".nojekyll") {
    return "text/plain; charset=utf-8";
  }
  return MIME_TYPES.get(path.extname(filePath).toLowerCase()) ?? "application/octet-stream";
}

async function startStaticServer() {
  const server = createServer((request, response) => {
    try {
      assert(request.url, "request URL is missing");
      const url = new URL(request.url, "http://127.0.0.1");
      if (url.pathname === "/mini-ddpm") {
        response.writeHead(308, { Location: PAGES_PREFIX });
        response.end();
        return;
      }
      if (!url.pathname.startsWith(PAGES_PREFIX)) {
        response.writeHead(404, { "Content-Type": "text/plain; charset=utf-8" });
        response.end("Not found outside /mini-ddpm/");
        return;
      }
      const relative = decodeURIComponent(url.pathname.slice(PAGES_PREFIX.length));
      const requested = relative === "" ? "index.html" : relative;
      const absolute = path.resolve(DIST_DIR, requested);
      assert(
        absolute === path.resolve(DIST_DIR) ||
          absolute.startsWith(`${path.resolve(DIST_DIR)}${path.sep}`),
        `path escapes dist: ${request.url}`,
      );
      if (!existsSync(absolute) || !statSync(absolute).isFile()) {
        response.writeHead(404, { "Content-Type": "text/plain; charset=utf-8" });
        response.end(`Not found: ${url.pathname}`);
        return;
      }
      const headers = {
        "Content-Type": contentTypeFor(absolute),
        "Content-Length": String(statSync(absolute).size),
        "Cache-Control": "no-store",
      };
      response.writeHead(200, headers);
      if (request.method === "HEAD") {
        response.end();
        return;
      }
      createReadStream(absolute).pipe(response);
    } catch (error) {
      response.writeHead(500, { "Content-Type": "text/plain; charset=utf-8" });
      response.end(error?.message ?? String(error));
    }
  });
  await new Promise((resolve, reject) => {
    server.once("error", reject);
    server.listen(0, "127.0.0.1", resolve);
  });
  const address = server.address();
  const port = typeof address === "object" && address ? address.port : null;
  return { server, port, origin: `http://127.0.0.1:${port}` };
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
      timeout: 120000,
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
  const profileDir = mkdtempSync(path.join(os.tmpdir(), "mini-ddpm-pages-"));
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
  const versionResponse = await waitUntil(
    "Chrome /json/version",
    async () => {
      assert(child.exitCode === null, `Chrome exited early:\n${child.stderrText}`);
      const response = await fetch(`http://127.0.0.1:${debugPort}/json/version`);
      return response.ok ? response.json() : null;
    },
    15000,
    150,
  );
  return { child, debugPort, profileDir, version: versionResponse };
}

async function connectToPage(debugPort) {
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
  return session;
}

function headersToObject(headers) {
  return Object.fromEntries(
    Object.entries(headers ?? {}).map(([key, value]) => [
      key.toLowerCase(),
      String(value),
    ]),
  );
}

async function main() {
  assert(existsSync(path.join(DIST_DIR, "index.html")), "web/dist is missing; build first");
  await mkdir(OUTPUT_DIR, { recursive: true });
  const chromePath = findChromeExecutable();
  const { server, port, origin } = await startStaticServer();
  const siteUrl = `${origin}${PAGES_PREFIX}`;
  let chromeChild = null;
  let session = null;
  let profileDir = null;

  try {
    const directChecks = {};
    for (const relative of [
      "",
      ".nojekyll",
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
    ]) {
      const response = await fetch(`${siteUrl}${relative}`, { method: "HEAD" });
      directChecks[relative || "<root>"] = {
        status: response.status,
        content_type: response.headers.get("content-type"),
        content_length: Number(response.headers.get("content-length")),
      };
      assert(response.status === 200, `${relative || "<root>"} returned ${response.status}`);
    }
    const redirect = await fetch(`${origin}/mini-ddpm`, { redirect: "manual" });
    assert(redirect.status === 308, `/mini-ddpm did not redirect to /mini-ddpm/`);

    const launched = await launchChrome(chromePath);
    chromeChild = launched.child;
    profileDir = launched.profileDir;
    session = await connectToPage(launched.debugPort);
    await session.send("Page.navigate", { url: siteUrl });
    await waitUntil(
      "production WebGPU page",
      () =>
        session.evaluate(
          `document.readyState === "complete" && ` +
            `document.querySelector("#status")?.textContent.includes("WebGPU 可用")`,
        ),
      30000,
      250,
    );

    await session.evaluate(`(() => {
      const set = (id, value) => {
        const element = document.querySelector(id);
        element.value = value;
        element.dispatchEvent(new Event("change", { bubbles: true }));
      };
      const alignment = document.querySelector("#alignmentMode");
      alignment.checked = false;
      alignment.dispatchEvent(new Event("change", { bubbles: true }));
      set("#modelKind", "unconditional");
      set("#steps", "10");
      set("#seed", "20261117");
      document.querySelector("#generateButton").click();
      return true;
    })()`);
    const unconditionalResult = await waitUntil(
      "unconditional production generation",
      () =>
        session.evaluate(`(() => {
          const canvas = document.querySelector("#sampleCanvas");
          const result = window.__miniDdpmLastResult;
          const error = document.querySelector("#errorBox");
          if (!error.hidden) return { error: error.textContent };
          if (canvas?.dataset.generated !== "true" || !result) return null;
          if (result.requested?.modelKind !== "unconditional") return null;
          return {
            requested: result.requested,
            generationMs: result.generationMs,
            samplingMs: result.elapsedMs,
            provider: result.providerEvidence,
            finite: Array.from(result.rawTensor).every(Number.isFinite),
            status: document.querySelector("#status").textContent
          };
        })()`,
      ),
      60000,
      200,
    );
    assert(!unconditionalResult.error, `unconditional generation error: ${unconditionalResult.error}`);
    assert(unconditionalResult.finite, "unconditional output contains non-finite values");
    assert(unconditionalResult.provider.verified, "unconditional WebGPU provider not verified");

    await session.evaluate(`(() => {
      const set = (id, value) => {
        const element = document.querySelector(id);
        element.value = value;
        element.dispatchEvent(new Event("change", { bubbles: true }));
      };
      const alignment = document.querySelector("#alignmentMode");
      alignment.checked = true;
      alignment.dispatchEvent(new Event("change", { bubbles: true }));
      set("#modelKind", "conditional");
      set("#classLabel", "7");
      set("#steps", "10");
      document.querySelector("#generateButton").click();
      return true;
    })()`);
    const conditionalResult = await waitUntil(
      "conditional production generation",
      () =>
        session.evaluate(`(() => {
          const canvas = document.querySelector("#sampleCanvas");
          const result = window.__miniDdpmLastResult;
          const error = document.querySelector("#errorBox");
          if (!error.hidden) return { error: error.textContent };
          if (canvas?.dataset.generated !== "true" || !result) return null;
          if (result.requested?.modelKind !== "conditional" || !result.requested?.alignmentMode) return null;
          return {
            requested: result.requested,
            generationMs: result.generationMs,
            samplingMs: result.elapsedMs,
            provider: result.providerEvidence,
            finite: Array.from(result.rawTensor).every(Number.isFinite),
            alignmentError: document.querySelector("#alignmentError").textContent,
            status: document.querySelector("#status").textContent
          };
        })()`,
      ),
      60000,
      200,
    );
    assert(!conditionalResult.error, `conditional generation error: ${conditionalResult.error}`);
    assert(conditionalResult.finite, "conditional output contains non-finite values");
    assert(conditionalResult.provider.verified, "conditional WebGPU provider not verified");
    assert(
      conditionalResult.requested.label === 7 &&
        conditionalResult.requested.steps === 10 &&
        conditionalResult.requested.alignmentMode,
      "conditional requested metadata mismatch",
    );

    const screenshot = await session.send("Page.captureScreenshot", {
      format: "png",
      captureBeyondViewport: false,
    });
    writeFileSync(SCREENSHOT_PATH, Buffer.from(screenshot.data, "base64"));

    const responses = session.events
      .filter((event) => event.method === "Network.responseReceived")
      .map((event) => event.params.response)
      .filter((response) => response.url.startsWith("http"));
    const failedLoads = session.events
      .filter((event) => event.method === "Network.loadingFailed")
      .map((event) => event.params);
    const pageErrors = session.events
      .filter((event) => event.method === "Runtime.exceptionThrown")
      .map((event) => event.params.exceptionDetails?.text ?? "browser exception");

    assert(failedLoads.length === 0, `network loading failures: ${JSON.stringify(failedLoads)}`);
    assert(pageErrors.length === 0, `page exceptions: ${JSON.stringify(pageErrors)}`);
    for (const response of responses) {
      assert(
        response.status >= 200 && response.status < 400,
        `${response.url} returned HTTP ${response.status}`,
      );
      assert(
        response.url.startsWith(siteUrl),
        `external or out-of-prefix runtime dependency: ${response.url}`,
      );
    }

    const byPath = new Map(
      responses.map((response) => [
        new URL(response.url).pathname,
        {
          url: response.url,
          status: response.status,
          mime_type: response.mimeType,
          headers: headersToObject(response.headers),
        },
      ]),
    );
    const requiredRequests = [
      "models/model_metadata.json",
      "models/unconditional.onnx",
      "models/conditional.onnx",
      "models/schedule.json",
      "ort/ort-wasm-simd-threaded.asyncify.mjs",
      "ort/ort-wasm-simd-threaded.asyncify.wasm",
      "fixtures/manifest.json",
      "fixtures/alignment_initial_noise.bin",
      "fixtures/conditional_label7_alignment.bin",
    ];
    for (const relative of requiredRequests) {
      const pathname = `${PAGES_PREFIX}${relative}`;
      assert(byPath.has(pathname), `browser did not request ${pathname}`);
    }
    const assetEntries = responses.filter((response) =>
      /\/mini-ddpm\/assets\/[^/]+\.(?:js|css)$/.test(new URL(response.url).pathname),
    );
    assert(assetEntries.some((response) => response.url.endsWith(".js")), "built JS was not requested");
    assert(assetEntries.some((response) => response.url.endsWith(".css")), "built CSS was not requested");

    const mimeChecks = {
      javascript: responses
        .filter((response) => /\.(?:js|mjs)$/.test(new URL(response.url).pathname))
        .every((response) => response.mimeType.includes("javascript")),
      css: responses
        .filter((response) => response.url.endsWith(".css"))
        .every((response) => response.mimeType.includes("css")),
      json: responses
        .filter((response) => response.url.endsWith(".json"))
        .every((response) => response.mimeType.includes("json")),
      wasm: responses
        .filter((response) => response.url.endsWith(".wasm"))
        .every((response) => response.mimeType === "application/wasm"),
      onnx: responses
        .filter((response) => response.url.endsWith(".onnx"))
        .every((response) => response.mimeType === "application/octet-stream"),
    };
    assert(Object.values(mimeChecks).every(Boolean), `MIME check failed: ${JSON.stringify(mimeChecks)}`);

    const payload = {
      schema_version: 1,
      created_at_utc: new Date().toISOString(),
      site_url: siteUrl,
      production_base: PAGES_PREFIX,
      browser: {
        executable: chromePath,
        user_agent: await session.evaluate("navigator.userAgent"),
        cdp_version: launched.version.Browser,
      },
      direct_http_checks: directChecks,
      generated: {
        unconditional: unconditionalResult,
        conditional: conditionalResult,
      },
      network: {
        response_count: responses.length,
        failed_load_count: failedLoads.length,
        page_error_count: pageErrors.length,
        all_same_origin_and_prefix: responses.every((response) =>
          response.url.startsWith(siteUrl),
        ),
        all_status_success: responses.every(
          (response) => response.status >= 200 && response.status < 400,
        ),
        mime_checks: mimeChecks,
        required_requests_present: Object.fromEntries(
          requiredRequests.map((relative) => [
            relative,
            byPath.has(`${PAGES_PREFIX}${relative}`),
          ]),
        ),
        responses: [...byPath.values()],
      },
      screenshot: path.relative(PROJECT_ROOT, SCREENSHOT_PATH).replaceAll(path.sep, "/"),
      verification_passed: true,
    };
    writeFileSync(REPORT_PATH, `${JSON.stringify(payload, null, 2)}\n`);
    console.log(`site_url=${siteUrl}`);
    console.log(`report=${REPORT_PATH}`);
    console.log(`screenshot=${SCREENSHOT_PATH}`);
    console.log(`requests=${responses.length} failed=0 external=0`);
    console.log(`mime_onnx=${mimeChecks.onnx} mime_wasm=${mimeChecks.wasm}`);
    console.log("pages_site_verification=passed");
  } finally {
    session?.close();
    await stopProcess(chromeChild, { tree: true });
    await new Promise((resolve) => server.close(resolve));
    await removeProfileDirectory(profileDir);
  }
}

try {
  await main();
} catch (error) {
  console.error(error?.stack ?? String(error));
  process.exitCode = 1;
}
