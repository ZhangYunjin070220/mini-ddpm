import {
  existsSync,
  readFileSync,
  readdirSync,
  statSync,
} from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const WEB_ROOT = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "..",
);
const DIST_DIR = path.join(WEB_ROOT, "dist");
const PRODUCTION_BASE = "/mini-ddpm/";
const MAX_SINGLE_FILE_BYTES = 100 * 1024 * 1024;
const MAX_SITE_BYTES = 1024 * 1024 * 1024;

const base = (() => {
  const value = process.env.VITE_BASE || PRODUCTION_BASE;
  return value.endsWith("/") ? value : `${value}/`;
})();

const requiredFiles = [
  ".nojekyll",
  "index.html",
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
];

function fail(message) {
  throw new Error(`Pages build check failed: ${message}`);
}

function walkFiles(directory) {
  const files = [];
  for (const entry of readdirSync(directory, { withFileTypes: true })) {
    const absolute = path.join(directory, entry.name);
    if (entry.isDirectory()) {
      files.push(...walkFiles(absolute));
    } else if (entry.isFile()) {
      files.push(absolute);
    }
  }
  return files;
}

if (!existsSync(DIST_DIR)) {
  fail(`missing build directory ${DIST_DIR}; run npm run build first`);
}

for (const relative of requiredFiles) {
  const absolute = path.join(DIST_DIR, relative);
  if (!existsSync(absolute) || !statSync(absolute).isFile()) {
    fail(`missing required file dist/${relative}`);
  }
  if (statSync(absolute).size === 0 && relative !== ".nojekyll") {
    fail(`required file is empty dist/${relative}`);
  }
}

const indexHtml = readFileSync(path.join(DIST_DIR, "index.html"), "utf8");
const referencePattern = /\b(?:src|href)="([^"]+)"/g;
const assetReferences = [];
for (const match of indexHtml.matchAll(referencePattern)) {
  const reference = match[1];
  if (reference === "" || reference.startsWith("data:") || reference.startsWith("#")) {
    continue;
  }
  if (/^(?:https?:)?\/\//i.test(reference)) {
    fail(`index.html contains an external runtime reference: ${reference}`);
  }
  if (!reference.startsWith(base)) {
    fail(
      `index.html reference ${reference} does not use production base ${base}`,
    );
  }
  const relative = reference.slice(base.length).split(/[?#]/, 1)[0];
  const target = path.resolve(DIST_DIR, relative);
  if (!target.startsWith(path.resolve(DIST_DIR) + path.sep)) {
    fail(`index.html reference escapes dist: ${reference}`);
  }
  if (!existsSync(target) || !statSync(target).isFile()) {
    fail(`index.html reference does not exist in dist: ${reference}`);
  }
  assetReferences.push({ reference, bytes: statSync(target).size });
}
if (!assetReferences.some((item) => item.reference.endsWith(".js"))) {
  fail("index.html does not reference a built JavaScript entry");
}
if (!assetReferences.some((item) => item.reference.endsWith(".css"))) {
  fail("index.html does not reference a built CSS entry");
}

for (const relative of [
  "models/unconditional.onnx",
  "models/conditional.onnx",
]) {
  const absolute = path.join(DIST_DIR, relative);
  const header = readFileSync(absolute).subarray(0, 64);
  if (header.toString("utf8").startsWith("version https://git-lfs.github.com/spec/v1")) {
    fail(`${relative} is a Git LFS pointer, not ONNX model bytes`);
  }
}

const files = walkFiles(DIST_DIR).map((absolute) => ({
  relative: path.relative(DIST_DIR, absolute).replaceAll(path.sep, "/"),
  bytes: statSync(absolute).size,
}));
const siteBytes = files.reduce((total, file) => total + file.bytes, 0);
const largest = files.reduce((current, file) =>
  file.bytes > current.bytes ? file : current,
);
if (largest.bytes >= MAX_SINGLE_FILE_BYTES) {
  fail(
    `largest file ${largest.relative} is ${largest.bytes} bytes, ` +
      `limit is < ${MAX_SINGLE_FILE_BYTES}`,
  );
}
if (siteBytes >= MAX_SITE_BYTES) {
  fail(
    `built site is ${siteBytes} bytes, GitHub Pages limit is < ${MAX_SITE_BYTES}`,
  );
}

const ortMjs = files.find(
  (file) => file.relative === "ort/ort-wasm-simd-threaded.asyncify.mjs",
);
const ortWasm = files.find(
  (file) => file.relative === "ort/ort-wasm-simd-threaded.asyncify.wasm",
);
console.log(`pages_base=${base}`);
console.log(`dist_files=${files.length}`);
console.log(`site_bytes=${siteBytes} site_mib=${(siteBytes / 1024 / 1024).toFixed(2)}`);
console.log(
  `largest_file=${largest.relative} bytes=${largest.bytes} ` +
    `mib=${(largest.bytes / 1024 / 1024).toFixed(2)}`,
);
console.log(`ort_mjs_bytes=${ortMjs.bytes} ort_wasm_bytes=${ortWasm.bytes}`);
for (const item of assetReferences) {
  console.log(`index_reference=${item.reference} bytes=${item.bytes}`);
}
console.log("pages_build_check=passed");
