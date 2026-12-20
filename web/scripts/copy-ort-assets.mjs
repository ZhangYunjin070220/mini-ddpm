import { copyFile, mkdir } from "node:fs/promises";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const REQUIRED_FILES = [
  "ort-wasm-simd-threaded.asyncify.mjs",
  "ort-wasm-simd-threaded.asyncify.wasm",
];

const ortEntry = fileURLToPath(import.meta.resolve("onnxruntime-web/webgpu"));
const ortDist = dirname(ortEntry);
const targetDir = fileURLToPath(new URL("../public/ort/", import.meta.url));

await mkdir(targetDir, { recursive: true });
for (const filename of REQUIRED_FILES) {
  await copyFile(join(ortDist, filename), join(targetDir, filename));
}

console.log(`Copied ${REQUIRED_FILES.length} ONNX Runtime Web assets to ${targetDir}`);
