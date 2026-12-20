import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import test from "node:test";

const packageJson = JSON.parse(
  readFileSync(new URL("../package.json", import.meta.url), "utf8"),
);
const packageLock = JSON.parse(
  readFileSync(new URL("../package-lock.json", import.meta.url), "utf8"),
);

test("package-lock pins the ONNX Runtime Web and Vite versions", () => {
  assert.equal(packageJson.dependencies["onnxruntime-web"], "1.31.1");
  assert.equal(packageJson.devDependencies.vite, "8.4.4");
  assert.equal(packageLock.lockfileVersion, 3);
  assert.equal(
    packageLock.packages[""].dependencies["onnxruntime-web"],
    "1.31.1",
  );
  assert.equal(packageLock.packages[""].devDependencies.vite, "8.4.4");
  assert.equal(
    packageLock.packages["node_modules/onnxruntime-web"].version,
    "1.31.1",
  );
  assert.equal(packageLock.packages["node_modules/vite"].version, "8.4.4");
});

test("WebGPU runtime assets are copied locally for static deployment", () => {
  assert.equal(
    existsSync(
      new URL(
        "../public/ort/ort-wasm-simd-threaded.asyncify.mjs",
        import.meta.url,
      ),
    ),
    true,
  );
  assert.equal(
    existsSync(
      new URL(
        "../public/ort/ort-wasm-simd-threaded.asyncify.wasm",
        import.meta.url,
      ),
    ),
    true,
  );
});
