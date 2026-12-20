import { defineConfig } from "vite";

const PRODUCTION_BASE = "/mini-ddpm/";

function normalizeBase(value) {
  const base = value || PRODUCTION_BASE;
  return base.endsWith("/") ? base : `${base}/`;
}

export default defineConfig(({ command }) => ({
  // Development remains usable at the server root. Production builds target
  // https://<user>.github.io/mini-ddpm/ while allowing an override for forks.
  base: command === "build" ? normalizeBase(process.env.VITE_BASE) : "./",
  resolve: {
    // Use onnxruntime-web's external-WASM build. scripts/copy-ort-assets.mjs
    // places the matching runtime files in public/ort/.
    conditions: ["onnxruntime-web-use-extern-wasm"],
  },
  build: {
    target: "es2022",
  },
}));
