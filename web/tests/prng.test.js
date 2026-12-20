import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import test from "node:test";

import {
  StablePrng,
  generateGaussianNoise,
} from "../src/inference/prng.js";

function tensorHash(tensor) {
  return createHash("sha256")
    .update(Buffer.from(tensor.buffer, tensor.byteOffset, tensor.byteLength))
    .digest("hex");
}

test("same browser seed yields identical float32 noise", () => {
  const first = generateGaussianNoise(20261117, 1024);
  const second = generateGaussianNoise(20261117, 1024);
  assert.ok(first instanceof Float32Array);
  assert.equal(first.length, 1024);
  assert.deepEqual(first, second);
  assert.equal(tensorHash(first), tensorHash(second));
  assert.ok(first.every(Number.isFinite));
});

test("different browser seeds yield different initial noise", () => {
  const first = generateGaussianNoise(1, 1024);
  const second = generateGaussianNoise(2, 1024);
  assert.notDeepEqual(first, second);
  assert.notEqual(tensorHash(first), tensorHash(second));
});

test("PRNG does not depend on Math.random", () => {
  const original = Math.random;
  Math.random = () => {
    throw new Error("Math.random must not be called");
  };
  try {
    const prng = new StablePrng(42);
    const values = generateGaussianNoise(42, 8);
    assert.equal(prng.nextUint32(), new StablePrng(42).nextUint32());
    assert.ok(values.every(Number.isFinite));
  } finally {
    Math.random = original;
  }
});
