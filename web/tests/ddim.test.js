import assert from "node:assert/strict";
import test from "node:test";

import {
  DdimError,
  clampFloat32,
  ddimStepEta0,
  sampleDDIM,
} from "../src/inference/ddim.js";

function filled(value = 0) {
  return new Float32Array(1024).fill(value);
}

test("ddimStepEta0 matches a hand-calculated two-pixel example", () => {
  const xT = filled(0);
  const epsilonHat = filled(0);
  xT[0] = 0.4;
  xT[1] = 0.2;
  epsilonHat[0] = 0.2;
  epsilonHat[1] = -0.1;

  // t -> s moves toward t=0, so alpha_bar_s=0.64 > alpha_bar_t=0.36.
  // x0_hat=(x_t-0.8*eps)/0.6; x_s=0.8*x0_hat+0.6*eps
  const output = ddimStepEta0({
    xT,
    epsilonHat,
    alphaBarT: 0.36,
    alphaBarS: 0.64,
  });

  assert.ok(output instanceof Float32Array);
  assert.equal(output.length, 1024);
  assert.ok(Math.abs(output[0] - 0.44) < 1e-6);
  assert.ok(Math.abs(output[1] - 0.31333333333333335) < 1e-6);
});

test("ddimStepEta0 validates tensor types and alpha_bar order", () => {
  assert.throws(
    () =>
      ddimStepEta0({
        xT: new Float64Array(1024),
        epsilonHat: filled(),
        alphaBarT: 0.5,
        alphaBarS: 0.4,
      }),
    DdimError,
  );
  assert.throws(
    () =>
      ddimStepEta0({
        xT: filled(),
        epsilonHat: filled(),
        alphaBarT: 0.5,
        alphaBarS: 0.4,
      }),
    /must not be smaller/,
  );
});

test("sampleDDIM reports progress for every transition and has no random term", async () => {
  const alphaBar = Float32Array.from([0.9, 0.7, 0.5, 0.3, 0.1]);
  const schedule = {
    alphaBar,
    getTimesteps() {
      return Int32Array.from([4, 3, 2, 1, 0]);
    },
  };
  const initialNoise = filled(0.25);
  const progress = [];
  const seenTimesteps = [];
  const predictNoise = async (_xTensor, timestep) => {
    seenTimesteps.push(timestep);
    return filled(0.125);
  };

  const first = await sampleDDIM({
    predictNoise,
    schedule,
    initialNoise,
    numSteps: 5,
    onProgress: (event) => progress.push(event),
  });
  const firstTimesteps = [...seenTimesteps];
  seenTimesteps.length = 0;
  const second = await sampleDDIM({
    predictNoise,
    schedule,
    initialNoise,
    numSteps: 5,
  });

  assert.equal(first.transitions, 4);
  assert.deepEqual(firstTimesteps, [4, 3, 2, 1]);
  assert.deepEqual(seenTimesteps, [4, 3, 2, 1]);
  assert.deepEqual(
    progress.map((event) => event.completed),
    [0, 1, 2, 3, 4],
  );
  assert.deepEqual(
    progress.map((event) => event.percent),
    [0, 25, 50, 75, 100],
  );
  assert.deepEqual(first.tensor, second.tensor);
  assert.equal(first.tensor.constructor, Float32Array);
  assert.equal(first.tensor.length, 1024);
  assert.ok(first.tensor.every((value) => value >= -1 && value <= 1));
});

test("final sample clamp is explicit and raw value remains available", async () => {
  const schedule = {
    alphaBar: Float32Array.from([0.8, 0.4]),
    getTimesteps() {
      return Int32Array.from([1, 0]);
    },
  };
  const result = await sampleDDIM({
    predictNoise: async () => filled(0),
    schedule,
    initialNoise: filled(10),
    numSteps: 1,
  });
  assert.ok(
    Math.abs(result.unclampedTensor[0] - Math.sqrt(2) * 10) < 1e-5,
  );
  assert.equal(result.tensor[0], 1);
  const tiny = new Float32Array(1024);
  tiny[0] = -2;
  tiny[1] = 0;
  tiny[2] = 2;
  assert.deepEqual(Array.from(clampFloat32(tiny).slice(0, 3)), [-1, 0, 1]);
});
