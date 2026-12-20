import assert from "node:assert/strict";
import test from "node:test";

import {
  OnnxInputError,
  createOnnxInputs,
  extractPredictedNoise,
  validateSessionInterface,
} from "../src/inference/onnxInputs.js";

class FakeTensor {
  constructor(type, data, dims) {
    this.type = type;
    this.data = data;
    this.dims = dims;
  }
}

const baseMetadata = {
  inputs: [
    {
      name: "x_t",
      shape: [1, 1, 32, 32],
      dtype: "float32",
    },
    {
      name: "timestep",
      shape: [1],
      dtype: "int64",
      value_range: [0, 999],
    },
  ],
  outputs: [
    {
      name: "predicted_noise",
      shape: [1, 1, 32, 32],
      dtype: "float32",
    },
  ],
};

const conditionalMetadata = {
  inputs: [
    ...baseMetadata.inputs,
    {
      name: "class_label",
      shape: [1],
      dtype: "int64",
      value_range: [0, 9],
    },
  ],
  outputs: baseMetadata.outputs,
};

function sessionFor(metadata) {
  return {
    inputNames: metadata.inputs.map((item) => item.name),
    outputNames: metadata.outputs.map((item) => item.name),
  };
}

test("unconditional inputs use Float32Array and BigInt64Array with verified names", () => {
  const metadata = { ...baseMetadata };
  const session = sessionFor(metadata);
  const sessionInterface = validateSessionInterface(session, "unconditional", metadata);
  const xTensor = new Float32Array(1024);
  const feeds = createOnnxInputs({
    ort: { Tensor: FakeTensor },
    session,
    sessionInterface,
    xTensor,
    timestep: 999,
  });

  assert.deepEqual(Object.keys(feeds), ["x_t", "timestep"]);
  assert.equal(feeds.x_t.type, "float32");
  assert.equal(feeds.x_t.data, xTensor);
  assert.deepEqual(feeds.x_t.dims, [1, 1, 32, 32]);
  assert.equal(feeds.timestep.type, "int64");
  assert.ok(feeds.timestep.data instanceof BigInt64Array);
  assert.deepEqual(Array.from(feeds.timestep.data), [999n]);
  assert.deepEqual(feeds.timestep.dims, [1]);
});

test("conditional inputs add BigInt64Array class label and validate its range", () => {
  const metadata = conditionalMetadata;
  const session = sessionFor(metadata);
  const sessionInterface = validateSessionInterface(session, "conditional", metadata);
  const feeds = createOnnxInputs({
    ort: { Tensor: FakeTensor },
    session,
    sessionInterface,
    xTensor: new Float32Array(1024),
    timestep: 500,
    classLabel: 7,
  });

  assert.deepEqual(Object.keys(feeds), ["x_t", "timestep", "class_label"]);
  assert.ok(feeds.class_label.data instanceof BigInt64Array);
  assert.deepEqual(Array.from(feeds.class_label.data), [7n]);
  assert.deepEqual(feeds.class_label.dims, [1]);

  assert.throws(
    () =>
      createOnnxInputs({
        ort: { Tensor: FakeTensor },
        session,
        sessionInterface,
        xTensor: new Float32Array(1024),
        timestep: 500,
        classLabel: 10,
      }),
    /class_label must be in \[0, 9\]/,
  );
});

test("real session metadata mismatch is rejected instead of guessing names", () => {
  const metadata = baseMetadata;
  const session = {
    inputNames: ["different_name", "timestep"],
    outputNames: ["predicted_noise"],
  };
  assert.throws(
    () => validateSessionInterface(session, "unconditional", metadata),
    (error) =>
      error instanceof OnnxInputError &&
      error.code === "input-names" &&
      /expected x_t/.test(error.message),
  );
});

test("invalid x tensor type and output tensor shape fail clearly", () => {
  const session = sessionFor(baseMetadata);
  const sessionInterface = validateSessionInterface(session, "unconditional", baseMetadata);
  assert.throws(
    () =>
      createOnnxInputs({
        ort: { Tensor: FakeTensor },
        session,
        sessionInterface,
        xTensor: new Float64Array(1024),
        timestep: 0,
      }),
    /x_t must be Float32Array/,
  );

  const result = {
    predicted_noise: {
      type: "float32",
      dims: [1, 1, 16, 16],
      data: new Float32Array(256),
    },
  };
  assert.throws(
    () => extractPredictedNoise(result, sessionInterface),
    /expected output shape/,
  );
});

test("extractPredictedNoise returns a retained Float32Array copy", () => {
  const session = sessionFor(baseMetadata);
  const sessionInterface = validateSessionInterface(session, "unconditional", baseMetadata);
  const data = new Float32Array(1024).fill(0.25);
  const output = extractPredictedNoise(
    {
      predicted_noise: {
        type: "float32",
        dims: [1, 1, 32, 32],
        data,
      },
    },
    sessionInterface,
  );
  assert.ok(output instanceof Float32Array);
  assert.deepEqual(output, data);
  assert.notEqual(output, data);
});
