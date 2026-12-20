export const IMAGE_SHAPE = Object.freeze([1, 1, 32, 32]);
export const IMAGE_ELEMENT_COUNT = 32 * 32;
export const TIMESTEP_MIN = 0;
export const TIMESTEP_MAX = 999;
export const PUBLIC_LABEL_MIN = 0;
export const PUBLIC_LABEL_MAX = 9;

export class OnnxInputError extends Error {
  constructor(code, message) {
    super(message);
    this.name = "OnnxInputError";
    this.code = code;
  }
}

function sameArray(left, right) {
  return (
    Array.isArray(left) &&
    Array.isArray(right) &&
    left.length === right.length &&
    left.every((value, index) => value === right[index])
  );
}

/**
 * Compare the ORT session's real metadata with the exported model contract.
 * Names are never guessed: they are read from session.inputNames/outputNames
 * and then matched against model_metadata.json.
 */
export function validateSessionInterface(session, modelKind, modelMetadata) {
  if (modelKind !== "unconditional" && modelKind !== "conditional") {
    throw new OnnxInputError("model-kind", `unknown model kind: ${modelKind}`);
  }
  const expectedInputNames = modelMetadata.inputs.map((spec) => spec.name);
  const actualInputNames = Array.from(session.inputNames ?? []);
  if (!sameArray(actualInputNames, expectedInputNames)) {
    throw new OnnxInputError(
      "input-names",
      `ONNX input names mismatch: expected ${expectedInputNames.join(", ")}, ` +
        `actual ${actualInputNames.join(", ")}`,
    );
  }

  const expectedOutputNames = modelMetadata.outputs.map((spec) => spec.name);
  const actualOutputNames = Array.from(session.outputNames ?? []);
  if (!sameArray(actualOutputNames, expectedOutputNames)) {
    throw new OnnxInputError(
      "output-names",
      `ONNX output names mismatch: expected ${expectedOutputNames.join(", ")}, ` +
        `actual ${actualOutputNames.join(", ")}`,
    );
  }

  const contract = {
    modelKind,
    inputNames: actualInputNames,
    outputNames: actualOutputNames,
    xName: actualInputNames[0],
    timestepName: actualInputNames[1],
    classLabelName: modelKind === "conditional" ? actualInputNames[2] : null,
    outputName: actualOutputNames[0],
    inputSpecs: Object.fromEntries(
      modelMetadata.inputs.map((spec) => [spec.name, spec]),
    ),
    outputSpec: modelMetadata.outputs[0],
  };
  if (!contract.xName || !contract.timestepName || !contract.outputName) {
    throw new OnnxInputError(
      "missing-io",
      "the session does not expose the required input/output names",
    );
  }
  return contract;
}

function validateTimestep(timestep) {
  if (!Number.isInteger(timestep)) {
    throw new OnnxInputError("timestep-type", "timestep must be an integer");
  }
  if (timestep < TIMESTEP_MIN || timestep > TIMESTEP_MAX) {
    throw new OnnxInputError(
      "timestep-range",
      `timestep must be in [${TIMESTEP_MIN}, ${TIMESTEP_MAX}], got ${timestep}`,
    );
  }
}

function validateClassLabel(classLabel) {
  if (!Number.isInteger(classLabel)) {
    throw new OnnxInputError("label-type", "class_label must be an integer");
  }
  if (classLabel < PUBLIC_LABEL_MIN || classLabel > PUBLIC_LABEL_MAX) {
    throw new OnnxInputError(
      "label-range",
      `class_label must be in [${PUBLIC_LABEL_MIN}, ${PUBLIC_LABEL_MAX}], ` +
        `got ${classLabel}`,
    );
  }
}

function validateSpec(spec, expectedDtype, expectedShape) {
  if (spec.dtype !== expectedDtype || !sameArray(spec.shape, expectedShape)) {
    throw new OnnxInputError(
      "metadata-contract",
      `unexpected ONNX contract for ${spec.name}: ` +
        `expected ${expectedDtype} ${JSON.stringify(expectedShape)}, ` +
        `got ${spec.dtype} ${JSON.stringify(spec.shape)}`,
    );
  }
}

/**
 * Build ONNX Runtime tensors using the session's verified input names.
 *
 * x_t must already be a Float32Array of length 1024.
 * Integer inputs use BigInt64Array([value]) because the exported model expects
 * int64 tensors of shape [1].
 */
export function createOnnxInputs({
  ort,
  session,
  sessionInterface,
  xTensor,
  timestep,
  classLabel = null,
}) {
  if (!(xTensor instanceof Float32Array) || xTensor.length !== IMAGE_ELEMENT_COUNT) {
    throw new OnnxInputError(
      "x-tensor",
      `x_t must be Float32Array(${IMAGE_ELEMENT_COUNT}), got ` +
        `${xTensor?.constructor?.name ?? typeof xTensor}(${xTensor?.length ?? "?"})`,
    );
  }
  validateTimestep(timestep);

  const inputSpecs = sessionInterface.inputSpecs;
  const xSpec = inputSpecs[sessionInterface.xName];
  const timestepSpec = inputSpecs[sessionInterface.timestepName];
  validateSpec(xSpec, "float32", IMAGE_SHAPE);
  validateSpec(timestepSpec, "int64", [1]);

  if (sessionInterface.modelKind === "unconditional" && classLabel !== null) {
    throw new OnnxInputError(
      "unexpected-label",
      "class_label must not be supplied to the unconditional model",
    );
  }
  if (!ort?.Tensor || typeof ort.Tensor !== "function") {
    throw new OnnxInputError(
      "ort-tensor",
      "a valid ONNX Runtime Web module with Tensor is required",
    );
  }
  if (!sessionInterface.inputNames.every((name) => session.inputNames.includes(name))) {
    throw new OnnxInputError(
      "session-mismatch",
      "provided session does not match the validated input interface",
    );
  }

  const feeds = {
    [sessionInterface.xName]: new ort.Tensor("float32", xTensor, [...IMAGE_SHAPE]),
    [sessionInterface.timestepName]: new ort.Tensor(
      "int64",
      BigInt64Array.from([BigInt(timestep)]),
      [1],
    ),
  };

  if (sessionInterface.modelKind === "conditional") {
    validateClassLabel(classLabel);
    const labelSpec = inputSpecs[sessionInterface.classLabelName];
    validateSpec(labelSpec, "int64", [1]);
    feeds[sessionInterface.classLabelName] = new ort.Tensor(
      "int64",
      BigInt64Array.from([BigInt(classLabel)]),
      [1],
    );
  }
  return feeds;
}

export function extractPredictedNoise(result, sessionInterface) {
  const output = result?.[sessionInterface.outputName];
  if (!output) {
    throw new OnnxInputError(
      "missing-output",
      `ONNX result does not contain output ${sessionInterface.outputName}`,
    );
  }
  if (output.type !== "float32") {
    throw new OnnxInputError(
      "output-dtype",
      `expected float32 output, got ${output.type}`,
    );
  }
  if (!sameArray(Array.from(output.dims ?? []), IMAGE_SHAPE)) {
    throw new OnnxInputError(
      "output-shape",
      `expected output shape ${JSON.stringify(IMAGE_SHAPE)}, got ` +
        `${JSON.stringify(Array.from(output.dims ?? []))}`,
    );
  }
  if (!(output.data instanceof Float32Array) || output.data.length !== IMAGE_ELEMENT_COUNT) {
    throw new OnnxInputError(
      "output-data",
      "predicted_noise data must be Float32Array(1024)",
    );
  }
  return new Float32Array(output.data);
}
