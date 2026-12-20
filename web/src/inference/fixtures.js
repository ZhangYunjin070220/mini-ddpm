export const IMAGE_SHAPE = Object.freeze([1, 1, 32, 32]);

export class FixtureError extends Error {
  constructor(message) {
    super(message);
    this.name = "FixtureError";
  }
}

function asBytes(input) {
  if (input instanceof Uint8Array) {
    return input;
  }
  if (input instanceof ArrayBuffer) {
    return new Uint8Array(input);
  }
  throw new FixtureError("binary input must be Uint8Array or ArrayBuffer");
}

export async function sha256Hex(input, { cryptoImpl = globalThis.crypto } = {}) {
  if (!cryptoImpl?.subtle) {
    throw new FixtureError("crypto.subtle is required for SHA256 verification");
  }
  const bytes = asBytes(input);
  const digest = await cryptoImpl.subtle.digest("SHA-256", bytes);
  return Array.from(new Uint8Array(digest))
    .map((value) => value.toString(16).padStart(2, "0"))
    .join("");
}

export function decodeFloat32LittleEndian(
  input,
  { offset = 0, lengthBytes, shape = IMAGE_SHAPE } = {},
) {
  const bytes = asBytes(input);
  const elementCount = shape.reduce((product, value) => product * value, 1);
  const expectedLength = elementCount * 4;
  const actualLength = lengthBytes ?? expectedLength;
  if (actualLength !== expectedLength) {
    throw new FixtureError(
      `shape ${JSON.stringify(shape)} requires ${expectedLength} bytes, ` +
        `got ${actualLength}`,
    );
  }
  if (offset < 0 || offset + actualLength > bytes.byteLength) {
    throw new FixtureError(
      `tensor slice [${offset}, ${offset + actualLength}) is outside ` +
        `${bytes.byteLength} bytes`,
    );
  }
  const view = new DataView(
    bytes.buffer,
    bytes.byteOffset + offset,
    actualLength,
  );
  const tensor = new Float32Array(elementCount);
  for (let index = 0; index < elementCount; index += 1) {
    tensor[index] = view.getFloat32(index * 4, true);
  }
  return tensor;
}

export function encodeFloat32LittleEndian(tensor) {
  if (!(tensor instanceof Float32Array)) {
    throw new FixtureError("tensor must be Float32Array");
  }
  const buffer = new ArrayBuffer(tensor.length * 4);
  const view = new DataView(buffer);
  for (let index = 0; index < tensor.length; index += 1) {
    view.setFloat32(index * 4, tensor[index], true);
  }
  return new Uint8Array(buffer);
}

export function findTensorMetadata(manifest, fileName, tensorName) {
  const fileRecord = manifest?.files?.[fileName];
  if (!fileRecord) {
    throw new FixtureError(`manifest does not contain file ${fileName}`);
  }
  const tensor = fileRecord.tensors.find((entry) => entry.name === tensorName);
  if (!tensor) {
    throw new FixtureError(
      `manifest file ${fileName} does not contain tensor ${tensorName}`,
    );
  }
  if (
    tensor.dtype !== "float32" ||
    tensor.byte_order !== "little-endian" ||
    tensor.order !== "C-order"
  ) {
    throw new FixtureError(
      `unsupported tensor layout for ${fileName}:${tensorName}`,
    );
  }
  return { fileRecord, tensor };
}

export async function extractTensorFromFileBytes({
  fileBytes,
  manifest,
  fileName,
  tensorName,
  cryptoImpl = globalThis.crypto,
}) {
  const bytes = asBytes(fileBytes);
  const { fileRecord, tensor } = findTensorMetadata(
    manifest,
    fileName,
    tensorName,
  );
  if (bytes.byteLength !== fileRecord.size_bytes) {
    throw new FixtureError(
      `${fileName} size mismatch: expected ${fileRecord.size_bytes}, ` +
        `got ${bytes.byteLength}`,
    );
  }
  if ((await sha256Hex(bytes, { cryptoImpl })) !== fileRecord.sha256) {
    throw new FixtureError(`${fileName} file SHA256 mismatch`);
  }
  const segment = bytes.subarray(
    tensor.offset,
    tensor.offset + tensor.length_bytes,
  );
  if ((await sha256Hex(segment, { cryptoImpl })) !== tensor.sha256) {
    throw new FixtureError(`${fileName}:${tensorName} SHA256 mismatch`);
  }
  const value = decodeFloat32LittleEndian(segment, {
    shape: tensor.shape,
  });
  return { value, tensor, fileRecord };
}

async function fetchJson(url, fetchImpl) {
  const response = await fetchImpl(url);
  if (!response.ok) {
    throw new FixtureError(
      `failed to fetch ${url}: HTTP ${response.status} ${response.statusText}`,
    );
  }
  return response.json();
}

async function fetchBinary(url, fetchImpl) {
  const response = await fetchImpl(url);
  if (!response.ok) {
    throw new FixtureError(
      `failed to fetch ${url}: HTTP ${response.status} ${response.statusText}`,
    );
  }
  return new Uint8Array(await response.arrayBuffer());
}

/**
 * Load a committed alignment fixture. The initial noise and expected outputs
 * come from bytes produced by Python, not from JavaScript's PRNG.
 */
export async function loadAlignmentFixture({
  manifestUrl,
  modelKind,
  steps,
  fetchImpl = globalThis.fetch,
  cryptoImpl = globalThis.crypto,
}) {
  if (typeof fetchImpl !== "function") {
    throw new FixtureError("fetch is unavailable");
  }
  const manifest = await fetchJson(manifestUrl, fetchImpl);
  const baseUrl = new URL(".", new URL(manifestUrl, globalThis.location?.href ?? "http://localhost/"));
  const modelRecord = manifest.models?.[modelKind];
  if (!modelRecord) {
    throw new FixtureError(`manifest has no model fixture for ${modelKind}`);
  }
  const initialFileName = manifest.shared_initial_noise_file;
  const initialFileBytes = await fetchBinary(
    new URL(initialFileName, baseUrl),
    fetchImpl,
  );
  const initial = await extractTensorFromFileBytes({
    fileBytes: initialFileBytes,
    manifest,
    fileName: initialFileName,
    tensorName: "initial_noise",
    cryptoImpl,
  });

  const singleRecord = modelRecord.single_step;
  const modelFileBytes = await fetchBinary(
    new URL(modelRecord.binary_file, baseUrl),
    fetchImpl,
  );
  const single = await extractTensorFromFileBytes({
    fileBytes: modelFileBytes,
    manifest,
    fileName: singleRecord.expected_tensor_file,
    tensorName: singleRecord.expected_tensor,
    cryptoImpl,
  });

  if (steps === null || steps === undefined) {
    return {
      manifest,
      modelRecord,
      modelKind,
      initialNoise: initial.value,
      singleStep: {
        timestep: singleRecord.timestep,
        predictedNoise: single.value,
      },
      fullDdim: null,
    };
  }

  const fullRecord = modelRecord.full_ddim.steps[String(steps)];
  if (!fullRecord) {
    throw new FixtureError(
      `${modelKind} alignment fixture has no ${steps}-step DDIM output`,
    );
  }
  const outputMetadata = fullRecord.output_tensor_metadata;
  const outputSegment = modelFileBytes.subarray(
    outputMetadata.offset,
    outputMetadata.offset + outputMetadata.length_bytes,
  );
  if ((await sha256Hex(outputSegment, { cryptoImpl })) !== outputMetadata.sha256) {
    throw new FixtureError(
      `${modelKind} ddim_${steps}_final SHA256 mismatch`,
    );
  }
  const finalTensor = decodeFloat32LittleEndian(outputSegment, {
    shape: outputMetadata.shape,
  });
  return {
    manifest,
    modelRecord,
    modelKind,
    initialNoise: initial.value,
    singleStep: {
      timestep: singleRecord.timestep,
      predictedNoise: single.value,
    },
    fullDdim: {
      steps,
      timesteps: Int32Array.from(fullRecord.timestep_sequence),
      eta: modelRecord.full_ddim.eta,
      classLabel: modelRecord.full_ddim.class_label,
      finalTensor,
      sourceTensorSha256: outputMetadata.sha256,
    },
  };
}
