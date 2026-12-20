export const TENSOR_SIDE = 32;
export const TENSOR_ELEMENT_COUNT = TENSOR_SIDE * TENSOR_SIDE;

export class CanvasRenderError extends Error {
  constructor(message) {
    super(message);
    this.name = "CanvasRenderError";
  }
}

export function linearToGrayscale(value) {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new CanvasRenderError("grayscale input must be a finite number");
  }
  const clamped = Math.min(1, Math.max(-1, value));
  return Math.round((clamped + 1) * 127.5);
}

export function tensorToGrayPixels(tensor) {
  if (!(tensor instanceof Float32Array) || tensor.length !== TENSOR_ELEMENT_COUNT) {
    throw new CanvasRenderError(
      `tensor must be Float32Array(${TENSOR_ELEMENT_COUNT})`,
    );
  }
  const pixels = new Uint8ClampedArray(TENSOR_ELEMENT_COUNT);
  for (let index = 0; index < tensor.length; index += 1) {
    pixels[index] = linearToGrayscale(tensor[index]);
  }
  return pixels;
}

/**
 * Render a 32x32 tensor to a canvas with explicit grayscale mapping.
 * A temporary native-size canvas is then scaled with image smoothing disabled,
 * which gives deterministic nearest-neighbor enlargement.
 */
export function drawTensorToCanvas(
  canvas,
  tensor,
  { displaySize = 256, documentImpl = globalThis.document } = {},
) {
  if (!Number.isInteger(displaySize) || displaySize <= 0) {
    throw new CanvasRenderError("displaySize must be a positive integer");
  }
  const pixels = tensorToGrayPixels(tensor);
  if (!canvas || typeof canvas.getContext !== "function") {
    throw new CanvasRenderError("target must be a canvas-like object");
  }
  const documentRef = canvas.ownerDocument ?? documentImpl;
  if (!documentRef || typeof documentRef.createElement !== "function") {
    throw new CanvasRenderError(
      "document.createElement is required to build the source canvas",
    );
  }

  const source = documentRef.createElement("canvas");
  source.width = TENSOR_SIDE;
  source.height = TENSOR_SIDE;
  const sourceContext = source.getContext("2d");
  const targetContext = canvas.getContext("2d");
  if (!sourceContext || !targetContext) {
    throw new CanvasRenderError("2D canvas context is unavailable");
  }

  const imageData = sourceContext.createImageData(TENSOR_SIDE, TENSOR_SIDE);
  for (let index = 0; index < pixels.length; index += 1) {
    const value = pixels[index];
    const offset = index * 4;
    imageData.data[offset] = value;
    imageData.data[offset + 1] = value;
    imageData.data[offset + 2] = value;
    imageData.data[offset + 3] = 255;
  }
  sourceContext.putImageData(imageData, 0, 0);

  canvas.width = displaySize;
  canvas.height = displaySize;
  targetContext.imageSmoothingEnabled = false;
  targetContext.drawImage(
    source,
    0,
    0,
    TENSOR_SIDE,
    TENSOR_SIDE,
    0,
    0,
    displaySize,
    displaySize,
  );
  if (canvas.style) {
    canvas.style.imageRendering = "pixelated";
  }

  return {
    rawTensor: new Float32Array(tensor),
    grayscale: pixels,
    sourceSize: [TENSOR_SIDE, TENSOR_SIDE],
    displaySize,
    nearestNeighbor: true,
  };
}
