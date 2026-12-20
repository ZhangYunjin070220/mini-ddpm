import assert from "node:assert/strict";
import test from "node:test";

import {
  CanvasRenderError,
  drawTensorToCanvas,
  linearToGrayscale,
  tensorToGrayPixels,
} from "../src/inference/canvas.js";

function fakeCanvas(width = 32, height = 32) {
  const operations = {
    drawImage: null,
    putImageData: null,
  };
  const context = {
    imageSmoothingEnabled: true,
    createImageData(w, h) {
      return { data: new Uint8ClampedArray(w * h * 4), width: w, height: h };
    },
    putImageData(imageData, x, y) {
      operations.putImageData = { imageData, x, y };
    },
    drawImage(...args) {
      operations.drawImage = args;
    },
  };
  return {
    width,
    height,
    style: {},
    getContext(kind) {
      return kind === "2d" ? context : null;
    },
    context,
    operations,
  };
}

test("[-1,1] maps linearly to grayscale with explicit clamping", () => {
  assert.equal(linearToGrayscale(-2), 0);
  assert.equal(linearToGrayscale(-1), 0);
  assert.equal(linearToGrayscale(0), 128);
  assert.equal(linearToGrayscale(1), 255);
  assert.equal(linearToGrayscale(2), 255);

  const tensor = new Float32Array(1024);
  tensor[0] = -2;
  tensor[1] = -1;
  tensor[2] = 0;
  tensor[3] = 1;
  tensor[4] = 2;
  const pixels = tensorToGrayPixels(tensor);
  assert.deepEqual(Array.from(pixels.slice(0, 5)), [0, 0, 128, 255, 255]);
});

test("canvas rendering uses nearest-neighbor enlargement and retains raw tensor", () => {
  const source = fakeCanvas();
  const target = fakeCanvas();
  const tensor = new Float32Array(1024);
  tensor[0] = -1;
  tensor[1] = 1;
  const documentImpl = {
    createElement(tag) {
      assert.equal(tag, "canvas");
      return source;
    },
  };
  const result = drawTensorToCanvas(target, tensor, {
    displaySize: 256,
    documentImpl,
  });

  assert.equal(target.width, 256);
  assert.equal(target.height, 256);
  assert.equal(target.context.imageSmoothingEnabled, false);
  assert.equal(target.style.imageRendering, "pixelated");
  assert.deepEqual(target.operations.drawImage, [
    source,
    0,
    0,
    32,
    32,
    0,
    0,
    256,
    256,
  ]);
  assert.equal(source.operations.putImageData.imageData.data[0], 0);
  assert.equal(source.operations.putImageData.imageData.data[3], 255);
  assert.equal(source.operations.putImageData.imageData.data[4], 255);
  assert.ok(result.rawTensor instanceof Float32Array);
  assert.deepEqual(result.rawTensor, tensor);
  assert.notEqual(result.rawTensor, tensor);
  assert.equal(result.nearestNeighbor, true);
});

test("invalid tensors and display sizes fail clearly", () => {
  assert.throws(() => tensorToGrayPixels(new Float32Array(10)), CanvasRenderError);
  assert.throws(
    () => drawTensorToCanvas({}, new Float32Array(1024), { displaySize: 0 }),
    /displaySize/,
  );
});
