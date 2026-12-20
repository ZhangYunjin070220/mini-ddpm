import {
  createOnnxInputs,
  extractPredictedNoise,
} from "./onnxInputs.js";
import { sampleDDIM } from "./ddim.js";

/**
 * Execute one real ONNX Runtime WebGPU forward and return predicted_noise.
 */
export async function runOnnxDenoiserStep({
  ort,
  session,
  sessionInterface,
  xTensor,
  timestep,
  classLabel = null,
}) {
  const feeds = createOnnxInputs({
    ort,
    session,
    sessionInterface,
    xTensor,
    timestep,
    classLabel,
  });
  const result = await session.run(feeds);
  return extractPredictedNoise(result, sessionInterface);
}

/**
 * Run the JavaScript eta=0 DDIM loop with an already loaded WebGPU session.
 */
export async function sampleWithWebGpuModel({
  ort,
  loadedModel,
  schedule,
  initialNoise,
  numSteps,
  classLabel = null,
  onProgress = null,
}) {
  const sampling = await sampleDDIM({
    schedule,
    initialNoise,
    numSteps,
    onProgress,
    predictNoise: (xTensor, timestep) =>
      runOnnxDenoiserStep({
        ort,
        session: loadedModel.session,
        sessionInterface: loadedModel.sessionInterface,
        xTensor,
        timestep,
        classLabel,
      }),
  });
  return {
    ...sampling,
    modelKind: loadedModel.modelKind,
    providerEvidence: loadedModel.providerEvidence,
  };
}
