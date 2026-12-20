export const IMAGE_ELEMENT_COUNT = 1024;

export class DdimError extends Error {
  constructor(message) {
    super(message);
    this.name = "DdimError";
  }
}

function assertImageTensor(value, name) {
  if (!(value instanceof Float32Array) || value.length !== IMAGE_ELEMENT_COUNT) {
    throw new DdimError(
      `${name} must be Float32Array(${IMAGE_ELEMENT_COUNT}), got ` +
        `${value?.constructor?.name ?? typeof value}(${value?.length ?? "?"})`,
    );
  }
}

function assertAlphaBar(value, name) {
  if (!Number.isFinite(value) || value <= 0 || value > 1) {
    throw new DdimError(`${name} must be in (0, 1], got ${value}`);
  }
}

export function clampFloat32(tensor, minimum = -1, maximum = 1) {
  assertImageTensor(tensor, "tensor");
  if (!(minimum < maximum)) {
    throw new DdimError("minimum must be smaller than maximum");
  }
  const result = new Float32Array(tensor.length);
  for (let index = 0; index < tensor.length; index += 1) {
    const value = tensor[index];
    result[index] = Math.fround(
      Math.min(maximum, Math.max(minimum, value)),
    );
  }
  return result;
}

/**
 * One deterministic DDIM transition for eta=0.
 *
 * x0_hat = (x_t - sqrt(1 - alpha_bar_t) * epsilon_hat) / sqrt(alpha_bar_t)
 * x_s    = sqrt(alpha_bar_s) * x0_hat + sqrt(1 - alpha_bar_s) * epsilon_hat
 *
 * eta=0 contains no stochastic transfer term.
 */
export function ddimStepEta0({
  xT,
  epsilonHat,
  alphaBarT,
  alphaBarS,
}) {
  assertImageTensor(xT, "xT");
  assertImageTensor(epsilonHat, "epsilonHat");
  assertAlphaBar(alphaBarT, "alphaBarT");
  assertAlphaBar(alphaBarS, "alphaBarS");
  // t -> s moves toward t=0, where alpha_bar is larger.
  if (alphaBarS < alphaBarT) {
    throw new DdimError("alphaBarS must not be smaller than alphaBarT");
  }

  const alphaT = Math.fround(alphaBarT);
  const alphaS = Math.fround(alphaBarS);
  const sqrtAlphaT = Math.fround(Math.sqrt(alphaT));
  const sqrtAlphaS = Math.fround(Math.sqrt(alphaS));
  const sqrtOneMinusT = Math.fround(Math.sqrt(Math.fround(1 - alphaT)));
  const sqrtOneMinusS = Math.fround(Math.sqrt(Math.fround(1 - alphaS)));
  const output = new Float32Array(xT.length);

  for (let index = 0; index < xT.length; index += 1) {
    const epsilon = epsilonHat[index];
    const noiseScaledT = Math.fround(sqrtOneMinusT * epsilon);
    const numerator = Math.fround(xT[index] - noiseScaledT);
    const x0Hat = Math.fround(numerator / sqrtAlphaT);
    const x0Term = Math.fround(sqrtAlphaS * x0Hat);
    const noiseTerm = Math.fround(sqrtOneMinusS * epsilon);
    output[index] = Math.fround(x0Term + noiseTerm);
  }
  return output;
}

/**
 * Run deterministic DDIM reverse sampling with a caller-provided noise model.
 *
 * The callback must implement:
 *   predictNoise(xT: Float32Array, timestep: number) => Promise<Float32Array>
 *
 * This module never adds stochastic DDIM noise. The final tensor is clamped to
 * [-1, 1] to match the existing Python ddim_sample result.
 */
export async function sampleDDIM({
  predictNoise,
  schedule,
  initialNoise,
  numSteps,
  onProgress = null,
}) {
  if (typeof predictNoise !== "function") {
    throw new DdimError("predictNoise must be a function");
  }
  if (!schedule || typeof schedule.getTimesteps !== "function") {
    throw new DdimError("schedule must be parsed by parseSchedule");
  }
  assertImageTensor(initialNoise, "initialNoise");
  const timesteps = schedule.getTimesteps(numSteps);
  if (timesteps.length < 2) {
    throw new DdimError("DDIM schedule must contain at least two time points");
  }
  const transitions = timesteps.length - 1;
  const timestepArray = Array.from(timesteps);
  let current = new Float32Array(initialNoise);
  const started = performance.now();

  if (onProgress) {
    onProgress({
      completed: 0,
      total: transitions,
      percent: 0,
      timestep: timestepArray[0],
      nextTimestep: null,
      phase: "start",
    });
  }

  for (let index = 0; index < transitions; index += 1) {
    const timestep = timestepArray[index];
    const nextTimestep = timestepArray[index + 1];
    const epsilonHat = await predictNoise(current, timestep);
    assertImageTensor(epsilonHat, "predicted noise");
    if (!epsilonHat.every(Number.isFinite)) {
      throw new DdimError(
        `model returned non-finite noise at timestep ${timestep}`,
      );
    }
    current = ddimStepEta0({
      xT: current,
      epsilonHat,
      alphaBarT: schedule.alphaBar[timestep],
      alphaBarS: schedule.alphaBar[nextTimestep],
    });
    if (onProgress) {
      const completed = index + 1;
      onProgress({
        completed,
        total: transitions,
        percent: (completed / transitions) * 100,
        timestep,
        nextTimestep,
        phase: completed === transitions ? "complete" : "transition",
      });
    }
  }

  return {
    tensor: clampFloat32(current, -1, 1),
    unclampedTensor: current,
    shape: Object.freeze([1, 1, 32, 32]),
    transitions,
    timesteps: timestepArray,
    elapsedMs: performance.now() - started,
    eta: 0,
  };
}
