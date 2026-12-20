export const DEFAULT_STEP_COUNTS = Object.freeze([10, 20, 50, 200]);

export class ScheduleError extends Error {
  constructor(message) {
    super(message);
    this.name = "ScheduleError";
  }
}

/**
 * PyTorch's `torch.round` uses round-to-nearest with ties to even.
 * JavaScript's Math.round rounds positive ties toward +Infinity, so we
 * implement the same tie-breaking behavior explicitly.
 */
export function roundHalfToEven(value) {
  if (!Number.isFinite(value)) {
    throw new ScheduleError(`cannot round non-finite value: ${value}`);
  }
  const lower = Math.floor(value);
  const fraction = value - lower;
  if (fraction < 0.5) {
    return lower;
  }
  if (fraction > 0.5) {
    return lower + 1;
  }
  return lower % 2 === 0 ? lower : lower + 1;
}

function validateSequence(sequence, expectedLength, numTimesteps, label) {
  if (sequence.length !== expectedLength) {
    throw new ScheduleError(
      `${label} must have ${expectedLength} time points, got ${sequence.length}`,
    );
  }
  if (sequence[0] !== numTimesteps - 1 || sequence.at(-1) !== 0) {
    throw new ScheduleError(
      `${label} must start at ${numTimesteps - 1} and end at 0`,
    );
  }
  for (let index = 0; index < sequence.length; index += 1) {
    if (!Number.isInteger(sequence[index])) {
      throw new ScheduleError(`${label} contains a non-integer time point`);
    }
    if (index > 0 && sequence[index] >= sequence[index - 1]) {
      throw new ScheduleError(
        `${label} must be strictly decreasing without duplicates`,
      );
    }
  }
}

/**
 * Reproduce Python `make_sampling_timesteps`.
 *
 * For numSteps >= 2, numSteps is the number of time points and the reverse
 * loop performs numSteps - 1 transitions. numSteps=1 is the Python special
 * case that returns the two time points [999, 0] for one direct transition.
 */
export function makeSamplingTimesteps(numSteps, numTimesteps = 1000) {
  if (!Number.isInteger(numSteps)) {
    throw new ScheduleError("numSteps must be an integer");
  }
  if (!Number.isInteger(numTimesteps) || numTimesteps < 2) {
    throw new ScheduleError("numTimesteps must be an integer >= 2");
  }
  if (numSteps < 1 || numSteps > numTimesteps) {
    throw new ScheduleError(
      `numSteps must be in [1, ${numTimesteps}], got ${numSteps}`,
    );
  }
  if (numSteps === 1) {
    return Int32Array.from([numTimesteps - 1, 0]);
  }

  const unique = [];
  const start = numTimesteps - 1;
  const span = start;
  for (let index = 0; index < numSteps; index += 1) {
    const raw = start - (span * index) / (numSteps - 1);
    const value = roundHalfToEven(raw);
    if (unique.length === 0 || unique.at(-1) !== value) {
      unique.push(value);
    }
  }
  validateSequence(unique, unique.length, numTimesteps, `schedule(${numSteps})`);
  return Int32Array.from(unique);
}

function validateCachedSequence(sequence, numSteps, numTimesteps) {
  const expectedLength = numSteps === 1 ? 2 : numSteps;
  validateSequence(sequence, expectedLength, numTimesteps, `sampling_timesteps.${numSteps}`);
  return Int32Array.from(sequence);
}

export function parseSchedule(payload) {
  if (!payload || typeof payload !== "object") {
    throw new ScheduleError("schedule payload must be an object");
  }
  const numTimesteps = Number(payload.T);
  if (!Number.isInteger(numTimesteps) || numTimesteps < 2) {
    throw new ScheduleError(`invalid T: ${payload.T}`);
  }
  if (payload.alpha_bar_dtype !== "float32") {
    throw new ScheduleError("alpha_bar_dtype must be float32");
  }
  if (!Array.isArray(payload.alpha_bar) || payload.alpha_bar.length !== numTimesteps) {
    throw new ScheduleError(
      `alpha_bar must contain exactly ${numTimesteps} values`,
    );
  }
  const alphaBar = Float32Array.from(payload.alpha_bar);
  for (const value of alphaBar) {
    if (!Number.isFinite(value) || value <= 0 || value > 1) {
      throw new ScheduleError("alpha_bar values must be finite and in (0, 1]");
    }
  }

  const rawTimesteps = payload.sampling_timesteps ?? {};
  const samplingTimesteps = {};
  for (const [key, sequence] of Object.entries(rawTimesteps)) {
    const stepCount = Number(key);
    if (!Number.isInteger(stepCount) || stepCount <= 0) {
      throw new ScheduleError(`invalid sampling step key: ${key}`);
    }
    if (!Array.isArray(sequence)) {
      throw new ScheduleError(`sampling_timesteps.${key} must be an array`);
    }
    samplingTimesteps[String(stepCount)] = validateCachedSequence(
      sequence,
      stepCount,
      numTimesteps,
    );
  }

  return {
    schemaVersion: payload.schema_version,
    T: numTimesteps,
    numTimesteps,
    betaStart: payload.beta_start,
    betaEnd: payload.beta_end,
    dtype: payload.dtype,
    byteOrder: payload.byte_order,
    alphaBar,
    samplingStepSemantics: payload.sampling_step_semantics,
    samplingTimesteps,
    getTimesteps(numSteps) {
      const key = String(numSteps);
      if (samplingTimesteps[key]) {
        return new Int32Array(samplingTimesteps[key]);
      }
      return makeSamplingTimesteps(numSteps, numTimesteps);
    },
  };
}

export async function fetchSchedule(url, { fetchImpl = globalThis.fetch } = {}) {
  if (typeof fetchImpl !== "function") {
    throw new ScheduleError("fetch is unavailable");
  }
  const response = await fetchImpl(url);
  if (!response.ok) {
    throw new ScheduleError(
      `failed to load schedule: HTTP ${response.status} ${response.statusText}`,
    );
  }
  return parseSchedule(await response.json());
}
