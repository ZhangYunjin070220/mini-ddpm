const UINT32_RANGE = 0x1_0000_0000;

function normalizeSeed(seed) {
  if (typeof seed === "bigint") {
    return Number(BigInt.asUintN(32, seed));
  }
  if (!Number.isSafeInteger(seed)) {
    throw new TypeError("seed must be a safe integer or bigint");
  }
  return seed >>> 0;
}

/**
 * Deterministic 32-bit Mulberry32 PRNG.
 *
 * This deliberately does not use Math.random. It is not intended to reproduce
 * PyTorch's torch.manual_seed stream; cross-language alignment must use the
 * fixed fixture bytes instead.
 */
export class StablePrng {
  constructor(seed) {
    this.state = normalizeSeed(seed);
    this.spareNormal = null;
  }

  nextUint32() {
    this.state = (this.state + 0x6d2b79f5) >>> 0;
    let value = this.state;
    value = Math.imul(value ^ (value >>> 15), value | 1);
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
    return (value ^ (value >>> 14)) >>> 0;
  }

  nextFloat() {
    return this.nextUint32() / UINT32_RANGE;
  }

  nextNormal() {
    if (this.spareNormal !== null) {
      const value = this.spareNormal;
      this.spareNormal = null;
      return value;
    }
    const u1 = Math.max(this.nextFloat(), 1 / UINT32_RANGE);
    const u2 = this.nextFloat();
    const radius = Math.sqrt(-2.0 * Math.log(u1));
    const angle = 2.0 * Math.PI * u2;
    this.spareNormal = Math.fround(radius * Math.sin(angle));
    return Math.fround(radius * Math.cos(angle));
  }
}

/**
 * Generate deterministic browser-side N(0,1) float32 noise.
 *
 * Same seed => same Float32Array. Different seeds => different initial states.
 * No promise is made that this equals PyTorch's RNG for the same numeric seed.
 */
export function generateGaussianNoise(seed, length = 1024) {
  if (!Number.isSafeInteger(length) || length <= 0) {
    throw new TypeError("length must be a positive safe integer");
  }
  const prng = new StablePrng(seed);
  const values = new Float32Array(length);
  for (let index = 0; index < length; index += 1) {
    values[index] = Math.fround(prng.nextNormal());
  }
  return values;
}
