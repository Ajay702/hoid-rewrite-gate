// bfloat16 / float32 emulation on top of JS doubles.
// Values are stored as float64 but rounded to what the target dtype can hold.

const f32 = new Float32Array(1);
const u32 = new Uint32Array(f32.buffer);

/** Round to float32 (round-to-nearest-even). */
export const fp32 = Math.fround;

/** Round to bfloat16 (round-to-nearest-even), keeping NaN and +-Inf. */
export function bf16(x: number): number {
  f32[0] = x;
  const u = u32[0];
  if ((u & 0x7f800000) === 0x7f800000) return f32[0]; // Inf / NaN pass through
  const lsb = (u >>> 16) & 1;
  u32[0] = ((u + 0x7fff + lsb) >>> 0) & 0xffff0000;
  return f32[0];
}

/** bf16 unit roundoff: half the gap between 1 and the next bf16 value. */
export const BF16_U = 2 ** -8;

/** Spacing between adjacent bf16 values around |x| (normal range). */
export function bf16Ulp(x: number): number {
  const a = Math.abs(x);
  if (a === 0 || !Number.isFinite(a)) return 2 ** -133;
  const e = Math.floor(Math.log2(a));
  return 2 ** Math.max(e - 7, -133);
}

export function roundArray(a: Float64Array, round: (x: number) => number): Float64Array {
  for (let i = 0; i < a.length; i++) a[i] = round(a[i]);
  return a;
}
