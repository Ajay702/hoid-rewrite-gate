// Error measured in bf16 ulps against the float64 oracle.
//
// For element i the scale is max(|y_i|, tau * rms(y)): elements that are tiny
// relative to the rest of the tensor (cancellation, softmax tails) are judged
// in absolute terms, everything else relative to its own magnitude. Dividing by
// the bf16 spacing at that scale turns the error into "ulps", so 0.5 means
// correctly rounded and the stock kernel usually sits between 0.5 and 2.

import { bf16Ulp } from './bf16';

export const TAU = 1e-2;

export interface ErrStats {
  /** max error over comparable elements, in bf16 ulps */
  maxUlp: number;
  /** mean error over comparable elements, in bf16 ulps */
  meanUlp: number;
  /** flat index of the worst element (-1 if none) */
  worst: number;
  /** elements where finiteness disagrees with the oracle */
  nonfinite: number;
  /** first element where finiteness disagrees (-1 if none) */
  firstNonfinite: number;
  /** elements skipped because the stock kernel itself overflowed there */
  skipped: number;
}

function rmsFinite(y: Float64Array): number {
  let s = 0;
  let n = 0;
  for (let i = 0; i < y.length; i++) {
    const v = y[i];
    if (Number.isFinite(v)) {
      s += v * v;
      n++;
    }
  }
  return n ? Math.sqrt(s / n) : 0;
}

/**
 * Compare `c` with the oracle `y`. `stock` (optional) marks elements where the
 * stock kernel is non-finite but the oracle is finite: the stock op overflowed,
 * so no candidate is held to a stricter standard there.
 */
export function compare(y: Float64Array, c: Float64Array, stock?: Float64Array, tau = TAU): ErrStats {
  const floor = tau * rmsFinite(y);
  let maxUlp = 0;
  let sum = 0;
  let n = 0;
  let worst = -1;
  let nonfinite = 0;
  let firstNonfinite = -1;
  let skipped = 0;
  for (let i = 0; i < y.length; i++) {
    const yo = y[i];
    const ci = c[i];
    if (!Number.isFinite(yo)) {
      // NaN must stay NaN, +-Inf must keep its sign
      const ok = Number.isNaN(yo) ? Number.isNaN(ci) || !Number.isFinite(ci) : ci === yo || Number.isNaN(ci);
      if (!ok) {
        nonfinite++;
        if (firstNonfinite < 0) firstNonfinite = i;
      }
      continue;
    }
    if (stock && !Number.isFinite(stock[i])) {
      skipped++;
      continue;
    }
    if (!Number.isFinite(ci)) {
      nonfinite++;
      if (firstNonfinite < 0) firstNonfinite = i;
      continue;
    }
    const scale = Math.max(Math.abs(yo), floor);
    const e = scale === 0 ? (ci === 0 ? 0 : Infinity) : Math.abs(ci - yo) / bf16Ulp(scale);
    sum += e;
    n++;
    if (e > maxUlp || worst < 0) {
      if (e > maxUlp) maxUlp = e;
      if (worst < 0 || e >= maxUlp) worst = i;
    }
  }
  return { maxUlp, meanUlp: n ? sum / n : 0, worst, nonfinite, firstNonfinite, skipped };
}

/** torch.allclose(c, ref, atol, rtol) with equal_nan=False. */
export function allclose(ref: Float64Array, c: Float64Array, atol: number, rtol: number): { ok: boolean; maxDiff: number; worst: number } {
  let ok = true;
  let maxDiff = 0;
  let worst = -1;
  for (let i = 0; i < ref.length; i++) {
    const r = ref[i];
    const v = c[i];
    const d = Math.abs(v - r);
    const pass = d <= atol + rtol * Math.abs(r) || (r === v && Number.isFinite(r));
    if (!pass) {
      if (ok) worst = i;
      ok = false;
    }
    const dd = Number.isNaN(d) ? Infinity : d;
    if (dd > maxDiff) {
      maxDiff = dd;
      if (ok) worst = i;
    }
  }
  return { ok, maxDiff, worst };
}

/** Bitwise equality that treats NaN == NaN. */
export function sameValues(a: Float64Array, b: Float64Array): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    const x = a[i];
    const y = b[i];
    if (x !== y && !(Number.isNaN(x) && Number.isNaN(y))) return false;
  }
  return true;
}
