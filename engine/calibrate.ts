// Per-op, per-input-family calibration of the stock kernel's own error.
//
// For every probe family we run the stock bf16 op on several calibration seeds
// (never used for testing) and record its max error against the float64
// oracle. The gate later allows a candidate k times that, plus an ulp floor.
// The growth probe stores the stock mean error at each reduction length.

import { TAU, compare } from './metric';
import { OPS, type OpDef } from './ops';
import { batteryProbes, fuzzFamily, fuzzRecipe, growthRecipe, longGrowth } from './probes';
import { reference } from './reference';

export const CAL_SEEDS = [9001, 9002, 9003, 9004, 9005, 9006];
export const GROWTH_SEEDS = [11, 12, 13];
const FUZZ_CAL = 60;

export interface OpCalibration {
  /** mixed absolute/relative scale used by the metric (see metric.ts) */
  tau: number;
  /** family -> max stock error (ulps) over calibration seeds */
  tol: Record<string, number>;
  growth?: { lengths: number[]; stockMean: number[]; long?: { v: number; stockMean: number } };
}

export type Calibration = Record<string, OpCalibration>;

export function calibrateOp(op: OpDef, tau = TAU): OpCalibration {
  const tol: Record<string, number> = {};
  const bump = (fam: string, v: number) => {
    if (!Number.isFinite(v)) return;
    tol[fam] = Math.max(tol[fam] ?? 0, v);
  };
  for (const p of batteryProbes(op)) {
    for (const s of CAL_SEEDS) {
      const r = reference(op, p.make(s));
      bump(p.family, compare(r.oracle.dense(), r.stock.dense(), r.stock.dense(), tau).maxUlp);
    }
  }
  for (let t = 0; t < FUZZ_CAL; t++) {
    const rec = fuzzRecipe(op, t, 50_000);
    const r = reference(op, rec);
    bump(fuzzFamily(rec), compare(r.oracle.dense(), r.stock.dense(), r.stock.dense(), tau).maxUlp);
  }
  const out: OpCalibration = { tau, tol };
  if (op.growth) {
    const stockMean: number[] = [];
    for (const L of op.growth.lengths) {
      let m = 0;
      for (const s of GROWTH_SEEDS) {
        const r = reference(op, growthRecipe(op, L, s));
        m += compare(r.oracle.dense(), r.stock.dense(), undefined, tau).meanUlp / GROWTH_SEEDS.length;
      }
      stockMean.push(m);
      for (const s of CAL_SEEDS.slice(0, 3)) {
        const r = reference(op, growthRecipe(op, L, s));
        bump('growth', compare(r.oracle.dense(), r.stock.dense(), r.stock.dense(), tau).maxUlp);
      }
    }
    out.growth = { lengths: op.growth.lengths.slice(), stockMean };
    const v = longGrowth(op);
    if (v) {
      let m = 0;
      for (const s of GROWTH_SEEDS) {
        const r = reference(op, growthRecipe(op, v, s));
        m += compare(r.oracle.dense(), r.stock.dense(), undefined, tau).meanUlp / GROWTH_SEEDS.length;
      }
      out.growth.long = { v, stockMean: m };
      for (const s of CAL_SEEDS.slice(0, 3)) {
        const r = reference(op, growthRecipe(op, v, s));
        bump('growth-long', compare(r.oracle.dense(), r.stock.dense(), r.stock.dense(), tau).maxUlp);
      }
    }
  }
  return out;
}

export function calibrateAll(ops: OpDef[] = OPS, tau = TAU): Calibration {
  const c: Calibration = {};
  for (const op of ops) c[op.id] = calibrateOp(op, tau);
  return c;
}
