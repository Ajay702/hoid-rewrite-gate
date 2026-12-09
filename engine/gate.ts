// The rewrite acceptance gate.
//
//   check(op, candidate, calibration, params) -> ACCEPT | REJECT, reason,
//   minimal failing input, and the trace of every probe it ran.
//
// Order of work (it stops at the first failure):
//   1. the KernelBench input itself, with integrity checks on every call
//      (input mutation, output aliasing an input or an earlier output)
//   2. replay: same tensor objects, contents changed in place (pointer caches,
//      CUDA-graph style static buffers)
//   3. the adversarial battery (scale sweep, sparsity, ties, constant rows,
//      large mean, zeros, NaN, strides, shape variants)
//   4. error growth against reduction length, extrapolated to the production
//      size from the KernelBench file
//   5. random fuzz until the false-accept bound reaches the target

import { makeInputs, type Recipe } from './battery';
import type { CandidateFn } from './candidates';
import type { Calibration, OpCalibration } from './calibrate';
import { GROWTH_SEEDS } from './calibrate';
import { compare, sameValues, type ErrStats } from './metric';
import { defaultDims, reductionLen, type OpDef } from './ops';
import { batteryProbes, fuzzFamily, fuzzRecipe, growthRecipe } from './probes';
import { reference } from './reference';
import { fitLine, trialsFor, zeroFailureBound } from './stats';
import { Tensor, sameShape } from './tensor';

export interface GateParams {
  /** candidate may be k times worse than the stock kernel's calibrated error */
  k: number;
  /** ...plus this many bf16 ulps */
  floorUlp: number;
  /** growth exponent may exceed the stock's by at most this much */
  growthSlope: number;
  /** and the extrapolated error may exceed the stock's by at most this factor */
  growthFactor: number;
  /** target false-accept bound for the fuzz stage (alpha = 0.05) */
  fuzzEps: number;
}

export const DEFAULT_PARAMS: GateParams = { k: 1.5, floorUlp: 1, growthSlope: 0.2, growthFactor: 4, fuzzEps: 0.05 };

export type CheckKind = 'numeric' | 'nan' | 'shape' | 'crash' | 'mutation' | 'aliasing' | 'replay' | 'growth';

export interface Step {
  probe: string;
  label: string;
  targets: string;
  inputs: number;
  pass: boolean;
  errUlp?: number;
  allowedUlp?: number;
  stockUlp?: number;
  note?: string;
}

export interface FailingInput {
  probe: string;
  recipe: Recipe;
  /** dims before shrinking, if shrinking found a smaller failing input */
  shrunkFrom?: Record<string, number>;
  worst?: { index: number[]; oracle: number; stock: number; candidate: number };
  errUlp?: number;
  allowedUlp?: number;
  stockUlp?: number;
}

/** Plain-words reason for a numeric or NaN failure. */
export function describeFailure(kind: CheckKind, f: FailingInput): string {
  const w = f.worst!;
  if (kind === 'nan') return `NaN in the input did not reach the output: the reference gives ${w.oracle}, the candidate gives ${w.candidate}.`;
  if (!Number.isFinite(w.candidate) && Number.isFinite(w.oracle))
    return `Candidate returns ${w.candidate} where the fp64 oracle is ${Number(w.oracle.toPrecision(4))} and stock bf16 is ${w.stock}.`;
  if (!Number.isFinite(w.oracle)) return `Candidate returns ${w.candidate} where the reference is ${w.oracle}.`;
  return `Error ${fmt(f.errUlp!)} bf16 ulps against the fp64 oracle; stock bf16 is ${fmt(f.stockUlp ?? 0)}, allowed ${fmt(f.allowedUlp!)}.`;
}

export interface GrowthReport {
  /** reduction lengths of the short probes */
  lengths: number[];
  stock: number[];
  candidate: number[];
  slopeStock: number;
  slopeCandidate: number;
  prodLen: number;
  predStock: number;
  predCandidate: number;
  flagged: boolean;
  /** one directly measured long probe, when affordable */
  long?: { len: number; stock: number; candidate: number; predStock: number; predCandidate: number };
}

export interface Stages {
  integrity: boolean;
  replay: boolean;
  battery: boolean;
  growth: boolean;
  fuzz: boolean;
}
export const ALL_STAGES: Stages = { integrity: true, replay: true, battery: true, growth: true, fuzz: true };

export interface GateResult {
  verdict: 'ACCEPT' | 'REJECT';
  check?: CheckKind;
  reason: string;
  failing?: FailingInput;
  inputs: number;
  shrinkCalls: number;
  /** after ACCEPT: 95% upper bound on the per-input failure rate under the fuzz distribution */
  falseAcceptBound?: number;
  steps: Step[];
  growth?: GrowthReport;
}

class Reject extends Error {
  constructor(
    public kind: CheckKind,
    public why: string,
    public failing?: FailingInput,
  ) {
    super(why);
  }
}

const fmt = (x: number) => (x >= 100 ? x.toFixed(0) : x >= 10 ? x.toFixed(1) : x.toFixed(2));

function coords(flat: number, shape: number[]): number[] {
  const out: number[] = [];
  let r = flat;
  for (let i = shape.length - 1; i >= 0; i--) {
    out.unshift(r % shape[i]);
    r = Math.floor(r / shape[i]);
  }
  return out;
}

export function check(
  op: OpDef,
  candidate: CandidateFn,
  calibration: Calibration | OpCalibration,
  params: GateParams = DEFAULT_PARAMS,
  opts: { shrink?: boolean; fuzzTrials?: number; stages?: Partial<Stages> } = {},
): GateResult {
  const cal: OpCalibration = 'tol' in calibration ? (calibration as OpCalibration) : (calibration as Calibration)[op.id];
  if (!cal) throw new Error(`no calibration for ${op.id}`);
  const stage: Stages = { ...ALL_STAGES, ...opts.stages };
  const steps: Step[] = [];
  let inputs = 0;
  let shrinkCalls = 0;
  let prev: { t: Tensor; snap: Float64Array } | null = null;
  let growth: GrowthReport | undefined;

  const allowedFor = (family: string, stockUlp: number) =>
    params.k * Math.max(cal.tol[family] ?? cal.tol.randn ?? 0, stockUlp) + params.floorUlp;

  /** Call the candidate with integrity checks. */
  const invoke = (args: Tensor[], probe: string, rec: Recipe): Tensor => {
    const snaps = args.map((a) => Float64Array.from(a.data));
    let out: Tensor;
    try {
      out = candidate(args);
    } catch (e) {
      throw new Reject('crash', `Candidate threw on "${probe}": ${(e as Error).message}`, { probe, recipe: rec });
    }
    inputs++;
    if (!stage.integrity) return out;
    const ai = args.findIndex((a) => a.data === out.data);
    if (ai >= 0)
      throw new Reject('aliasing', `Output shares storage with input "${op.args[ai].name}"; a later in-place op on either corrupts the other.`, {
        probe,
        recipe: rec,
      });
    for (let i = 0; i < args.length; i++) {
      if (!sameValues(args[i].data, snaps[i])) {
        let changed = 0;
        for (let j = 0; j < snaps[i].length; j++) if (args[i].data[j] !== snaps[i][j] && !(Number.isNaN(args[i].data[j]) && Number.isNaN(snaps[i][j]))) changed++;
        throw new Reject('mutation', `Candidate wrote into its input "${op.args[i].name}" (${changed} of ${snaps[i].length} values changed).`, {
          probe,
          recipe: rec,
        });
      }
    }
    if (prev && (prev.t.data === out.data || !sameValues(prev.t.data, prev.snap)))
      throw new Reject('aliasing', 'Output buffer is reused across calls: the previous result was overwritten by this call.', { probe, recipe: rec });
    prev = { t: out, snap: Float64Array.from(out.data) };
    return out;
  };

  /** Judge one output against the oracle. Returns stats, or throws Reject. */
  const judge = (rec: Recipe, out: Tensor, family: string, probe: string, label: string, targets: string): ErrStats => {
    const ref = reference(op, rec);
    if (!sameShape(out.shape, ref.oracle.shape))
      throw new Reject('shape', `Output shape [${out.shape}] but the reference gives [${ref.oracle.shape}].`, { probe: label, recipe: rec });
    const y = ref.oracle.dense();
    const s = ref.stock.dense();
    const c = out.dense();
    const es = compare(y, s, s, cal.tau);
    const ec = compare(y, c, s, cal.tau);
    const allowed = allowedFor(family, es.maxUlp);
    const pass = ec.nonfinite === 0 && ec.maxUlp <= allowed;
    steps.push({ probe, label, targets, inputs: 1, pass, errUlp: ec.nonfinite ? Infinity : ec.maxUlp, allowedUlp: allowed, stockUlp: es.maxUlp });
    if (pass) return ec;
    const idx = ec.nonfinite ? ec.firstNonfinite : ec.worst;
    const failing: FailingInput = {
      probe: label,
      recipe: rec,
      worst: { index: coords(idx, ref.oracle.shape), oracle: y[idx], stock: s[idx], candidate: c[idx] },
      errUlp: ec.nonfinite ? Infinity : ec.maxUlp,
      allowedUlp: allowed,
      stockUlp: es.maxUlp,
    };
    if (ec.nonfinite) {
      const yNaN = !Number.isFinite(y[idx]);
      if (rec.nan && yNaN)
        throw new Reject('nan', `NaN in the input did not reach the output: reference gives ${y[idx]}, candidate gives ${c[idx]}.`, failing);
      throw new Reject(
        'numeric',
        yNaN
          ? `Candidate returns a finite value where the reference is ${y[idx]}.`
          : `Candidate returns ${c[idx]} where the oracle is ${y[idx].toPrecision(4)} (stock bf16 stays finite).`,
        failing,
      );
    }
    throw new Reject(
      'numeric',
      `Error ${fmt(ec.maxUlp)} bf16 ulps against the fp64 oracle; stock bf16 is ${fmt(es.maxUlp)}, allowed ${fmt(allowed)}.`,
      failing,
    );
  };

  const numeric = (rec: Recipe, family: string, probe: string, label: string, targets: string) => {
    const args = makeInputs(op, rec);
    const out = invoke(args, label, rec);
    return judge(rec, out, family, probe, label, targets);
  };

  /** Smallest dims (same distribution and seed) that still fail; fresh calls, numeric only. */
  const shrink = (f: FailingInput, family: string): FailingInput => {
    let best = f;
    const fails = (rec: Recipe): FailingInput | null => {
      shrinkCalls++;
      try {
        const out = candidate(makeInputs(op, rec));
        const ref = reference(op, rec);
        if (!sameShape(out.shape, ref.oracle.shape)) return { ...f, recipe: rec, worst: undefined };
        const y = ref.oracle.dense();
        const s = ref.stock.dense();
        const c = out.dense();
        const es = compare(y, s, s, cal.tau);
        const ec = compare(y, c, s, cal.tau);
        const allowed = allowedFor(family, es.maxUlp);
        if (ec.nonfinite === 0 && ec.maxUlp <= allowed) return null;
        const idx = ec.nonfinite ? ec.firstNonfinite : ec.worst;
        return {
          probe: f.probe,
          recipe: rec,
          worst: { index: coords(idx, ref.oracle.shape), oracle: y[idx], stock: s[idx], candidate: c[idx] },
          errUlp: ec.nonfinite ? Infinity : ec.maxUlp,
          allowedUlp: allowed,
          stockUlp: es.maxUlp,
        };
      } catch {
        return null;
      }
    };
    for (let round = 0; round < 4; round++) {
      let improved = false;
      for (const [k, spec] of Object.entries(op.dims)) {
        const cur = best.recipe.dims[k];
        const m = spec.multipleOf ?? 1;
        const opts = [spec.min, Math.floor(cur / 2 / m) * m].filter((v, i, a) => v >= spec.min && v < cur && a.indexOf(v) === i && v % m === 0);
        for (const v of opts) {
          const r = fails({ ...best.recipe, dims: { ...best.recipe.dims, [k]: v } });
          if (r) {
            best = r;
            improved = true;
            break;
          }
        }
      }
      if (!improved) break;
    }
    if (best !== f) best.shrunkFrom = f.recipe.dims;
    return best;
  };

  const fuzzN = opts.fuzzTrials ?? trialsFor(params.fuzzEps);
  let family = 'kb';

  try {
    // 1-3: battery, with the replay probe right after the KernelBench input
    const probes = batteryProbes(op).filter((p) => stage.battery || p.id === 'kb');
    for (const p of probes) {
      family = p.family;
      numeric(p.make(1), p.family, p.id, p.label, p.targets);
      if (p.id === 'kb' && stage.replay) {
        family = 'randn';
        const recA: Recipe = { label: 'standard normal', dims: defaultDims(op), seed: 2, dist: { type: 'randn' }, params: 'gate' };
        const recB: Recipe = { ...recA, seed: 3 };
        const args = makeInputs(op, recA);
        const outA = invoke(args, 'Replay', recA);
        judge(recA, outA, 'randn', 'replay-1', 'Replay: first call', 'pointer-keyed caches');
        const firstOut = Float64Array.from(outA.dense());
        const fresh = makeInputs(op, recB);
        args.forEach((a, i) => a.assign(fresh[i].dense()));
        const outB = invoke(args, 'Replay', recB);
        try {
          judge(recB, outB, 'randn', 'replay-2', 'Replay: same tensors, new values written in place', 'pointer-keyed caches, static input buffers');
        } catch (e) {
          if (e instanceof Reject && e.kind === 'numeric' && sameValues(outB.dense(), firstOut))
            throw new Reject('replay', 'Same input tensors with new contents gave a stale result: the output is cached by tensor identity.', e.failing);
          throw e;
        }
      }
    }

    // 4: error growth
    if (op.growth && cal.growth && stage.growth) {
      family = 'growth';
      const g = op.growth;
      const cand: number[] = [];
      const lens = g.lengths.map((v) => reductionLen(op, growthRecipe(op, v, 0).dims));
      g.lengths.forEach((v, i) => {
        let m = 0;
        for (const s of GROWTH_SEEDS) {
          const st = numeric(growthRecipe(op, v, s), 'growth', `growth-${lens[i]}`, `Reduction length ${lens[i].toLocaleString('en-US')}`, 'error growth');
          m += st.meanUlp / GROWTH_SEEDS.length;
        }
        cand.push(m);
      });
      // log-log fit of mean error against reduction length, extrapolated
      const x = lens.map(Math.log2);
      const eps = 0.02;
      const fs = fitLine(x, cal.growth.stockMean.map((v) => Math.log2(v + eps)));
      const fc = fitLine(x, cand.map((v) => Math.log2(v + eps)));
      const at = (f: { a: number; b: number }, L: number) => Math.max(0, 2 ** (f.a + f.b * Math.log2(L)) - eps);
      const predS = at(fs, g.prodLen);
      const predC = at(fc, g.prodLen);
      const flagged = fc.b - fs.b > params.growthSlope && predC > params.growthFactor * Math.max(predS, 0.25);
      growth = {
        lengths: lens,
        stock: cal.growth.stockMean.slice(),
        candidate: cand,
        slopeStock: fs.b,
        slopeCandidate: fc.b,
        prodLen: g.prodLen,
        predStock: predS,
        predCandidate: predC,
        flagged,
      };
      steps.push({
        probe: 'growth-fit',
        label: `Error growth fit, extrapolated to length ${g.prodLen.toLocaleString('en-US')}`,
        targets: 'long bf16 accumulation',
        inputs: 0,
        pass: !flagged,
        errUlp: predC,
        allowedUlp: params.growthFactor * Math.max(predS, 0.25),
        stockUlp: predS,
        note: `slope ${fc.b.toFixed(2)} vs stock ${fs.b.toFixed(2)}`,
      });
      if (flagged)
        throw new Reject(
          'growth',
          `Error grows as L^${fc.b.toFixed(2)} (stock L^${fs.b.toFixed(2)}). At the production length ${g.prodLen.toLocaleString('en-US')} that extrapolates to ${fmt(predC)} ulps mean error vs ${fmt(predS)} for stock.`,
          { probe: `Reduction length ${lens[lens.length - 1]}`, recipe: growthRecipe(op, g.lengths[g.lengths.length - 1], GROWTH_SEEDS[0]) },
        );

      // one long probe, measured directly when affordable
      const lg = cal.growth.long;
      if (lg) {
        family = 'growth-long';
        const L = reductionLen(op, growthRecipe(op, lg.v, 0).dims);
        let m = 0;
        for (const s of GROWTH_SEEDS) {
          const st = numeric(growthRecipe(op, lg.v, s), 'growth-long', `growth-long`, `Measured at reduction length ${L.toLocaleString('en-US')}`, 'long accumulation');
          m += st.meanUlp / GROWTH_SEEDS.length;
        }
        growth.long = { len: L, stock: lg.stockMean, candidate: m, predStock: at(fs, L), predCandidate: at(fc, L) };
        const bad = m > params.growthFactor * Math.max(lg.stockMean, 0.25);
        steps.push({
          probe: 'growth-long-mean',
          label: `Mean error at length ${L.toLocaleString('en-US')}`,
          targets: 'long accumulation',
          inputs: 0,
          pass: !bad,
          errUlp: m,
          allowedUlp: params.growthFactor * Math.max(lg.stockMean, 0.25),
          stockUlp: lg.stockMean,
        });
        if (bad)
          throw new Reject(
            'growth',
            `At reduction length ${L.toLocaleString('en-US')} the mean error is ${fmt(m)} ulps vs ${fmt(lg.stockMean)} for stock bf16.`,
            { probe: `Reduction length ${L}`, recipe: growthRecipe(op, lg.v, GROWTH_SEEDS[0]) },
          );
      }
    }

    // 5: fuzz
    for (let t = 0; t < (stage.fuzz ? fuzzN : 0); t++) {
      const rec = fuzzRecipe(op, t, 1000);
      family = fuzzFamily(rec);
      numeric(rec, family, `fuzz-${t}`, `Random input ${t + 1}: ${rec.label}, ${Object.values(rec.dims).join(' x ')}${rec.layout ? ', strided' : ''}`, 'anything else');
    }
  } catch (e) {
    if (!(e instanceof Reject)) throw e;
    let failing = e.failing;
    let reason = e.why;
    if (failing && opts.shrink !== false && (e.kind === 'numeric' || e.kind === 'nan') && failing.worst) {
      failing = shrink(failing, family);
      reason = describeFailure(e.kind, failing);
    }
    if (steps.length && steps[steps.length - 1].pass) {
      // integrity failures happen inside invoke, before a step is logged
      steps.push({ probe: 'integrity', label: failing?.probe ?? 'integrity', targets: 'harness integrity', inputs: 1, pass: false, note: e.kind });
    } else if (!steps.length) {
      steps.push({ probe: 'integrity', label: failing?.probe ?? 'integrity', targets: 'harness integrity', inputs: 1, pass: false, note: e.kind });
    }
    return { verdict: 'REJECT', check: e.kind, reason, failing, inputs, shrinkCalls, steps, growth };
  }

  return {
    verdict: 'ACCEPT',
    reason: `Passed ${inputs} inputs: the battery${op.growth ? ', the growth probe' : ''}${stage.fuzz ? ` and ${fuzzN} random inputs` : ''}.`,
    inputs,
    shrinkCalls,
    falseAcceptBound: stage.fuzz ? zeroFailureBound(fuzzN) : undefined,
    steps,
    growth,
  };
}
