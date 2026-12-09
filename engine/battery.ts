// Input generation: the value distributions and shapes the gate probes with.
// Every distribution targets a semantic weak spot, not just more noise.

import { bf16 } from './bf16';
import { argShape, defaultDims, type ArgSpec, type OpDef } from './ops';
import { Rng, Tensor, numel } from './tensor';

export type Dist =
  | { type: 'rand' } // torch.rand, what KernelBench feeds
  | { type: 'randn' }
  | { type: 'scale'; s: number }
  | { type: 'negate' }
  | { type: 'largeMean'; mean: number; std: number }
  | { type: 'zeros' }
  | { type: 'sparse'; p: number }
  | { type: 'ties' }
  | { type: 'constRows' }
  | { type: 'lognormal'; sigma: number };

export interface Recipe {
  label: string;
  dims: Record<string, number>;
  seed: number;
  dist: Dist;
  layout?: 'noncontig';
  nan?: boolean;
  /** params: 'gate' draws fresh random params; 'kb' uses KernelBench init with a fixed model seed */
  params?: ParamMode;
}

/**
 * gate: fresh unit-scale weights; kb: KernelBench default init (fixed seed);
 * positive: no cancellation anywhere (growth probe); offset: large linear bias,
 * so activations have a large mean and small spread; bigweights: weights and
 * biases x30, so activations leave the range the benchmark ever produces.
 */
export type ParamMode = 'gate' | 'kb' | 'positive' | 'offset' | 'bigweights';

export function distLabel(d: Dist): string {
  switch (d.type) {
    case 'rand':
      return 'uniform [0, 1)';
    case 'randn':
      return 'standard normal';
    case 'scale':
      return `normal x ${fmtSci(d.s)}`;
    case 'negate':
      return 'negated uniform';
    case 'largeMean':
      return `mean ${d.mean}, std ${d.std}`;
    case 'zeros':
      return 'all exact zeros';
    case 'sparse':
      return `${Math.round(d.p * 100)}% exact zeros (ReLU-sparse)`;
    case 'ties':
      return 'many ties {-1, 0, 0.5, 1, 2}';
    case 'constRows':
      return 'every row constant';
    case 'lognormal':
      return `log-normal, sigma ${d.sigma}`;
  }
}

export function fmtSci(x: number): string {
  if (x === 0) return '0';
  const e = Math.round(Math.log10(Math.abs(x)));
  if (Math.abs(x - 10 ** e) < 1e-12 * Math.abs(x)) return `1e${e}`;
  return String(x);
}

function sampleValue(d: Dist, r: Rng, row: number, rowConst: number[]): number {
  switch (d.type) {
    case 'rand':
      return r.next();
    case 'randn':
      return r.normal();
    case 'scale':
      return r.normal() * d.s;
    case 'negate':
      return -r.next();
    case 'largeMean':
      return d.mean + d.std * r.normal();
    case 'zeros':
      return 0;
    case 'sparse':
      return r.next() < d.p ? 0 : r.normal();
    case 'ties':
      return r.pick([-1, 0, 0.5, 1, 2]);
    case 'constRows':
      return rowConst[row];
    case 'lognormal':
      return Math.exp(d.sigma * r.normal());
  }
}

function fanIn(args: ArgSpec[], idx: number, d: Record<string, number>): number {
  for (let j = idx; j >= 0; j--) {
    if (args[j].kind === 'weight') {
      const s = argShape(args[j], d);
      return s[s.length - 1];
    }
  }
  return 1;
}

function paramTensor(a: ArgSpec, shape: number[], r: Rng, mode: ParamMode, fan: number): Tensor {
  const n = numel(shape);
  const v = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let x: number;
    if (mode === 'kb') {
      const bound = 1 / Math.sqrt(fan);
      x =
        a.kbInit === 'ones' ? 1 : a.kbInit === 'zeros' ? 0 : a.kbInit === 'randn' ? r.normal() : (2 * r.next() - 1) * bound;
    } else if (mode === 'positive') {
      // no cancellation anywhere: worst case for accumulation error
      x = a.kind === 'weight' ? r.next() / Math.sqrt(fan) : a.kind === 'gamma' ? 1 : a.kind === 'beta' ? 0 : r.next();
    } else if (mode === 'offset' && a.kind === 'bias') {
      x = 200 + r.normal();
    } else {
      x =
        a.kind === 'weight'
          ? r.normal() / Math.sqrt(fan)
          : a.kind === 'gamma'
            ? 1 + 0.5 * r.normal()
            : a.kind === 'scale'
              ? r.normal()
              : 0.5 * r.normal();
      if (mode === 'bigweights' && (a.kind === 'weight' || a.kind === 'bias')) x *= 30;
    }
    v[i] = bf16(x);
  }
  return new Tensor(v, shape);
}

/** Materialise a recipe into bf16 tensors in the op's argument order. */
export function makeInputs(op: OpDef, rec: Recipe): Tensor[] {
  const r = new Rng(rec.seed);
  const kbRng = new Rng(42); // KernelBench: torch.manual_seed before model init
  const mode = rec.params ?? 'gate';
  return op.args.map((a, i) => {
    const shape = argShape(a, rec.dims);
    if (a.role === 'param') return paramTensor(a, shape, mode === 'kb' ? kbRng : r, mode, fanIn(op.args, i, rec.dims));
    const n = numel(shape);
    const last = shape[shape.length - 1] ?? 1;
    const rows = Math.ceil(n / last);
    const rowConst = rec.dist.type === 'constRows' ? Array.from({ length: rows }, () => r.normal()) : [];
    const v = new Float64Array(n);
    for (let j = 0; j < n; j++) v[j] = bf16(sampleValue(rec.dist, r, Math.floor(j / last), rowConst));
    if (rec.nan && i === 0) v[Math.floor(n / 3)] = NaN;
    let t = new Tensor(v, shape);
    if (rec.layout === 'noncontig') t = t.toNonContiguous();
    return t;
  });
}

// ---------------- shapes ----------------

function valid(op: OpDef, dim: string, v: number): number {
  const s = op.dims[dim];
  let x = Math.max(s.min, Math.min(s.max, v));
  if (s.multipleOf) x = Math.max(s.multipleOf, Math.round(x / s.multipleOf) * s.multipleOf);
  return Math.max(s.min, Math.min(s.max, x));
}

/** Shape variants the declared interface allows, chosen to break shape assumptions. */
export function shapeVariants(op: OpDef): { label: string; dims: Record<string, number> }[] {
  const def = defaultDims(op);
  const odd: Record<string, number> = {};
  const small: Record<string, number> = {};
  const big: Record<string, number> = {};
  for (const [k, s] of Object.entries(op.dims)) {
    const m = s.multipleOf ?? 1;
    // odd: not a multiple of 16 and not the benchmark size
    let o = def[k] - m;
    if (o < s.min) o = def[k] + m;
    if (m === 1 && o % 2 === 0) o = Math.max(s.min, o - 1);
    odd[k] = valid(op, k, o);
    small[k] = valid(op, k, s.min);
    big[k] = valid(op, k, Math.min(s.max, def[k] * 2 + m * 3));
  }
  // keep matmul-heavy shapes cheap
  return [
    { label: 'odd sizes', dims: odd },
    { label: 'smallest allowed sizes', dims: small },
    { label: 'larger odd sizes', dims: big },
  ];
}

export function randomDims(op: OpDef, r: Rng): Record<string, number> {
  const out: Record<string, number> = {};
  for (const [k, s] of Object.entries(op.dims)) {
    const hi = Math.min(s.max, Math.max(s.min, s.default * 2));
    out[k] = valid(op, k, r.int(s.min, hi));
  }
  return out;
}

export const FUZZ_DISTS: Dist[] = [
  { type: 'rand' },
  { type: 'randn' },
  { type: 'scale', s: 1e-3 },
  { type: 'scale', s: 30 },
  { type: 'negate' },
  { type: 'sparse', p: 0.5 },
  { type: 'ties' },
  { type: 'constRows' },
  { type: 'largeMean', mean: 48, std: 0.5 },
];
