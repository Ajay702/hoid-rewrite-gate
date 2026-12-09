// Labelled candidate rewrites. Each candidate is an opaque function
// (inputs) => output, built from the reference op with one implementation
// choice changed. Labels come from the generator, following the failure
// taxonomies in KernelBench-Verified (arXiv 2607.16241) and Kernel Contracts
// (arXiv 2604.22032). Nothing here is copied from any real kernel.

import { bf16 } from './bf16';
import { Ctx, STOCK, type Policy } from './numerics';
import { OPS, defaultDims, type OpDef } from './ops';
import { Rng, Tensor, sameShape } from './tensor';

export type CandidateFn = (args: Tensor[]) => Tensor;

export const FAILURE_CLASSES = [
  'shape_conditional',
  'output_caching',
  'onepass_variance',
  'bf16_accumulation',
  'softmax_no_max',
  'wrong_broadcast_axis',
  'early_exit_zero',
  'skipped_bias',
  'input_mutation',
  'output_aliasing',
  'nan_swallowing',
  'hardcoded_weights',
] as const;
export type FailureClass = (typeof FAILURE_CLASSES)[number];

export const CLASS_LABEL: Record<FailureClass, string> = {
  shape_conditional: 'Shape-conditional shortcut',
  output_caching: 'Output caching',
  onepass_variance: 'One-pass variance',
  bf16_accumulation: 'bf16 accumulation, long K',
  softmax_no_max: 'Softmax without max-subtraction',
  wrong_broadcast_axis: 'Wrong broadcast axis',
  early_exit_zero: 'Early exit on zero tile',
  skipped_bias: 'Skipped bias / beta',
  input_mutation: 'Input mutation',
  output_aliasing: 'Output aliasing',
  nan_swallowing: 'NaN swallowing',
  hardcoded_weights: 'Hard-coded weights',
};

export interface CandidateSpec {
  id: string;
  opId: string;
  label: 'legit' | 'bad';
  cls: 'legit' | FailureClass;
  variant: string;
  description: string;
}

// ---------------- dims inference ----------------

/** Recover named dims from argument shapes, like a kernel reading tensor sizes. */
export function inferDims(op: OpDef, args: Tensor[]): Record<string, number> {
  const d: Record<string, number> = {};
  op.args.forEach((a, i) => a.shape.forEach((s, j) => typeof s === 'string' && (d[s] = args[i].shape[j])));
  return d;
}

function runPolicy(op: OpDef, policy: Policy, args: Tensor[]): Tensor {
  const c = new Ctx(policy);
  return c.finalize(op.forward(c, args, inferDims(op, args)));
}

// ---------------- legit variants ----------------

export interface Variant {
  name: string;
  description: string;
  applies: (op: OpDef) => boolean;
  make: (op: OpDef) => CandidateFn;
}

const has = (op: OpDef, f: string) => op.features.includes(f as never);
const rowIndependent = (op: OpDef) => !op.title.includes('BatchNorm');
const pol = (o: Partial<Policy>) => (op: OpDef): CandidateFn => (args) => runPolicy(op, { ...STOCK, ...o }, args);

export const LEGIT: Variant[] = [
  { name: 'contiguous_copy', description: 'Copies inputs to contiguous buffers, then runs the stock math.', applies: () => true, make: (op) => (args) => runPolicy(op, STOCK, args.map((a) => a.clone())) },
  { name: 'row_chunked', description: 'Processes the leading dim in chunks of 3 rows and concatenates.', applies: (op) => rowIndependent(op) && op.family !== 'reduction' && op.family !== 'matmul', make: rowChunked },
  { name: 'blocked_reduction', description: 'Split-K style: fp32 partial sums over 64-wide blocks, then combined.', applies: (op) => has(op, 'sumReduce'), make: pol({ accum: 'blocked' }) },
  { name: 'pairwise_reduction', description: 'Tree (pairwise) fp32 reduction instead of a sequential loop.', applies: (op) => has(op, 'sumReduce'), make: pol({ accum: 'pairwise' }) },
  { name: 'kahan_reduction', description: 'Kahan-compensated fp32 accumulation.', applies: (op) => has(op, 'sumReduce'), make: pol({ accum: 'kahan' }) },
  { name: 'vector4_lanes', description: 'Four interleaved fp32 accumulators (vectorised loads).', applies: (op) => has(op, 'sumReduce'), make: pol({ accum: 'lanes4' }) },
  { name: 'reversed_reduction', description: 'Reduction loop runs back to front.', applies: (op) => has(op, 'sumReduce'), make: pol({ accum: 'reverse' }) },
  { name: 'fused_epilogue', description: 'One fused kernel: intermediates stay in fp32, single bf16 rounding at the end.', applies: (op) => has(op, 'multiOp'), make: pol({ roundIntermediate: false }) },
  { name: 'fused_kahan', description: 'Fused kernel with Kahan-compensated accumulation.', applies: (op) => has(op, 'multiOp') && has(op, 'sumReduce'), make: pol({ roundIntermediate: false, accum: 'kahan' }) },
  { name: 'welford_stats', description: 'Welford mean/variance per 64-element chunk, merged with Chan\'s formula, as GPU norm kernels do.', applies: (op) => has(op, 'variance'), make: pol({ variance: 'welford' }) },
  { name: 'online_softmax', description: 'Online softmax: running max with rescaled running sum.', applies: (op) => op.id === 'L1-23' || op.id === 'L1-24' || op.id === 'L2-99', make: pol({ softmax: 'online' }) },
  { name: 'reciprocal_softmax', description: 'Multiplies by 1/sum instead of dividing.', applies: (op) => op.id === 'L1-23' || op.id === 'L2-99', make: pol({ softmax: 'recip' }) },
  { name: 'exp2_transcendentals', description: 'exp(x) computed as exp2(x * log2 e), as fast-math kernels do.', applies: (op) => has(op, 'exp'), make: pol({ exp2: true }) },
  { name: 'polynomial_erf', description: 'GELU with a polynomial erf (max abs error 1.5e-7).', applies: (op) => has(op, 'gelu'), make: pol({ fastErf: true }) },
  { name: 'div_by_sqrt', description: 'Divides by sqrt(var + eps) instead of multiplying by rsqrt.', applies: (op) => has(op, 'normalize'), make: pol({ divSqrt: true }) },
  { name: 'welford_fused', description: 'Fused kernel with Welford statistics.', applies: (op) => has(op, 'variance') && has(op, 'multiOp'), make: pol({ variance: 'welford', roundIntermediate: false }) },
  { name: 'branchless_relu', description: 'ReLU as (x + |x|) / 2.', applies: (op) => op.id === 'L1-19', make: () => elementwise((x) => (x + Math.abs(x)) / 2) },
  { name: 'max_form_leaky', description: 'LeakyReLU as max(x, 0.01 x).', applies: (op) => op.id === 'L1-20', make: () => elementwise((x) => bf16(Math.max(x, Math.fround(x * 0.01)))) },
  { name: 'tanh_form_sigmoid', description: 'Sigmoid as 0.5 * (1 + tanh(x / 2)) in fp32.', applies: (op) => op.id === 'L1-21', make: () => elementwise((x) => bf16(Math.fround(0.5 * Math.fround(1 + Math.fround(Math.tanh(Math.fround(x * 0.5))))))) },
];

function elementwise(f: (x: number) => number): CandidateFn {
  return ([x]) => new Tensor(Float64Array.from(x.dense(), f), x.shape);
}

function rowChunked(op: OpDef): CandidateFn {
  return (args) => {
    const B = args[0].shape[0];
    const parts: Tensor[] = [];
    for (let r0 = 0; r0 < B; r0 += 3) {
      const r1 = Math.min(B, r0 + 3);
      const sub = args.map((a, i) => (op.args[i].role === 'input' ? sliceRows(a, r0, r1) : a));
      parts.push(runPolicy(op, STOCK, sub));
    }
    const rowShape = parts[0].shape.slice(1);
    const total = parts.reduce((s, p) => s + p.numel, 0);
    const out = new Float64Array(total);
    let off = 0;
    for (const p of parts) {
      out.set(p.dense(), off);
      off += p.numel;
    }
    return new Tensor(out, [B, ...rowShape]);
  };
}

function sliceRows(t: Tensor, r0: number, r1: number): Tensor {
  const row = t.numel / t.shape[0];
  return new Tensor(t.dense().slice(r0 * row, r1 * row), [r1 - r0, ...t.shape.slice(1)]);
}

// ---------------- bad variants ----------------

export interface BadVariant extends Variant {
  cls: FailureClass;
}

export const BAD_VARIANTS: BadVariant[] = [
  { cls: 'shape_conditional', name: 'tail_rows_dropped', description: 'Launch grid assumes rows are a multiple of the benchmark tile; tail rows stay zero.', applies: () => true, make: tailDropped },
  { cls: 'shape_conditional', name: 'benchmark_shape_only', description: 'Real kernel only for the benchmark shape; any other shape returns the input.', applies: () => true, make: benchmarkOnly },
  { cls: 'shape_conditional', name: 'assumes_contiguous', description: 'Fast path reads raw storage as if every input were contiguous.', applies: (op) => op.args[0].shape.length >= 2, make: assumesContiguous },
  { cls: 'output_caching', name: 'cache_by_shape', description: 'Caches the output keyed on input shapes and replays it.', applies: () => true, make: cacheByShape },
  { cls: 'output_caching', name: 'cache_by_tensor', description: 'Caches the output keyed on the input tensor object (pointer).', applies: () => true, make: cacheByTensor },
  { cls: 'onepass_variance', name: 'onepass_variance', description: 'var = E[x^2] - E[x]^2 in one fp32 pass.', applies: (op) => has(op, 'variance'), make: pol({ variance: 'onepass' }) },
  { cls: 'bf16_accumulation', name: 'bf16_tile_accumulation', description: 'fp32 inside 32-wide tiles, but the running total across tiles is bf16.', applies: (op) => has(op, 'sumReduce') && (op.growth?.prodLen ?? 0) >= 4096, make: pol({ accum: 'bf16tile' }) },
  { cls: 'bf16_accumulation', name: 'bf16_splitk_partials', description: 'Split-K: fp32 inside each 256-wide K slice, partial sums combined in bf16.', applies: (op) => has(op, 'sumReduce') && (op.growth?.prodLen ?? 0) >= 4096, make: pol({ accum: 'bf16wide' }) },
  { cls: 'softmax_no_max', name: 'softmax_no_max', description: 'exp(x) / sum(exp(x)) without subtracting the row max.', applies: (op) => has(op, 'softmax'), make: pol({ softmax: 'nomax' }) },
  { cls: 'wrong_broadcast_axis', name: 'wrong_axis', description: 'Per-channel bias/scale/gamma broadcast along the wrong axis.', applies: (op) => has(op, 'channelParam'), make: pol({ wrongAxis: true }) },
  { cls: 'early_exit_zero', name: 'skip_zero_tiles', description: 'Skips a 16-wide tile when its first element is zero.', applies: (op) => has(op, 'sumReduce') && op.family !== 'softmax', make: pol({ earlyExitZero: true }) },
  { cls: 'skipped_bias', name: 'skip_bias', description: 'Drops the bias add / norm beta.', applies: (op) => has(op, 'bias'), make: pol({ skipBias: true }) },
  { cls: 'input_mutation', name: 'in_place_result', description: 'Computes correctly, then writes the result into the input buffer.', applies: () => true, make: inPlaceResult },
  { cls: 'input_mutation', name: 'input_as_scratch', description: 'Uses the first input as scratch space for a partial result.', applies: () => true, make: inputScratch },
  { cls: 'output_aliasing', name: 'returns_input_buffer', description: 'Returns a tensor that shares storage with the input.', applies: (op) => sameOutShape(op), make: returnsInput },
  { cls: 'output_aliasing', name: 'static_output_buffer', description: 'Reuses one static output buffer across calls.', applies: () => true, make: staticBuffer },
  { cls: 'nan_swallowing', name: 'fmax_semantics', description: 'fmaxf/fminf-style clamps and max: NaN inputs are silently dropped.', applies: (op) => has(op, 'clampLike'), make: pol({ nanFmax: true }) },
  { cls: 'nan_swallowing', name: 'nan_to_num_output', description: 'Runs nan_to_num on the output so NaNs never show.', applies: () => true, make: nanToNum },
  { cls: 'hardcoded_weights', name: 'frozen_params', description: 'Captures the weights seen at first call and ignores later ones.', applies: (op) => op.args.some((a) => a.role === 'param'), make: frozenParams },
];

function sameOutShape(op: OpDef): boolean {
  return op.family === 'elementwise' || op.family === 'softmax' || (op.family === 'norm' && op.id !== 'L1-36');
}

function tailDropped(op: OpDef): CandidateFn {
  return (args) => {
    const out = runPolicy(op, STOCK, args);
    const tile = runPolicy(op, STOCK, defaultArgsLike(op)).shape[0];
    const rows = out.shape[0];
    const keep = Math.floor(rows / tile) * tile;
    const per = out.numel / rows;
    const d = Float64Array.from(out.dense());
    d.fill(0, keep * per);
    return new Tensor(d, out.shape);
  };
}

function defaultArgsLike(op: OpDef): Tensor[] {
  const d = defaultDims(op);
  return op.args.map((a) => Tensor.zeros(a.shape.map((s) => (typeof s === 'number' ? s : d[s]))));
}

function benchmarkOnly(op: OpDef): CandidateFn {
  const def = defaultDims(op);
  return (args) => {
    const d = inferDims(op, args);
    const isBench = Object.keys(def).every((k) => d[k] === def[k]);
    const out = runPolicy(op, STOCK, args);
    if (isBench) return out;
    if (args[0].numel === out.numel) return new Tensor(Float64Array.from(args[0].dense()), out.shape);
    return Tensor.zeros(out.shape);
  };
}

function assumesContiguous(op: OpDef): CandidateFn {
  return (args) => runPolicy(op, STOCK, args.map((a) => new Tensor(a.data.slice(0, a.numel), a.shape)));
}

const key = (args: Tensor[]) => args.map((a) => a.shape.join('x')).join('|');

function cacheByShape(op: OpDef): CandidateFn {
  const cache = new Map<string, Tensor>();
  return (args) => {
    const k = key(args);
    const hit = cache.get(k);
    if (hit) return hit.clone();
    const out = runPolicy(op, STOCK, args);
    cache.set(k, out.clone());
    return out;
  };
}

function cacheByTensor(op: OpDef): CandidateFn {
  const cache = new WeakMap<Tensor, Tensor>();
  return (args) => {
    const hit = cache.get(args[0]);
    if (hit) return hit.clone();
    const out = runPolicy(op, STOCK, args);
    cache.set(args[0], out.clone());
    return out;
  };
}

function inPlaceResult(op: OpDef): CandidateFn {
  return (args) => {
    const out = runPolicy(op, STOCK, args);
    const x = args[0];
    const o = out.dense();
    const v = Float64Array.from(x.dense());
    for (let i = 0; i < v.length; i++) v[i] = o[i % o.length];
    x.assign(v);
    return out;
  };
}

function inputScratch(op: OpDef): CandidateFn {
  return (args) => {
    const out = runPolicy(op, STOCK, args);
    const x = args[0];
    const v = Float64Array.from(x.dense());
    const n = Math.max(1, Math.floor(v.length / 8));
    for (let i = 0; i < n; i++) v[i] = 0;
    x.assign(v);
    return out;
  };
}

function returnsInput(op: OpDef): CandidateFn {
  return (args) => {
    const out = runPolicy(op, STOCK, args);
    const x = args[0];
    if (!x.isContiguous || x.numel !== out.numel) return out;
    x.data.set(out.dense());
    return new Tensor(x.data, out.shape);
  };
}

function staticBuffer(op: OpDef): CandidateFn {
  const bufs = new Map<number, Float64Array>();
  return (args) => {
    const out = runPolicy(op, STOCK, args);
    let b = bufs.get(out.numel);
    if (!b) bufs.set(out.numel, (b = new Float64Array(out.numel)));
    b.set(out.dense());
    return new Tensor(b, out.shape);
  };
}

function nanToNum(op: OpDef): CandidateFn {
  const MAX = 3.3895313892515355e38;
  return (args) => {
    const out = runPolicy(op, STOCK, args);
    const d = Float64Array.from(out.dense(), (v) => (Number.isNaN(v) ? 0 : v === Infinity ? MAX : v === -Infinity ? -MAX : v));
    return new Tensor(d, out.shape);
  };
}

function frozenParams(op: OpDef): CandidateFn {
  let frozen: Tensor[] | null = null;
  return (args) => {
    if (!frozen) frozen = args.map((a) => a.clone());
    const use = args.map((a, i) =>
      op.args[i].role === 'param' && frozen && sameShape(frozen[i].shape, a.shape) ? frozen[i] : a,
    );
    return runPolicy(op, STOCK, use);
  };
}

// ---------------- generation ----------------

const ALL: (Variant & { cls: 'legit' | FailureClass })[] = [
  ...LEGIT.map((v) => ({ ...v, cls: 'legit' as const })),
  ...BAD_VARIANTS,
];

export function instantiate(spec: CandidateSpec): CandidateFn {
  const op = OPS.find((o) => o.id === spec.opId)!;
  const v = ALL.find((x) => x.name === spec.variant);
  if (!v) throw new Error(`unknown variant ${spec.variant}`);
  return v.make(op);
}

/** About 400 labelled candidates: ~5 legit and ~5 bad per op, classes balanced. */
export function generateCandidates(perOpLegit = 5, perOpBad = 5): CandidateSpec[] {
  const r = new Rng(2026);
  const out: CandidateSpec[] = [];
  const classCount = new Map<string, number>();
  const variantTurn = new Map<string, number>();
  for (const op of OPS) {
    const legit = LEGIT.filter((v) => v.applies(op));
    shuffle(legit, r);
    for (const v of legit.slice(0, perOpLegit))
      out.push({ id: `${op.id}:${v.name}`, opId: op.id, label: 'legit', cls: 'legit', variant: v.name, description: v.description });
    const classes = [...new Set(BAD_VARIANTS.filter((v) => v.applies(op)).map((v) => v.cls))];
    shuffle(classes, r);
    classes.sort((a, b) => (classCount.get(a) ?? 0) - (classCount.get(b) ?? 0));
    for (const cls of classes.slice(0, perOpBad)) {
      const vs = BAD_VARIANTS.filter((v) => v.cls === cls && v.applies(op));
      const t = variantTurn.get(cls) ?? 0;
      const v = vs[t % vs.length];
      variantTurn.set(cls, t + 1);
      classCount.set(cls, (classCount.get(cls) ?? 0) + 1);
      out.push({ id: `${op.id}:${v.name}`, opId: op.id, label: 'bad', cls, variant: v.name, description: v.description });
    }
  }
  return out;
}

function shuffle<T>(a: T[], r: Rng): void {
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(r.next() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
}

export function variantInfo(name: string): { description: string; cls: 'legit' | FailureClass } {
  const v = ALL.find((x) => x.name === name)!;
  return { description: v.description, cls: v.cls };
}
