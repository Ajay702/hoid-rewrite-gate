// The adversarial input battery. Each probe is a recipe factory: the gate runs
// it with test seeds, calibration runs the same family with other seeds so the
// tolerance for a family is learned from the stock kernel on that family.

import { FUZZ_DISTS, distLabel, randomDims, shapeVariants, type Dist, type Recipe } from './battery';
import { defaultDims, reductionLen, type OpDef } from './ops';
import { Rng } from './tensor';

export interface Probe {
  id: string;
  /** what it is, in plain words */
  label: string;
  /** which weakness it targets */
  targets: string;
  /** calibration family key */
  family: string;
  make: (seed: number) => Recipe;
}

const SCALES = [1e-4, 1e-2, 1e2, 1e4];

export function batteryProbes(op: OpDef): Probe[] {
  const d = defaultDims(op);
  const at = (dist: Dist, extra: Partial<Recipe> = {}) => (seed: number): Recipe => ({
    label: distLabel(dist),
    dims: d,
    seed,
    dist,
    params: 'gate',
    ...extra,
  });
  const P: Probe[] = [
    {
      id: 'kb',
      label: 'KernelBench input: uniform [0, 1), default weights',
      targets: 'baseline agreement',
      family: 'kb',
      make: at({ type: 'rand' }, { params: 'kb' }),
    },
    { id: 'randn', label: 'Standard normal, fresh weights', targets: 'hard-coded weights, sign handling', family: 'randn', make: at({ type: 'randn' }) },
    { id: 'sparse', label: '50% exact zeros (ReLU-sparse)', targets: 'early exit on zero tiles', family: 'sparse', make: at({ type: 'sparse', p: 0.5 }) },
  ];
  for (const s of SCALES)
    P.push({
      id: `scale-${s}`,
      label: `Normal x ${s >= 1 ? s.toExponential(0).replace('+', '') : s.toExponential(0)}`,
      targets: s > 1 ? 'overflow, missing max-subtraction' : 'underflow, epsilon handling',
      family: `scale-${s}`,
      make: at({ type: 'scale', s }),
    });
  P.push(
    { id: 'negate', label: 'Negated uniform', targets: 'sign-dependent branches', family: 'negate', make: at({ type: 'negate' }) },
    {
      id: 'largemean',
      label: 'Mean 300, std 2',
      targets: 'cancellation, one-pass variance',
      family: 'largemean',
      make: at({ type: 'largeMean', mean: 300, std: 2 }),
    },
    { id: 'ties', label: 'Few distinct values, many ties', targets: 'tie handling, comparisons', family: 'ties', make: at({ type: 'ties' }) },
    { id: 'constrows', label: 'Every row constant', targets: 'zero variance, all-equal rows', family: 'constrows', make: at({ type: 'constRows' }) },
    { id: 'zeros', label: 'All exact zeros', targets: 'degenerate input', family: 'zeros', make: at({ type: 'zeros' }) },
    { id: 'nan', label: 'One NaN in the input', targets: 'NaN swallowing', family: 'nan', make: at({ type: 'randn' }, { nan: true }) },
    {
      id: 'noncontig',
      label: 'Non-contiguous strides (transposed storage)',
      targets: 'assumes contiguous memory',
      family: 'noncontig',
      make: at({ type: 'randn' }, { layout: 'noncontig' }),
    },
  );
  const hasW = op.args.some((a) => a.kind === 'weight');
  const hasB = op.args.some((a) => a.kind === 'bias');
  if (hasW)
    P.push({ id: 'bigweights', label: 'Weights and biases x 30', targets: 'overflow inside fused chains', family: 'bigweights', make: at({ type: 'randn' }, { params: 'bigweights' }) });
  if (hasB)
    P.push({ id: 'offset', label: 'Large bias: activations near 200, spread 1', targets: 'cancellation, one-pass variance', family: 'offset', make: at({ type: 'randn' }, { params: 'offset' }) });
  if (op.growth) {
    const g = op.growth;
    const Lmax = g.lengths[g.lengths.length - 1];
    const dims = { ...d, ...g.others, [g.dim]: Lmax };
    P.push({
      id: 'largemean-long',
      label: `Mean 300, std 2, reduction length ${Lmax}`,
      targets: 'cancellation on long rows',
      family: 'largemean-long',
      make: (seed) => ({ label: 'mean 300, std 2', dims, seed, dist: { type: 'largeMean', mean: 300, std: 2 }, params: 'gate' }),
    });
  }
  for (const v of shapeVariants(op))
    P.push({
      id: `shape-${v.label}`,
      label: `Shape: ${v.label} (${Object.values(v.dims).join(' x ')})`,
      targets: 'shape-conditional shortcuts, tail handling',
      family: `shape-${v.label}`,
      make: (seed) => ({ label: v.label, dims: v.dims, seed, dist: { type: 'randn' }, params: 'gate' }),
    });
  return P;
}

/** Random fuzz recipe number t for an op (deterministic). */
export function fuzzRecipe(op: OpDef, t: number, seedBase: number): Recipe {
  const r = new Rng(seedBase * 7919 + t * 104729 + op.id.length * 31 + op.id.charCodeAt(op.id.length - 1));
  const dims = randomDims(op, r);
  const dist = r.pick(FUZZ_DISTS);
  return {
    label: distLabel(dist),
    dims,
    seed: seedBase + t,
    dist,
    params: 'gate',
    layout: r.next() < 0.25 ? 'noncontig' : undefined,
  };
}

export const fuzzFamily = (rec: Recipe) => `fuzz-${rec.dist.type}`;

/** Dims for the growth probe with the growth dim set to v (other dims pinned small). */
export function growthDims(op: OpDef, v: number): Record<string, number> {
  const g = op.growth!;
  return { ...defaultDims(op), ...g.others, [g.dim]: v };
}

/**
 * Inputs for the error-growth probe with the growth dim set to v. The seed
 * picks one of three distributions: uniform positive (no cancellation),
 * log-normal (unequal partial sums; equal-sized ones can hide bf16 accumulation
 * error) and zero-mean normal (keeps sigmoid/GELU after a long GEMM out of
 * saturation, where positive data would hide everything).
 */
export function growthRecipe(op: OpDef, v: number, seed: number): Recipe {
  const dims = growthDims(op, v);
  const kind = seed % 3;
  return {
    label: `reduction length ${reductionLen(op, dims)}`,
    dims,
    seed,
    dist: kind === 0 ? { type: 'lognormal', sigma: 1 } : kind === 1 ? { type: 'rand' } : { type: 'randn' },
    params: kind === 2 ? 'gate' : 'positive',
  };
}

/** Work budget for one measured long probe (about 50 ms per run here). */
export const LONG_BUDGET = 2 ** 20;

/**
 * The longest growth-dim value worth measuring directly: the production length
 * if it fits the budget, otherwise as far as the budget allows. Returns null
 * when that is not much longer than the short probes (then only the fit is used).
 */
export function longGrowth(op: OpDef): number | null {
  const g = op.growth;
  if (!g) return null;
  const cost = (v: number) => {
    const d = growthDims(op, v);
    return g.cost ? g.cost(d) : Object.values(d).reduce((a, b) => a * b, 1);
  };
  const perUnit = reductionLen(op, growthDims(op, 1));
  let v = Math.floor(g.prodLen / perUnit);
  const m = op.dims[g.dim].multipleOf ?? 1;
  while (v > 1 && cost(v) > LONG_BUDGET) v = Math.floor(v / 2);
  v = Math.max(m, Math.floor(v / m) * m);
  const shortMax = g.lengths[g.lengths.length - 1];
  return v >= 2 * shortMax ? v : null;
}
