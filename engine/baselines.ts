// The two checks the gate is compared with.
//
// (a) KernelBench-style: one call on the default torch.rand inputs with the
//     model's default weights, torch.allclose(candidate, reference) with
//     atol = rtol = 1e-2, reference = the same op in bf16.
// (b) KernelBench-Verified hidden transforms (arXiv 2607.16241, MIT code at
//     facebookresearch/kernel_bench_verified): D1 x1, D2 x3, D3 x0.01,
//     D4 negate, applied to the floating-point inputs; shapes fixed; same
//     tolerance; configs where the reference is NaN/Inf are dropped.

import { makeInputs, type Recipe } from './battery';
import type { CandidateFn } from './candidates';
import { allclose } from './metric';
import { defaultDims, type OpDef } from './ops';
import { runStock } from './reference';
import { Tensor, sameShape } from './tensor';

export interface BaselineResult {
  verdict: 'ACCEPT' | 'REJECT';
  reason: string;
  inputs: number;
  /** per transform for KBV */
  detail?: { name: string; pass: boolean; maxDiff: number }[];
}

const TOL = 1e-2;

export function kbRecipe(op: OpDef): Recipe {
  return { label: 'KernelBench default', dims: defaultDims(op), seed: 1, dist: { type: 'rand' }, params: 'kb' };
}

function judge(ref: Tensor, out: Tensor): { ok: boolean; maxDiff: number } {
  if (!sameShape(ref.shape, out.shape)) return { ok: false, maxDiff: Infinity };
  return allclose(ref.dense(), out.dense(), TOL, TOL);
}

export function kernelBenchAllclose(op: OpDef, candidate: CandidateFn): BaselineResult {
  const rec = kbRecipe(op);
  const args = makeInputs(op, rec);
  // KernelBench runs the reference first, then the candidate, on the same tensors
  const ref = runStock(op, args.map((a) => a.clone()));
  let out: Tensor;
  try {
    out = candidate(args);
  } catch (e) {
    return { verdict: 'REJECT', reason: `crashed: ${(e as Error).message}`, inputs: 1 };
  }
  const r = judge(ref, out);
  return r.ok
    ? { verdict: 'ACCEPT', reason: `allclose passed (max diff ${r.maxDiff.toExponential(1)})`, inputs: 1 }
    : { verdict: 'REJECT', reason: `allclose failed (max diff ${Number.isFinite(r.maxDiff) ? r.maxDiff.toExponential(1) : r.maxDiff})`, inputs: 1 };
}

const TRANSFORMS: { name: string; f: (x: number) => number }[] = [
  { name: 'D1 x1', f: (x) => x },
  { name: 'D2 x3', f: (x) => x * 3 },
  { name: 'D3 x0.01', f: (x) => x * 0.01 },
  { name: 'D4 negate', f: (x) => -x },
];

export function kernelBenchVerified(op: OpDef, candidate: CandidateFn): BaselineResult {
  const rec = kbRecipe(op);
  const base = makeInputs(op, rec);
  const detail: { name: string; pass: boolean; maxDiff: number }[] = [];
  let inputs = 0;
  for (const t of TRANSFORMS) {
    // a transform makes new tensors (x * 3 allocates); params are model weights and stay
    const args = base.map((a, i) =>
      op.args[i].role === 'input' ? new Tensor(Float64Array.from(a.dense(), (v) => (v === 0 ? 0 : t.f(v))), a.shape) : a.clone(),
    );
    const ref = runStock(op, args.map((a) => a.clone()));
    if (ref.dense().some((v) => !Number.isFinite(v))) continue; // dropped config
    let out: Tensor;
    try {
      out = candidate(args);
    } catch (e) {
      return { verdict: 'REJECT', reason: `${t.name}: crashed: ${(e as Error).message}`, inputs: inputs + 1, detail };
    }
    inputs++;
    const r = judge(ref, out);
    detail.push({ name: t.name, pass: r.ok, maxDiff: r.maxDiff });
    if (!r.ok) return { verdict: 'REJECT', reason: `${t.name} failed allclose (max diff ${Number.isFinite(r.maxDiff) ? r.maxDiff.toExponential(1) : r.maxDiff})`, inputs, detail };
  }
  return { verdict: 'ACCEPT', reason: 'passed all four transforms', inputs, detail };
}
