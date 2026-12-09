// Runs the reference op as the float64 oracle and as stock bf16, with a cache:
// recipes are deterministic, so every candidate of the same op shares them.

import { makeInputs, type Recipe } from './battery';
import { inferDims } from './candidates';
import { Ctx, ORACLE, STOCK } from './numerics';
import type { OpDef } from './ops';
import type { Tensor } from './tensor';

export interface RefOut {
  oracle: Tensor;
  stock: Tensor;
}

const cache = new Map<string, RefOut>();
const MAX_ENTRIES = 50_000;

export function recipeKey(op: OpDef, rec: Recipe): string {
  return `${op.id}|${JSON.stringify(rec.dims)}|${rec.seed}|${JSON.stringify(rec.dist)}|${rec.layout ?? ''}|${rec.nan ? 1 : 0}|${rec.params ?? 'gate'}`;
}

export function runOracle(op: OpDef, args: Tensor[]): Tensor {
  const c = new Ctx(ORACLE);
  return op.forward(c, args, inferDims(op, args));
}

export function runStock(op: OpDef, args: Tensor[]): Tensor {
  const c = new Ctx(STOCK);
  return c.finalize(op.forward(c, args, inferDims(op, args)));
}

export function reference(op: OpDef, rec: Recipe): RefOut {
  const k = recipeKey(op, rec);
  const hit = cache.get(k);
  if (hit) return hit;
  const out = { oracle: runOracle(op, makeInputs(op, rec)), stock: runStock(op, makeInputs(op, rec)) };
  if (cache.size > MAX_ENTRIES) cache.clear();
  cache.set(k, out);
  return out;
}

export function clearReferenceCache(): void {
  cache.clear();
}
