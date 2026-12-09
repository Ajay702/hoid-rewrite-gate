import { describe, expect, it } from 'vitest';
import { bf16, bf16Ulp } from '../engine/bf16';
import { allclose, compare } from '../engine/metric';
import { Ctx, ORACLE, STOCK } from '../engine/numerics';
import { getOp, defaultDims } from '../engine/ops';
import { makeInputs } from '../engine/battery';
import { Tensor } from '../engine/tensor';
import { fitLine, trialsFor, wilson, zeroFailureBound } from '../engine/stats';
import { erf } from '../engine/special';

describe('bf16 emulation', () => {
  it('rounds to nearest even', () => {
    expect(bf16(1 + 2 ** -9)).toBe(1); // halfway, ties to even
    expect(bf16(1 + 3 * 2 ** -9)).toBe(1 + 2 ** -7); // halfway, ties to even (up)
    expect(bf16(1 + 2 ** -8 + 2 ** -12)).toBe(1 + 2 ** -7); // above halfway
    expect(bf16(3.140625)).toBe(3.140625);
  });
  it('keeps NaN and infinities', () => {
    expect(Number.isNaN(bf16(NaN))).toBe(true);
    expect(bf16(Infinity)).toBe(Infinity);
    expect(bf16(-Infinity)).toBe(-Infinity);
  });
  it('ulp spacing', () => {
    expect(bf16Ulp(1)).toBe(2 ** -7);
    expect(bf16Ulp(300)).toBe(2);
  });
});

describe('error metric', () => {
  it('is zero for identical outputs and counts NaN mismatches', () => {
    const y = Float64Array.from([1, 2, NaN, 4]);
    expect(compare(y, y).maxUlp).toBe(0);
    const c = Float64Array.from([1, 2, 0, 4]);
    expect(compare(y, c).nonfinite).toBe(1);
  });
  it('measures in bf16 ulps', () => {
    const y = Float64Array.from([1, 1, 1]);
    const c = Float64Array.from([1 + 2 ** -7, 1, 1]);
    expect(compare(y, c).maxUlp).toBeCloseTo(1, 10);
  });
  it('skips elements where the stock kernel itself overflowed', () => {
    const y = Float64Array.from([1, 2]);
    const s = Float64Array.from([1, Infinity]);
    const c = Float64Array.from([1, NaN]);
    expect(compare(y, c, s).nonfinite).toBe(0);
    expect(compare(y, c, s).skipped).toBe(1);
  });
  it('allclose follows torch semantics', () => {
    const r = Float64Array.from([1, 100]);
    expect(allclose(r, Float64Array.from([1.015, 100.5]), 1e-2, 1e-2).ok).toBe(true);
    expect(allclose(r, Float64Array.from([1.03, 100]), 1e-2, 1e-2).ok).toBe(false);
    expect(allclose(r, Float64Array.from([NaN, 100]), 1e-2, 1e-2).ok).toBe(false);
  });
});

describe('oracle and stock', () => {
  it('erf matches reference values', () => {
    expect(erf(0.5)).toBeCloseTo(0.5204998778130465, 14);
    expect(erf(3)).toBeCloseTo(0.9999779095030014, 14);
    expect(erf(-1)).toBeCloseTo(-0.8427007929497149, 14);
  });
  it('stock bf16 matmul is within ~1 ulp of the fp64 oracle', () => {
    const op = getOp('L1-02');
    const rec = { label: 't', dims: defaultDims(op), seed: 5, dist: { type: 'randn' as const } };
    const y = op.forward(new Ctx(ORACLE), makeInputs(op, rec), rec.dims).dense();
    const sc = new Ctx(STOCK);
    const s = sc.finalize(op.forward(sc, makeInputs(op, rec), rec.dims)).dense();
    const e = compare(y, s);
    expect(e.maxUlp).toBeGreaterThan(0);
    expect(e.maxUlp).toBeLessThan(1.5);
  });
  it('non-contiguous views read the same logical values', () => {
    const t = new Tensor(Float64Array.from([1, 2, 3, 4, 5, 6]), [2, 3]);
    const n = t.toNonContiguous();
    expect(n.isContiguous).toBe(false);
    expect(Array.from(n.dense())).toEqual([1, 2, 3, 4, 5, 6]);
  });
  it('NaN propagates through the oracle like PyTorch', () => {
    const op = getOp('L1-19');
    const x = new Tensor(Float64Array.from([NaN, -1, 2]), [1, 3]);
    const y = op.forward(new Ctx(ORACLE), [x], { B: 1, D: 3 }).dense();
    expect(Number.isNaN(y[0])).toBe(true);
    expect(y[1]).toBe(0);
  });
});

describe('statistics', () => {
  it('Wilson interval', () => {
    const [lo, hi] = wilson(99, 100);
    expect(lo).toBeCloseTo(0.9455, 3);
    expect(hi).toBeCloseTo(0.9982, 3);
  });
  it('zero-failure bound', () => {
    expect(trialsFor(0.05)).toBe(59);
    expect(zeroFailureBound(59)).toBeLessThanOrEqual(0.05);
  });
  it('line fit', () => {
    const f = fitLine([1, 2, 3], [3, 5, 7]);
    expect(f.b).toBeCloseTo(2);
    expect(f.a).toBeCloseTo(1);
  });
});
