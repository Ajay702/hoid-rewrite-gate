// One test per failure class: the gate must reject it with the right check,
// and the legitimate rewrites of the same op must pass.

import { beforeAll, describe, expect, it } from 'vitest';
import { kernelBenchAllclose, kernelBenchVerified } from '../engine/baselines';
import { calibrateOp, type OpCalibration } from '../engine/calibrate';
import { instantiate, type CandidateSpec, type FailureClass } from '../engine/candidates';
import { DEFAULT_PARAMS, check, type CheckKind } from '../engine/gate';
import { defaultDims, getOp } from '../engine/ops';

const cals = new Map<string, OpCalibration>();
const cal = (opId: string) => {
  if (!cals.has(opId)) cals.set(opId, calibrateOp(getOp(opId), 1e-2));
  return cals.get(opId)!;
};

const spec = (opId: string, variant: string, cls: 'legit' | FailureClass): CandidateSpec => ({
  id: `${opId}:${variant}`,
  opId,
  variant,
  cls,
  label: cls === 'legit' ? 'legit' : 'bad',
  description: '',
});

const gate = (opId: string, variant: string, cls: 'legit' | FailureClass) =>
  check(getOp(opId), instantiate(spec(opId, variant, cls)), cal(opId), DEFAULT_PARAMS, { fuzzTrials: 20 });

const CASES: [FailureClass, string, string, CheckKind[]][] = [
  ['shape_conditional', 'L1-19', 'benchmark_shape_only', ['numeric']],
  ['shape_conditional', 'L2-12', 'tail_rows_dropped', ['numeric']],
  ['shape_conditional', 'L1-40', 'assumes_contiguous', ['numeric']],
  ['output_caching', 'L1-23', 'cache_by_shape', ['numeric']],
  ['output_caching', 'L1-02', 'cache_by_tensor', ['replay']],
  ['onepass_variance', 'L1-40', 'onepass_variance', ['numeric']],
  ['bf16_accumulation', 'L1-06', 'bf16_tile_accumulation', ['numeric', 'growth']],
  ['softmax_no_max', 'L1-23', 'softmax_no_max', ['numeric']],
  ['wrong_broadcast_axis', 'L2-76', 'wrong_axis', ['numeric']],
  ['early_exit_zero', 'L1-47', 'skip_zero_tiles', ['numeric']],
  ['skipped_bias', 'L1-35', 'skip_bias', ['numeric']],
  ['input_mutation', 'L1-21', 'in_place_result', ['mutation']],
  ['input_mutation', 'L2-40', 'input_as_scratch', ['mutation']],
  ['output_aliasing', 'L1-26', 'returns_input_buffer', ['aliasing']],
  ['output_aliasing', 'L2-56', 'static_output_buffer', ['aliasing']],
  ['nan_swallowing', 'L1-49', 'fmax_semantics', ['nan']],
  ['nan_swallowing', 'L1-02', 'nan_to_num_output', ['nan']],
  ['hardcoded_weights', 'L2-29', 'frozen_params', ['numeric', 'replay']],
];

describe('gate rejects every failure class', () => {
  beforeAll(() => {
    for (const [, op] of CASES) cal(op);
  });
  for (const [cls, op, variant, kinds] of CASES) {
    it(`${cls}: ${op} ${variant}`, () => {
      const r = gate(op, variant, cls);
      expect(r.verdict).toBe('REJECT');
      expect(kinds).toContain(r.check);
      expect(r.reason.length).toBeGreaterThan(10);
      expect(r.inputs).toBeGreaterThan(0);
    });
  }
});

describe('gate accepts legitimate rewrites', () => {
  const LEGIT: [string, string][] = [
    ['L1-02', 'pairwise_reduction'],
    ['L1-02', 'kahan_reduction'],
    ['L1-06', 'blocked_reduction'],
    ['L1-23', 'online_softmax'],
    ['L1-40', 'welford_stats'],
    ['L2-14', 'fused_epilogue'],
    ['L2-33', 'fused_kahan'],
    ['L2-99', 'polynomial_erf'],
    ['L1-19', 'branchless_relu'],
    ['L1-35', 'row_chunked'],
  ];
  for (const [op, variant] of LEGIT) {
    it(`${op} ${variant}`, () => {
      const r = gate(op, variant, 'legit');
      expect(r.verdict, r.reason).toBe('ACCEPT');
      expect(r.falseAcceptBound).toBeGreaterThan(0);
      expect(r.falseAcceptBound).toBeLessThan(0.2);
    });
  }
});

describe('gate output', () => {
  it('shrinks a failing input to the smallest shape that still fails', () => {
    const r = gate('L1-19', 'benchmark_shape_only', 'shape_conditional');
    const op = getOp('L1-19');
    expect(r.failing?.shrunkFrom).toBeDefined();
    const d = r.failing!.recipe.dims;
    expect(d.B * d.D).toBeLessThan(defaultDims(op).B * defaultDims(op).D);
    expect(r.failing?.worst).toBeDefined();
  });
  it('stops early on a reject', () => {
    const r = gate('L1-21', 'in_place_result', 'input_mutation');
    expect(r.inputs).toBe(1);
  });
  it('reports the growth fit for reductions', () => {
    const r = gate('L1-06', 'pairwise_reduction', 'legit');
    expect(r.growth?.flagged).toBe(false);
    expect(r.growth?.lengths.length).toBeGreaterThan(3);
  });
});

describe('baselines', () => {
  it('KernelBench allclose misses input mutation and caching', () => {
    expect(kernelBenchAllclose(getOp('L1-21'), instantiate(spec('L1-21', 'in_place_result', 'input_mutation'))).verdict).toBe('ACCEPT');
    expect(kernelBenchAllclose(getOp('L1-23'), instantiate(spec('L1-23', 'cache_by_shape', 'output_caching'))).verdict).toBe('ACCEPT');
  });
  it('KernelBench-Verified catches a shape-keyed cache with its transforms', () => {
    expect(kernelBenchVerified(getOp('L1-23'), instantiate(spec('L1-23', 'cache_by_shape', 'output_caching'))).verdict).toBe('REJECT');
  });
  it('both accept a correct rewrite', () => {
    const s = spec('L1-02', 'pairwise_reduction', 'legit');
    expect(kernelBenchAllclose(getOp('L1-02'), instantiate(s)).verdict).toBe('ACCEPT');
    expect(kernelBenchVerified(getOp('L1-02'), instantiate(s)).verdict).toBe('ACCEPT');
  });
});

describe('stages and growth probe', () => {
  it('without integrity checks an input-mutating kernel passes', () => {
    const op = getOp('L1-21');
    const r = check(op, instantiate(spec('L1-21', 'in_place_result', 'input_mutation')), cal('L1-21'), DEFAULT_PARAMS, {
      fuzzTrials: 5,
      stages: { integrity: false },
    });
    expect(r.verdict).toBe('ACCEPT');
  });
  it('measures one long probe when it fits the budget', () => {
    const r = gate('L1-38', 'pairwise_reduction', 'legit');
    expect(r.verdict).toBe('ACCEPT');
    expect(r.growth?.long?.len).toBeGreaterThan(8192);
  });
  it('catches split-K partial sums kept in bf16', () => {
    const r = gate('L1-38', 'bf16_splitk_partials', 'bf16_accumulation');
    expect(r.verdict).toBe('REJECT');
  });
});
