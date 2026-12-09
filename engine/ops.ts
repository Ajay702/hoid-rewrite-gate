// 40 reference ops ported from KernelBench level 1 and level 2 (MIT,
// github.com/ScalingIntelligence/KernelBench; originals vendored in
// data/kernelbench/). Each forward() follows the PyTorch forward line by line,
// so running it under the stock Ctx rounds exactly where eager PyTorch would.
// Shapes are reduced for a CPU; the interface spec records which dims may vary
// and the production reduction length from the KernelBench file.

import type { Ctx } from './numerics';
import type { Tensor } from './tensor';

export interface DimSpec {
  default: number;
  min: number;
  max: number;
  multipleOf?: number;
}

export type KbInit = 'rand' | 'randn' | 'ones' | 'zeros' | 'linW' | 'linB';
export type ParamKind = 'weight' | 'gamma' | 'beta' | 'bias' | 'scale';

export interface ArgSpec {
  name: string;
  role: 'input' | 'param';
  shape: (string | number)[];
  kbInit: KbInit;
  kind?: ParamKind;
}

export interface GrowthSpec {
  /** dim that sets the reduction length */
  dim: string;
  lengths: number[];
  /** other dims are pinned small while probing */
  others: Record<string, number>;
  /** reduction length for a given dim value (defaults to the dim itself) */
  len?: (d: Record<string, number>) => number;
  /** production reduction length from the KernelBench file */
  prodLen: number;
  /** work for one run at these dims (default: product of all dims) */
  cost?: (d: Record<string, number>) => number;
}

export type Feature =
  | 'sumReduce' // has a sum-type reduction (dot, sum, mean, norm statistics, softmax denominator)
  | 'variance'
  | 'softmax'
  | 'bias' // a bias add or norm beta exists
  | 'channelParam' // a per-channel vector that broadcasts
  | 'clampLike' // relu / hardtanh / leaky / max / min (NaN can be dropped by fmax)
  | 'exp'
  | 'gelu'
  | 'normalize'
  | 'multiOp';

export interface OpDef {
  id: string;
  level: 1 | 2;
  kbFile: string;
  title: string;
  family: 'matmul' | 'elementwise' | 'softmax' | 'norm' | 'reduction' | 'fused';
  dims: Record<string, DimSpec>;
  args: ArgSpec[];
  growth?: GrowthSpec;
  features: Feature[];
  forward: (c: Ctx, a: Tensor[], d: Record<string, number>) => Tensor;
}

const D = (def: number, min: number, max: number, multipleOf?: number): DimSpec => ({ default: def, min, max, multipleOf });
const inp = (name: string, shape: (string | number)[]): ArgSpec => ({ name, role: 'input', shape, kbInit: 'rand' });
const par = (name: string, shape: (string | number)[], kbInit: KbInit, kind: ParamKind): ArgSpec => ({
  name,
  role: 'param',
  shape,
  kbInit,
  kind,
});
const linW = (o = 'OUT', i = 'IN', n = 'W') => par(n, [o, i], 'linW', 'weight');
const linB = (o = 'OUT', n = 'b') => par(n, [o], 'linB', 'bias');

const K_LENGTHS = [64, 128, 256, 512, 1024, 2048];
const mm = (prodLen: number, others: Record<string, number> = { M: 4, N: 4 }): GrowthSpec => ({ dim: 'K', lengths: K_LENGTHS, others, prodLen });
const l2 = (prodLen: number, extra: Record<string, number> = {}): GrowthSpec => ({
  dim: 'IN',
  lengths: K_LENGTHS,
  others: { B: 2, OUT: 8, ...extra },
  prodLen,
});

const L2_DIMS = { B: D(8, 1, 24), IN: D(128, 16, 2048), OUT: D(32, 4, 64) };

export const OPS: OpDef[] = [
  // ---------------- level 1: matmul ----------------
  {
    id: 'L1-01',
    level: 1,
    kbFile: '1_Square_matrix_multiplication_.py',
    title: 'Square matmul',
    family: 'matmul',
    dims: { N: D(32, 1, 256) },
    args: [inp('A', ['N', 'N']), inp('B', ['N', 'N'])],
    growth: { dim: 'N', lengths: [16, 32, 64, 128], others: {}, prodLen: 4096, cost: (d) => d.N ** 3 },
    features: ['sumReduce'],
    forward: (c, [A, B]) => c.matmul(A, B),
  },
  {
    id: 'L1-02',
    level: 1,
    kbFile: '2_Standard_matrix_multiplication_.py',
    title: 'Matmul',
    family: 'matmul',
    dims: { M: D(16, 1, 48), K: D(256, 1, 2048), N: D(16, 1, 48) },
    args: [inp('A', ['M', 'K']), inp('B', ['K', 'N'])],
    growth: mm(8192),
    features: ['sumReduce'],
    forward: (c, [A, B]) => c.matmul(A, B),
  },
  {
    id: 'L1-03',
    level: 1,
    kbFile: '3_Batched_matrix_multiplication.py',
    title: 'Batched matmul',
    family: 'matmul',
    dims: { Bt: D(2, 1, 4), M: D(8, 1, 24), K: D(128, 1, 2048), N: D(8, 1, 24) },
    args: [inp('A', ['Bt', 'M', 'K']), inp('B', ['Bt', 'K', 'N'])],
    growth: mm(1024, { Bt: 1, M: 4, N: 4 }),
    features: ['sumReduce'],
    forward: (c, [A, B]) => c.matmul(A, B),
  },
  {
    id: 'L1-04',
    level: 1,
    kbFile: '4_Matrix_vector_multiplication_.py',
    title: 'Matrix-vector product',
    family: 'matmul',
    dims: { M: D(16, 1, 48), K: D(512, 1, 4096) },
    args: [inp('A', ['M', 'K']), inp('B', ['K', 1])],
    growth: { dim: 'K', lengths: [128, 256, 512, 1024, 2048, 4096], others: { M: 8 }, prodLen: 1048576 },
    features: ['sumReduce'],
    forward: (c, [A, B]) => c.matmul(A, B),
  },
  {
    id: 'L1-06',
    level: 1,
    kbFile: '6_Matmul_with_large_K_dimension_.py',
    title: 'Matmul, large K',
    family: 'matmul',
    dims: { M: D(4, 1, 16), K: D(1024, 1, 4096), N: D(4, 1, 16) },
    args: [inp('A', ['M', 'K']), inp('B', ['K', 'N'])],
    growth: { dim: 'K', lengths: [128, 256, 512, 1024, 2048, 4096], others: { M: 4, N: 4 }, prodLen: 524288 },
    features: ['sumReduce'],
    forward: (c, [A, B]) => c.matmul(A, B),
  },
  {
    id: 'L1-09',
    level: 1,
    kbFile: '9_Tall_skinny_matrix_multiplication_.py',
    title: 'Tall-skinny matmul',
    family: 'matmul',
    dims: { M: D(48, 1, 96), N: D(16, 1, 32) },
    args: [inp('A', ['M', 'N']), inp('B', ['N', 'M'])],
    growth: { dim: 'N', lengths: [4, 8, 16, 32], others: { M: 8 }, prodLen: 32 },
    features: ['sumReduce'],
    forward: (c, [A, B]) => c.matmul(A, B),
  },
  {
    id: 'L1-16',
    level: 1,
    kbFile: '16_Matmul_with_transposed_A.py',
    title: 'Matmul, transposed A',
    family: 'matmul',
    dims: { M: D(16, 1, 48), K: D(256, 1, 2048), N: D(16, 1, 48) },
    args: [inp('A', ['K', 'M']), inp('B', ['K', 'N'])],
    growth: mm(8192),
    features: ['sumReduce'],
    forward: (c, [A, B]) => c.matmul(A, B, true, false),
  },
  {
    id: 'L1-17',
    level: 1,
    kbFile: '17_Matmul_with_transposed_B.py',
    title: 'Matmul, transposed B',
    family: 'matmul',
    dims: { M: D(16, 1, 48), K: D(256, 1, 2048), N: D(16, 1, 48) },
    args: [inp('A', ['M', 'K']), inp('B', ['N', 'K'])],
    growth: mm(8192),
    features: ['sumReduce'],
    forward: (c, [A, B]) => c.matmul(A, B, false, true),
  },
  // ---------------- level 1: elementwise ----------------
  ew('L1-19', '19_ReLU.py', 'ReLU', ['clampLike'], (c, x) => c.unary('relu', x)),
  ew('L1-20', '20_LeakyReLU.py', 'LeakyReLU', ['clampLike'], (c, x) => c.leakyRelu(x, 0.01)),
  ew('L1-21', '21_Sigmoid.py', 'Sigmoid', ['exp'], (c, x) => c.unary('sigmoid', x)),
  ew('L1-25', '25_Swish.py', 'Swish', ['exp', 'multiOp'], (c, x) => c.binary('*', x, c.unary('sigmoid', x))),
  ew('L1-26', '26_GELU_.py', 'GELU', ['gelu'], (c, x) => c.unary('gelu', x)),
  // ---------------- level 1: softmax ----------------
  {
    id: 'L1-23',
    level: 1,
    kbFile: '23_Softmax.py',
    title: 'Softmax',
    family: 'softmax',
    dims: { B: D(8, 1, 24), D: D(64, 1, 4096) },
    args: [inp('x', ['B', 'D'])],
    growth: { dim: 'D', lengths: [64, 128, 256, 512, 1024, 2048, 4096], others: { B: 2 }, prodLen: 393216 },
    features: ['sumReduce', 'softmax', 'exp'],
    forward: (c, [x]) => c.softmax(x, 1),
  },
  {
    id: 'L1-24',
    level: 1,
    kbFile: '24_LogSoftmax.py',
    title: 'LogSoftmax',
    family: 'softmax',
    dims: { B: D(8, 1, 24), D: D(64, 1, 4096) },
    args: [inp('x', ['B', 'D'])],
    growth: { dim: 'D', lengths: [64, 128, 256, 512, 1024, 2048, 4096], others: { B: 2 }, prodLen: 393216 },
    features: ['sumReduce', 'softmax', 'exp'],
    forward: (c, [x]) => c.softmax(x, 1, true),
  },
  // ---------------- level 1: normalisation ----------------
  {
    id: 'L1-33',
    level: 1,
    kbFile: '33_BatchNorm.py',
    title: 'BatchNorm2d',
    family: 'norm',
    dims: { N: D(4, 2, 8), C: D(4, 1, 8), H: D(4, 1, 8), W: D(8, 1, 1024) },
    args: [inp('x', ['N', 'C', 'H', 'W']), par('gamma', ['C'], 'ones', 'gamma'), par('beta', ['C'], 'zeros', 'beta')],
    growth: { dim: 'W', lengths: [32, 64, 128, 256, 512, 1024], others: { N: 2, C: 2, H: 2 }, len: (d) => d.N * d.H * d.W, prodLen: 64 * 512 * 512 },
    features: ['sumReduce', 'variance', 'bias', 'channelParam', 'normalize'],
    forward: (c, [x, g, b]) => c.batchnorm(x, g, b, 1e-5),
  },
  {
    id: 'L1-34',
    level: 1,
    kbFile: '34_InstanceNorm.py',
    title: 'InstanceNorm2d',
    family: 'norm',
    dims: { N: D(2, 1, 4), C: D(4, 1, 8), H: D(8, 1, 8), W: D(16, 1, 1024) },
    args: [inp('x', ['N', 'C', 'H', 'W'])],
    growth: { dim: 'W', lengths: [16, 32, 64, 128, 256, 512], others: { N: 1, C: 2, H: 8 }, len: (d) => d.H * d.W, prodLen: 512 * 512 },
    features: ['sumReduce', 'variance', 'normalize'],
    forward: (c, [x]) => c.instancenorm(x, 1e-5),
  },
  {
    id: 'L1-35',
    level: 1,
    kbFile: '35_GroupNorm_.py',
    title: 'GroupNorm',
    family: 'norm',
    dims: { N: D(2, 1, 4), C: D(8, 2, 16, 2), H: D(4, 1, 8), W: D(8, 1, 1024) },
    args: [inp('x', ['N', 'C', 'H', 'W']), par('gamma', ['C'], 'ones', 'gamma'), par('beta', ['C'], 'zeros', 'beta')],
    growth: { dim: 'W', lengths: [16, 32, 64, 128, 256, 512], others: { N: 1, C: 4, H: 4 }, len: (d) => (d.C / 2) * d.H * d.W, prodLen: 8 * 512 * 512 },
    features: ['sumReduce', 'variance', 'bias', 'channelParam', 'normalize'],
    forward: (c, [x, g, b]) => c.groupnorm(x, 2, g, b, 1e-5),
  },
  {
    id: 'L1-36',
    level: 1,
    kbFile: '36_RMSNorm_.py',
    title: 'RMSNorm',
    family: 'norm',
    dims: { N: D(2, 1, 4), C: D(32, 1, 2048), H: D(2, 1, 4), W: D(4, 1, 8) },
    args: [inp('x', ['N', 'C', 'H', 'W'])],
    growth: { dim: 'C', lengths: [64, 128, 256, 512, 1024, 2048], others: { N: 1, H: 1, W: 2 }, prodLen: 64 },
    features: ['sumReduce', 'multiOp'],
    forward: (c, [x]) => {
      const ms = c.reduce('mean', c.unary('square', x), 1, true);
      const rms = c.unary('sqrt', c.scalar('+', ms, 1e-5));
      return c.binary('/', x, rms);
    },
  },
  {
    id: 'L1-38',
    level: 1,
    kbFile: '38_L1Norm_.py',
    title: 'L1 normalisation',
    family: 'norm',
    dims: { B: D(4, 1, 16), D: D(256, 1, 4096) },
    args: [inp('x', ['B', 'D'])],
    growth: { dim: 'D', lengths: [128, 256, 512, 1024, 2048, 4096], others: { B: 2 }, prodLen: 65535 },
    features: ['sumReduce', 'multiOp'],
    forward: (c, [x]) => c.binary('/', x, c.reduce('mean', c.unary('abs', x), 1, true)),
  },
  {
    id: 'L1-39',
    level: 1,
    kbFile: '39_L2Norm_.py',
    title: 'L2 normalisation',
    family: 'norm',
    dims: { B: D(4, 1, 16), D: D(256, 1, 4096) },
    args: [inp('x', ['B', 'D'])],
    growth: { dim: 'D', lengths: [128, 256, 512, 1024, 2048, 4096], others: { B: 2 }, prodLen: 65535 },
    features: ['sumReduce', 'multiOp'],
    forward: (c, [x]) => c.binary('/', x, c.reduce('norm2', x, 1, true)),
  },
  {
    id: 'L1-40',
    level: 1,
    kbFile: '40_LayerNorm.py',
    title: 'LayerNorm',
    family: 'norm',
    dims: { B: D(2, 1, 4), C: D(4, 1, 8), H: D(4, 1, 8), W: D(8, 1, 512) },
    args: [inp('x', ['B', 'C', 'H', 'W']), par('gamma', ['C', 'H', 'W'], 'ones', 'gamma'), par('beta', ['C', 'H', 'W'], 'zeros', 'beta')],
    growth: { dim: 'W', lengths: [16, 32, 64, 128, 256, 512], others: { B: 1, C: 2, H: 2 }, len: (d) => d.C * d.H * d.W, prodLen: 64 * 256 * 256 },
    features: ['sumReduce', 'variance', 'bias', 'channelParam', 'normalize'],
    forward: (c, [x, g, b], d) => c.layernorm(x, d.C * d.H * d.W, g, b, 1e-5),
  },
  // ---------------- level 1: reductions ----------------
  red('L1-47', '47_Sum_reduction_over_a_dimension.py', 'Sum over a dim', true, (c, x) => c.reduce('sum', x, 1, true)),
  red('L1-48', '48_Mean_reduction_over_a_dimension.py', 'Mean over a dim', true, (c, x) => c.reduce('mean', x, 1, false)),
  red('L1-49', '49_Max_reduction_over_a_dimension.py', 'Max over a dim', false, (c, x) => c.reduce('max', x, 1, false)),
  red('L1-53', '53_Min_reduction_over_a_dimension.py', 'Min over a dim', false, (c, x) => c.reduce('min', x, 1, false)),
  // ---------------- level 2: fused GEMM chains ----------------
  l2op('L2-09', '9_Matmul_Subtract_Multiply_ReLU.py', 'Linear, subtract, multiply, ReLU', 8192, ['clampLike'], (c, [x, W, b]) =>
    c.unary('relu', c.scalar('*', c.scalar('-', c.linear(x, W, b), 2.0), 1.5)),
  ),
  l2op('L2-12', '12_Gemm_Multiply_LeakyReLU.py', 'Linear, multiply, LeakyReLU', 8192, ['clampLike'], (c, [x, W, b]) =>
    c.leakyRelu(c.scalar('*', c.linear(x, W, b), 2.0), 0.1),
  ),
  {
    id: 'L2-14',
    level: 2,
    kbFile: '14_Gemm_Divide_Sum_Scaling.py',
    title: 'Matmul, divide, sum, scale',
    family: 'fused',
    dims: L2_DIMS,
    args: [inp('x', ['B', 'IN']), par('W', ['OUT', 'IN'], 'randn', 'weight')],
    growth: l2(8192),
    features: ['sumReduce', 'multiOp'],
    forward: (c, [x, W]) => {
      let y = c.matmul(x, W, false, true);
      y = c.scalar('/', y, 2);
      y = c.reduce('sum', y, 1, true);
      return c.scalar('*', y, 1.5);
    },
  },
  l2op('L2-29', '29_Matmul_Mish_Mish.py', 'Linear, Mish, Mish', 8192, ['exp'], (c, [x, W, b]) =>
    c.unary('mish', c.unary('mish', c.linear(x, W, b))),
  ),
  {
    ...l2op('L2-30', '30_Gemm_GroupNorm_Hardtanh.py', 'Linear, GroupNorm, Hardtanh', 8192, ['variance', 'normalize', 'clampLike'], (c, [x, W, b, g, be]) =>
      c.hardtanh(c.groupnorm(c.linear(x, W, b), 4, g, be, 1e-5), -2, 2),
    ),
    dims: { ...L2_DIMS, OUT: D(32, 4, 64, 4) },
    args: [inp('x', ['B', 'IN']), linW(), linB(), par('gamma', ['OUT'], 'ones', 'gamma'), par('beta', ['OUT'], 'zeros', 'beta')],
  },
  {
    ...l2op('L2-33', '33_Gemm_Scale_BatchNorm.py', 'Linear, scale, BatchNorm1d', 8192, ['variance', 'normalize'], (c, [x, W, b, s, g, be]) =>
      c.batchnorm(c.binary('*', c.linear(x, W, b), s, 'scale'), g, be, 1e-5),
    ),
    dims: { ...L2_DIMS, B: D(8, 2, 24) },
    args: [
      inp('x', ['B', 'IN']),
      linW(),
      linB(),
      par('scale', ['OUT'], 'randn', 'scale'),
      par('gamma', ['OUT'], 'ones', 'gamma'),
      par('beta', ['OUT'], 'zeros', 'beta'),
    ],
  },
  {
    ...l2op('L2-37', '37_Matmul_Swish_Sum_GroupNorm.py', 'Linear, Swish, bias, GroupNorm', 1024, ['exp', 'variance', 'normalize'], (c, [x, W, b, bias, g, be]) => {
      const y = c.linear(x, W, b);
      const s = c.binary('*', c.unary('sigmoid', y), y);
      return c.groupnorm(c.binary('+', s, bias, 'bias'), 4, g, be, 1e-5);
    }),
    dims: { ...L2_DIMS, OUT: D(32, 4, 64, 4) },
    args: [
      inp('x', ['B', 'IN']),
      linW(),
      linB(),
      par('bias', ['OUT'], 'randn', 'bias'),
      par('gamma', ['OUT'], 'ones', 'gamma'),
      par('beta', ['OUT'], 'zeros', 'beta'),
    ],
  },
  l2op('L2-40', '40_Matmul_Scaling_ResidualAdd.py', 'Linear, scale, residual add', 4096, [], (c, [x, W, b]) => {
    const y = c.linear(x, W, b);
    return c.binary('+', c.scalar('*', y, 0.5), y);
  }),
  {
    id: 'L2-45',
    level: 2,
    kbFile: '45_Gemm_Sigmoid_LogSumExp.py',
    title: 'Linear, Sigmoid, Linear, LogSumExp',
    family: 'fused',
    dims: { B: D(8, 1, 24), IN: D(64, 8, 256), H: D(32, 8, 2048), O: D(16, 2, 32) },
    args: [inp('x', ['B', 'IN']), linW('H', 'IN', 'W1'), linB('H', 'b1'), linW('O', 'H', 'W2'), linB('O', 'b2')],
    growth: { dim: 'H', lengths: K_LENGTHS, others: { B: 2, IN: 16, O: 4 }, prodLen: 4096 },
    features: ['sumReduce', 'bias', 'channelParam', 'exp', 'softmax', 'multiOp'],
    forward: (c, [x, W1, b1, W2, b2]) => c.logsumexp(c.linear(c.unary('sigmoid', c.linear(x, W1, b1)), W2, b2), 1, false),
  },
  l2op('L2-56', '56_Matmul_Sigmoid_Sum.py', 'Linear, Sigmoid, sum', 32768, ['exp'], (c, [x, W, b]) =>
    c.reduce('sum', c.unary('sigmoid', c.linear(x, W, b)), 1, true),
  ),
  {
    ...l2op('L2-62', '62_Matmul_GroupNorm_LeakyReLU_Sum.py', 'Linear, GroupNorm, LeakyReLU, add', 8192, ['variance', 'normalize', 'clampLike'], (c, [x, W, b, g, be]) => {
      const y = c.leakyRelu(c.groupnorm(c.linear(x, W, b), 8, g, be, 1e-5), 0.01);
      return c.binary('+', y, y);
    }),
    dims: { ...L2_DIMS, OUT: D(32, 16, 64, 8) },
    args: [inp('x', ['B', 'IN']), linW(), linB(), par('gamma', ['OUT'], 'ones', 'gamma'), par('beta', ['OUT'], 'zeros', 'beta')],
  },
  {
    id: 'L2-76',
    level: 2,
    kbFile: '76_Gemm_Add_ReLU.py',
    title: 'Linear (no bias), add bias, ReLU',
    family: 'fused',
    dims: L2_DIMS,
    args: [inp('x', ['B', 'IN']), linW(), par('bias', ['OUT'], 'randn', 'bias')],
    growth: l2(8192),
    features: ['sumReduce', 'bias', 'channelParam', 'clampLike', 'multiOp'],
    forward: (c, [x, W, bias]) => c.unary('relu', c.binary('+', c.linear(x, W, null), bias, 'bias')),
  },
  l2op('L2-86', '86_Matmul_Divide_GELU.py', 'Linear, divide, GELU', 8192, ['gelu'], (c, [x, W, b]) =>
    c.unary('gelu', c.scalar('/', c.linear(x, W, b), 10)),
  ),
  l2op('L2-99', '99_Matmul_GELU_Softmax.py', 'Linear, GELU, Softmax', 8192, ['gelu', 'softmax', 'exp'], (c, [x, W, b]) =>
    c.softmax(c.unary('gelu', c.linear(x, W, b)), 1),
  ),
];

// growth for L2 ops whose OUT must stay a multiple of the group count
for (const op of OPS) {
  if (op.dims.OUT?.multipleOf && op.growth) op.growth.others.OUT = 2 * op.dims.OUT.multipleOf;
}

function ew(id: string, kbFile: string, title: string, features: Feature[], f: (c: Ctx, x: Tensor) => Tensor): OpDef {
  return {
    id,
    level: 1,
    kbFile,
    title,
    family: 'elementwise',
    dims: { B: D(8, 1, 24), D: D(64, 1, 256) },
    args: [inp('x', ['B', 'D'])],
    features,
    forward: (c, [x]) => f(c, x),
  };
}

function red(id: string, kbFile: string, title: string, sum: boolean, f: (c: Ctx, x: Tensor) => Tensor): OpDef {
  return {
    id,
    level: 1,
    kbFile,
    title,
    family: 'reduction',
    dims: { B: D(2, 1, 4), D1: D(128, 1, 4096), D2: D(8, 1, 16) },
    args: [inp('x', ['B', 'D1', 'D2'])],
    growth: sum ? { dim: 'D1', lengths: [128, 256, 512, 1024, 2048, 4096], others: { B: 1, D2: 2 }, prodLen: 4096 } : undefined,
    features: sum ? ['sumReduce'] : ['clampLike'],
    forward: (c, [x]) => f(c, x),
  };
}

function l2op(
  id: string,
  kbFile: string,
  title: string,
  prodLen: number,
  extra: Feature[],
  f: (c: Ctx, a: Tensor[]) => Tensor,
): OpDef {
  return {
    id,
    level: 2,
    kbFile,
    title,
    family: 'fused',
    dims: L2_DIMS,
    args: [inp('x', ['B', 'IN']), linW(), linB()],
    growth: l2(prodLen),
    features: ['sumReduce', 'bias', 'channelParam', 'multiOp', ...extra],
    forward: (c, a) => f(c, a),
  };
}

export function getOp(id: string): OpDef {
  const op = OPS.find((o) => o.id === id);
  if (!op) throw new Error(`unknown op ${id}`);
  return op;
}

/** Concrete shape of an argument for a dims assignment. */
export function argShape(a: ArgSpec, d: Record<string, number>): number[] {
  return a.shape.map((s) => (typeof s === 'number' ? s : d[s]));
}

export function defaultDims(op: OpDef): Record<string, number> {
  return Object.fromEntries(Object.entries(op.dims).map(([k, v]) => [k, v.default]));
}

export function reductionLen(op: OpDef, d: Record<string, number>): number {
  if (!op.growth) return 0;
  return op.growth.len ? op.growth.len(d) : d[op.growth.dim];
}
