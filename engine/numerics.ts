// Numeric execution contexts. A reference op is written once against Ctx and
// can then be run as:
//   - the float64 oracle (no rounding anywhere),
//   - "stock" PyTorch bf16 eager (fp32 math inside each op, bf16 at op boundaries),
//   - a candidate rewrite: stock with one or more implementation choices swapped.
// This mirrors running a torch module with .double() versus in bf16.

import { bf16, fp32 } from './bf16';
import { erf, erfc, erfAS } from './special';
import { Tensor, numel, sameShape } from './tensor';

export type Accum = 'seq' | 'pairwise' | 'blocked' | 'kahan' | 'lanes4' | 'reverse' | 'bf16tile' | 'bf16wide';

export interface Policy {
  oracle: boolean;
  /** stock eager rounds every op's output to bf16; a fused kernel keeps fp32 */
  roundIntermediate: boolean;
  accum: Accum;
  variance: 'twopass' | 'welford' | 'onepass';
  softmax: 'safe' | 'online' | 'recip' | 'nomax';
  divSqrt: boolean; // x/sqrt(var+eps) instead of x*rsqrt(var+eps)
  exp2: boolean; // exp(x) computed as 2^(x*log2 e)
  fastErf: boolean; // polynomial erf
  nanFmax: boolean; // fmax/fmin semantics: NaN is dropped (bug)
  earlyExitZero: boolean; // skip a 16-wide tile when its first element is 0 (bug)
  skipBias: boolean; // drop bias / beta (bug)
  wrongAxis: boolean; // broadcast per-channel params along the wrong axis (bug)
}

export const STOCK: Policy = {
  oracle: false,
  roundIntermediate: true,
  accum: 'seq',
  variance: 'twopass',
  softmax: 'safe',
  divSqrt: false,
  exp2: false,
  fastErf: false,
  nanFmax: false,
  earlyExitZero: false,
  skipBias: false,
  wrongAxis: false,
};

export const ORACLE: Policy = { ...STOCK, oracle: true };

const ident = (x: number) => x;
const LOG2E = Math.LOG2E;

export type Unary =
  | 'relu'
  | 'sigmoid'
  | 'tanh'
  | 'gelu'
  | 'mish'
  | 'square'
  | 'sqrt'
  | 'abs'
  | 'exp'
  | 'log';

export class Ctx {
  readonly p: Policy;
  /** arithmetic rounding inside a kernel */
  readonly F: (x: number) => number;
  /** rounding at an op boundary */
  readonly R: (x: number) => number;
  private scratch = new Float64Array(1024);

  constructor(policy: Policy) {
    this.p = policy;
    this.F = policy.oracle ? ident : fp32;
    this.R = policy.oracle ? ident : policy.roundIntermediate ? bf16 : fp32;
  }

  private buf(n: number): Float64Array {
    if (this.scratch.length < n) this.scratch = new Float64Array(n * 2);
    return this.scratch;
  }

  // ---------------- accumulation ----------------

  /** Sum p[0..n) following the accumulation policy. */
  sum(p: Float64Array, n: number): number {
    const F = this.F;
    if (this.p.earlyExitZero) {
      for (let b = 0; b < n; b += 16) if (p[b] === 0) for (let i = b; i < Math.min(n, b + 16); i++) p[i] = 0;
    }
    if (this.p.oracle) {
      // Neumaier compensated sum in float64
      let s = 0;
      let c = 0;
      for (let i = 0; i < n; i++) {
        const v = p[i];
        const t = s + v;
        if (Math.abs(s) >= Math.abs(v)) c += s - t + v;
        else c += v - t + s;
        s = t;
      }
      return s + c;
    }
    switch (this.p.accum) {
      case 'seq': {
        let s = 0;
        for (let i = 0; i < n; i++) s = F(s + p[i]);
        return s;
      }
      case 'reverse': {
        let s = 0;
        for (let i = n - 1; i >= 0; i--) s = F(s + p[i]);
        return s;
      }
      case 'pairwise':
        return this.pairwise(p, 0, n);
      case 'blocked': {
        let total = 0;
        for (let b = 0; b < n; b += 64) {
          let s = 0;
          for (let i = b; i < Math.min(n, b + 64); i++) s = F(s + p[i]);
          total = F(total + s);
        }
        return total;
      }
      case 'kahan': {
        let s = 0;
        let c = 0;
        for (let i = 0; i < n; i++) {
          const y = F(p[i] - c);
          const t = F(s + y);
          c = F(F(t - s) - y);
          s = t;
        }
        return s;
      }
      case 'lanes4': {
        const l = [0, 0, 0, 0];
        for (let i = 0; i < n; i++) l[i & 3] = F(l[i & 3] + p[i]);
        return F(F(l[0] + l[1]) + F(l[2] + l[3]));
      }
      case 'bf16wide': {
        // fp32 inside 256-wide tiles (one CTA tile of K), bf16 running total across tiles
        let total = 0;
        for (let b = 0; b < n; b += 256) {
          let s = 0;
          for (let i = b; i < Math.min(n, b + 256); i++) s = F(s + p[i]);
          total = bf16(total + s);
        }
        return total;
      }
      case 'bf16tile': {
        // fp32 inside a 32-wide tile, but the running total is kept in bf16
        let total = 0;
        for (let b = 0; b < n; b += 32) {
          let s = 0;
          for (let i = b; i < Math.min(n, b + 32); i++) s = F(s + p[i]);
          total = bf16(total + s);
        }
        return total;
      }
    }
  }

  private pairwise(p: Float64Array, lo: number, hi: number): number {
    const F = this.F;
    if (hi - lo <= 8) {
      let s = 0;
      for (let i = lo; i < hi; i++) s = F(s + p[i]);
      return s;
    }
    const mid = (lo + hi) >> 1;
    return F(this.pairwise(p, lo, mid) + this.pairwise(p, mid, hi));
  }

  // ---------------- elementwise ----------------

  exp(x: number): number {
    const F = this.F;
    if (this.p.exp2 && !this.p.oracle) return F(2 ** F(x * LOG2E));
    return F(Math.exp(x));
  }

  unaryScalar(fn: Unary, x: number): number {
    const F = this.F;
    switch (fn) {
      case 'relu':
        if (this.p.nanFmax) return x > 0 ? x : 0;
        return x < 0 ? 0 : x;
      case 'sigmoid':
        return F(1 / F(1 + this.exp(-x)));
      case 'tanh':
        return F(Math.tanh(x));
      case 'gelu': {
        if (this.p.oracle) {
          const z = x * Math.SQRT1_2;
          return z < -2 ? 0.5 * x * erfc(-z) : 0.5 * x * (1 + erf(z));
        }
        const z = F(x * Math.SQRT1_2);
        const e = this.p.fastErf ? erfAS(z, F) : F(erf(z));
        return F(F(0.5 * x) * F(1 + e));
      }
      case 'mish': {
        const sp = x > 20 ? x : F(Math.log1p(this.exp(x)));
        return F(x * F(Math.tanh(sp)));
      }
      case 'square':
        return F(x * x);
      case 'sqrt':
        return F(Math.sqrt(x));
      case 'abs':
        return Math.abs(x);
      case 'exp':
        return this.exp(x);
      case 'log':
        return F(Math.log(x));
    }
  }

  unary(fn: Unary, x: Tensor): Tensor {
    const d = x.dense();
    const out = new Float64Array(d.length);
    for (let i = 0; i < d.length; i++) out[i] = this.R(this.unaryScalar(fn, d[i]));
    return new Tensor(out, x.shape);
  }

  leakyRelu(x: Tensor, slope: number): Tensor {
    const d = x.dense();
    const out = new Float64Array(d.length);
    for (let i = 0; i < d.length; i++) {
      const v = d[i];
      let y: number;
      if (this.p.nanFmax) y = v >= 0 ? v : v < 0 ? this.F(v * slope) : 0;
      else y = v > 0 ? v : this.F(v * slope);
      out[i] = this.R(y);
    }
    return new Tensor(out, x.shape);
  }

  hardtanh(x: Tensor, lo: number, hi: number): Tensor {
    const d = x.dense();
    const out = new Float64Array(d.length);
    for (let i = 0; i < d.length; i++) {
      const v = d[i];
      out[i] = this.p.nanFmax && Number.isNaN(v) ? lo : Math.min(Math.max(v, lo), hi);
    }
    return new Tensor(out, x.shape);
  }

  scalar(op: '+' | '-' | '*' | '/', x: Tensor, c: number): Tensor {
    const d = x.dense();
    const out = new Float64Array(d.length);
    const F = this.F;
    for (let i = 0; i < d.length; i++) {
      const v = d[i];
      out[i] = this.R(op === '+' ? F(v + c) : op === '-' ? F(v - c) : op === '*' ? F(v * c) : F(v / c));
    }
    return new Tensor(out, x.shape);
  }

  /** Broadcasting binary op. tag marks b as a learned bias/scale vector. */
  binary(op: '+' | '-' | '*' | '/', a: Tensor, b: Tensor, tag?: 'bias' | 'scale'): Tensor {
    const F = this.F;
    if (tag === 'bias' && this.p.skipBias) return new Tensor(Float64Array.from(a.dense(), this.R), a.shape);
    const shape = broadcastShape(a.shape, b.shape);
    const n = numel(shape);
    const ad = a.dense();
    const bd = b.dense();
    const ia = broadcastIndex(a.shape, shape);
    const ib = broadcastIndex(b.shape, shape);
    const out = new Float64Array(n);
    const wrong = tag !== undefined && this.p.wrongAxis && b.shape.length === 1 && shape.length >= 2;
    const last = shape[shape.length - 1];
    const L = b.shape[0];
    for (let i = 0; i < n; i++) {
      const x = ad[ia(i)];
      const y = wrong ? bd[Math.floor(i / last) % L] : bd[ib(i)];
      out[i] = this.R(op === '+' ? F(x + y) : op === '-' ? F(x - y) : op === '*' ? F(x * y) : F(x / y));
    }
    return new Tensor(out, shape);
  }

  // ---------------- contractions ----------------

  /** y = x @ W^T + b  (nn.Linear), bias applied in the GEMM epilogue. */
  linear(x: Tensor, W: Tensor, b: Tensor | null): Tensor {
    const K = x.shape[x.shape.length - 1];
    const N = W.shape[0];
    const M = x.numel / K;
    const xd = x.dense();
    const wd = W.dense();
    const bd = b ? b.dense() : null;
    const out = new Float64Array(M * N);
    const p = this.buf(K);
    const F = this.F;
    for (let m = 0; m < M; m++) {
      for (let n = 0; n < N; n++) {
        for (let k = 0; k < K; k++) p[k] = F(xd[m * K + k] * wd[n * K + k]);
        let s = this.sum(p, K);
        if (bd && !this.p.skipBias) s = F(s + (this.p.wrongAxis ? bd[m % N] : bd[n]));
        out[m * N + n] = this.R(s);
      }
    }
    return new Tensor(out, [...x.shape.slice(0, -1), N]);
  }

  /** Batched matmul over the last two axes with optional transposes. */
  matmul(a: Tensor, b: Tensor, ta = false, tb = false): Tensor {
    const ar = a.shape.length;
    const br = b.shape.length;
    const M = ta ? a.shape[ar - 1] : a.shape[ar - 2];
    const K = ta ? a.shape[ar - 2] : a.shape[ar - 1];
    const N = tb ? b.shape[br - 2] : b.shape[br - 1];
    const batch = a.shape.slice(0, -2);
    const nb = numel(batch);
    const bBatched = br > 2;
    const ad = a.dense();
    const bd = b.dense();
    const out = new Float64Array(nb * M * N);
    const p = this.buf(K);
    const F = this.F;
    const aSz = M * K;
    const bSz = K * N;
    for (let t = 0; t < nb; t++) {
      const ao = t * aSz;
      const bo = bBatched ? t * bSz : 0;
      for (let m = 0; m < M; m++) {
        for (let n = 0; n < N; n++) {
          for (let k = 0; k < K; k++) {
            const av = ta ? ad[ao + k * M + m] : ad[ao + m * K + k];
            const bv = tb ? bd[bo + n * K + k] : bd[bo + k * N + n];
            p[k] = F(av * bv);
          }
          out[t * M * N + m * N + n] = this.R(this.sum(p, K));
        }
      }
    }
    return new Tensor(out, [...batch, M, N]);
  }

  // ---------------- reductions ----------------

  reduce(kind: 'sum' | 'mean' | 'max' | 'min' | 'norm2', x: Tensor, axis: number, keepdim: boolean): Tensor {
    const { outer, n, inner, outShape } = split(x.shape, axis, keepdim);
    const d = x.dense();
    const out = new Float64Array(outer * inner);
    const p = this.buf(n);
    const F = this.F;
    for (let o = 0; o < outer; o++) {
      for (let i = 0; i < inner; i++) {
        const base = o * n * inner + i;
        let r: number;
        if (kind === 'max' || kind === 'min') {
          r = kind === 'max' ? -Infinity : Infinity;
          for (let j = 0; j < n; j++) {
            const v = d[base + j * inner];
            if (this.p.nanFmax) {
              if (Number.isNaN(v)) continue;
              r = kind === 'max' ? (v > r ? v : r) : v < r ? v : r;
            } else r = kind === 'max' ? Math.max(r, v) : Math.min(r, v);
          }
        } else {
          for (let j = 0; j < n; j++) {
            const v = d[base + j * inner];
            p[j] = kind === 'norm2' ? F(v * v) : v;
          }
          const s = this.sum(p, n);
          r = kind === 'mean' ? F(s / n) : kind === 'norm2' ? F(Math.sqrt(s)) : s;
        }
        out[o * inner + i] = this.R(r);
      }
    }
    return new Tensor(out, outShape);
  }

  logsumexp(x: Tensor, axis: number, keepdim: boolean): Tensor {
    const { outer, n, inner, outShape } = split(x.shape, axis, keepdim);
    const d = x.dense();
    const out = new Float64Array(outer * inner);
    const p = this.buf(n);
    const F = this.F;
    for (let o = 0; o < outer; o++)
      for (let i = 0; i < inner; i++) {
        const base = o * n * inner + i;
        let m = -Infinity;
        for (let j = 0; j < n; j++) m = Math.max(m, d[base + j * inner]);
        const nomax = this.p.softmax === 'nomax' && !this.p.oracle;
        const mm = nomax || !Number.isFinite(m) ? 0 : m;
        for (let j = 0; j < n; j++) p[j] = this.exp(F(d[base + j * inner] - mm));
        const s = this.sum(p, n);
        out[o * inner + i] = this.R(F(mm + F(Math.log(s))));
      }
    return new Tensor(out, outShape);
  }

  softmax(x: Tensor, axis: number, log = false): Tensor {
    const { outer, n, inner } = split(x.shape, axis, true);
    const d = x.dense();
    const out = new Float64Array(d.length);
    const p = this.buf(n);
    const F = this.F;
    const mode = this.p.oracle ? 'safe' : this.p.softmax;
    for (let o = 0; o < outer; o++)
      for (let i = 0; i < inner; i++) {
        const base = o * n * inner + i;
        let m = -Infinity;
        let s: number;
        if (mode === 'online') {
          s = 0;
          for (let j = 0; j < n; j++) {
            const v = d[base + j * inner];
            const mNew = Math.max(m, v);
            s = F(F(s * (m === -Infinity ? 0 : this.exp(F(m - mNew)))) + this.exp(F(v - mNew)));
            m = mNew;
          }
        } else {
          if (mode === 'nomax') m = 0;
          else for (let j = 0; j < n; j++) m = Math.max(m, d[base + j * inner]);
          for (let j = 0; j < n; j++) p[j] = this.exp(F(d[base + j * inner] - m));
          s = this.sum(p, n);
        }
        const inv = F(1 / s);
        const ls = F(Math.log(s));
        for (let j = 0; j < n; j++) {
          const e = this.exp(F(d[base + j * inner] - m));
          let y: number;
          if (log) y = F(F(d[base + j * inner] - m) - ls);
          else y = mode === 'recip' ? F(e * inv) : F(e / s);
          out[base + j * inner] = this.R(y);
        }
      }
    return new Tensor(out, x.shape);
  }

  // ---------------- normalisation ----------------

  /** mean and biased variance of the values get(0..n) */
  private stats(get: (j: number) => number, n: number): [number, number] {
    const F = this.F;
    const v = this.p.oracle ? 'twopass' : this.p.variance;
    if (v === 'onepass') {
      let s = 0;
      let ss = 0;
      for (let j = 0; j < n; j++) {
        const x = get(j);
        s = F(s + x);
        ss = F(ss + F(x * x));
      }
      const mean = F(s / n);
      return [mean, F(F(ss / n) - F(mean * mean))];
    }
    if (v === 'welford') {
      // per-thread Welford over 64-element chunks, merged with Chan's formula
      let mean = 0;
      let m2 = 0;
      let cnt = 0;
      for (let b = 0; b < n; b += 64) {
        let cm = 0;
        let c2 = 0;
        let k = 0;
        for (let j = b; j < Math.min(n, b + 64); j++) {
          const x = get(j);
          k++;
          const dlt = F(x - cm);
          cm = F(cm + F(dlt / k));
          c2 = F(c2 + F(dlt * F(x - cm)));
        }
        const tot = cnt + k;
        const dl = F(cm - mean);
        mean = F(mean + F(dl * F(k / tot)));
        m2 = F(F(m2 + c2) + F(F(dl * dl) * F((cnt * k) / tot)));
        cnt = tot;
      }
      return [mean, F(m2 / n)];
    }
    const p = new Float64Array(n);
    for (let j = 0; j < n; j++) p[j] = get(j);
    const mean = F(this.sum(p, n) / n);
    for (let j = 0; j < n; j++) {
      const dd = F(get(j) - mean);
      p[j] = F(dd * dd);
    }
    return [mean, F(this.sum(p, n) / n)];
  }

  private normalize(x: number, mean: number, v: number, eps: number, w: number, b: number): number {
    const F = this.F;
    const c = F(x - mean);
    let y: number;
    if (this.p.divSqrt) y = F(c / F(Math.sqrt(F(v + eps))));
    else y = F(c * F(1 / F(Math.sqrt(F(v + eps)))));
    y = F(y * w);
    if (!this.p.skipBias) y = F(y + b);
    return this.R(y);
  }

  /** LayerNorm over the trailing dims whose element count is nTrail. */
  layernorm(x: Tensor, nTrail: number, w: Tensor, b: Tensor, eps: number): Tensor {
    const d = x.dense();
    const rows = d.length / nTrail;
    const wd = w.dense();
    const bd = b.dense();
    const out = new Float64Array(d.length);
    // channels-last confusion for wrongAxis: trailing [C, rest] read as [rest, C]
    const C = w.shape[0];
    const rest = nTrail / C;
    for (let r = 0; r < rows; r++) {
      const o = r * nTrail;
      const [mean, v] = this.stats((j) => d[o + j], nTrail);
      for (let j = 0; j < nTrail; j++) {
        const pj = this.p.wrongAxis ? (j % rest) * C + Math.floor(j / rest) : j;
        out[o + j] = this.normalize(d[o + j], mean, v, eps, wd[pj], bd[pj]);
      }
    }
    return new Tensor(out, x.shape);
  }

  /** GroupNorm on x [N, C, ...]. */
  groupnorm(x: Tensor, G: number, w: Tensor, b: Tensor, eps: number): Tensor {
    const [N, C] = x.shape;
    const S = x.numel / (N * C);
    const d = x.dense();
    const wd = w.dense();
    const bd = b.dense();
    const out = new Float64Array(d.length);
    const cg = C / G;
    const len = cg * S;
    for (let n = 0; n < N; n++)
      for (let g = 0; g < G; g++) {
        const o = (n * C + g * cg) * S;
        const [mean, v] = this.stats((j) => d[o + j], len);
        for (let j = 0; j < len; j++) {
          const c = g * cg + Math.floor(j / S);
          const pc = this.p.wrongAxis ? n % C : c;
          out[o + j] = this.normalize(d[o + j], mean, v, eps, wd[pc], bd[pc]);
        }
      }
    return new Tensor(out, x.shape);
  }

  /** Training-mode BatchNorm on x [N, C, ...]: stats per channel over N and spatial. */
  batchnorm(x: Tensor, w: Tensor, b: Tensor, eps: number): Tensor {
    const [N, C] = x.shape;
    const S = x.numel / (N * C);
    const d = x.dense();
    const wd = w.dense();
    const bd = b.dense();
    const out = new Float64Array(d.length);
    const at = (c: number, j: number) => {
      const n = Math.floor(j / S);
      return (n * C + c) * S + (j % S);
    };
    for (let c = 0; c < C; c++) {
      const [mean, v] = this.stats((j) => d[at(c, j)], N * S);
      for (let j = 0; j < N * S; j++) {
        const n = Math.floor(j / S);
        const pc = this.p.wrongAxis ? n % C : c;
        out[at(c, j)] = this.normalize(d[at(c, j)], mean, v, eps, wd[pc], bd[pc]);
      }
    }
    return new Tensor(out, x.shape);
  }

  /** InstanceNorm2d (affine=False): stats per (n, c) over spatial. */
  instancenorm(x: Tensor, eps: number): Tensor {
    const [N, C] = x.shape;
    const S = x.numel / (N * C);
    const d = x.dense();
    const out = new Float64Array(d.length);
    for (let r = 0; r < N * C; r++) {
      const o = r * S;
      const [mean, v] = this.stats((j) => d[o + j], S);
      for (let j = 0; j < S; j++) out[o + j] = this.normalize(d[o + j], mean, v, eps, 1, 0);
    }
    return new Tensor(out, x.shape);
  }

  /** Final output of the whole op is bf16 (unless this is the oracle). */
  finalize(t: Tensor): Tensor {
    if (this.p.oracle) return t;
    const d = Float64Array.from(t.dense(), bf16);
    return new Tensor(d, t.shape);
  }
}

// ---------------- shape helpers ----------------

export function split(shape: number[], axis: number, keepdim: boolean) {
  const outer = numel(shape.slice(0, axis));
  const n = shape[axis];
  const inner = numel(shape.slice(axis + 1));
  const outShape = keepdim
    ? shape.map((d, i) => (i === axis ? 1 : d))
    : shape.filter((_, i) => i !== axis);
  return { outer, n, inner, outShape };
}

export function broadcastShape(a: number[], b: number[]): number[] {
  const n = Math.max(a.length, b.length);
  const out: number[] = [];
  for (let i = 0; i < n; i++) {
    const da = a[a.length - n + i] ?? 1;
    const db = b[b.length - n + i] ?? 1;
    if (da !== db && da !== 1 && db !== 1) throw new Error(`cannot broadcast [${a}] with [${b}]`);
    out.push(Math.max(da, db));
  }
  return out;
}

/** Map a flat index in `out` to a flat index in a tensor of shape `s`. */
function broadcastIndex(s: number[], out: number[]): (i: number) => number {
  if (sameShape(s, out)) return (i) => i;
  const n = out.length;
  const strides: number[] = new Array(n).fill(0);
  let acc = 1;
  for (let i = n - 1; i >= 0; i--) {
    const d = s[s.length - n + i] ?? 1;
    strides[i] = d === 1 ? 0 : acc;
    acc *= d;
  }
  return (i) => {
    let r = 0;
    let rem = i;
    for (let k = n - 1; k >= 0; k--) {
      const idx = rem % out[k];
      rem = (rem - idx) / out[k];
      r += idx * strides[k];
    }
    return r;
  };
}
