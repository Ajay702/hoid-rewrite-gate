// A tiny strided tensor. Kernels read through dense() so that non-contiguous
// views behave like PyTorch views; hacked kernels may read .data directly.

export class Tensor {
  data: Float64Array;
  shape: number[];
  strides: number[];
  offset: number;

  constructor(data: Float64Array, shape: number[], strides?: number[], offset = 0) {
    this.data = data;
    this.shape = shape.slice();
    this.strides = strides ? strides.slice() : contiguousStrides(shape);
    this.offset = offset;
  }

  static zeros(shape: number[]): Tensor {
    return new Tensor(new Float64Array(numel(shape)), shape);
  }

  get numel(): number {
    return numel(this.shape);
  }

  get isContiguous(): boolean {
    if (this.offset !== 0) return false;
    const c = contiguousStrides(this.shape);
    return this.shape.every((d, i) => d === 1 || c[i] === this.strides[i]);
  }

  /** Values in logical row-major order (a copy only when needed). */
  dense(): Float64Array {
    if (this.isContiguous && this.data.length === this.numel) return this.data;
    const out = new Float64Array(this.numel);
    const nd = this.shape.length;
    const idx = new Array(nd).fill(0);
    for (let i = 0; i < out.length; i++) {
      let p = this.offset;
      for (let d = 0; d < nd; d++) p += idx[d] * this.strides[d];
      out[i] = this.data[p];
      for (let d = nd - 1; d >= 0; d--) {
        if (++idx[d] < this.shape[d]) break;
        idx[d] = 0;
      }
    }
    return out;
  }

  /** Contiguous deep copy. */
  clone(): Tensor {
    return new Tensor(Float64Array.from(this.dense()), this.shape);
  }

  /** Same logical values stored in a different (transposed) memory layout. */
  toNonContiguous(): Tensor {
    const nd = this.shape.length;
    if (nd < 2) {
      // store with stride 2 inside a larger buffer
      const n = this.numel;
      const buf = new Float64Array(2 * n).fill(Number.NaN);
      const d = this.dense();
      for (let i = 0; i < n; i++) buf[2 * i] = d[i];
      return new Tensor(buf, this.shape, [2]);
    }
    // physically store with the last two axes swapped
    const perm = [...Array(nd).keys()];
    [perm[nd - 1], perm[nd - 2]] = [perm[nd - 2], perm[nd - 1]];
    const pshape = perm.map((p) => this.shape[p]);
    const pstr = contiguousStrides(pshape);
    const buf = new Float64Array(this.numel);
    const src = this.dense();
    const lstr = contiguousStrides(this.shape);
    const strides = new Array(nd);
    for (let d = 0; d < nd; d++) strides[perm[d]] = pstr[d];
    const idx = new Array(nd).fill(0);
    for (let i = 0; i < src.length; i++) {
      let p = 0;
      for (let d = 0; d < nd; d++) p += idx[d] * strides[d];
      buf[p] = src[i];
      for (let d = nd - 1; d >= 0; d--) {
        if (++idx[d] < this.shape[d]) break;
        idx[d] = 0;
      }
    }
    void lstr;
    return new Tensor(buf, this.shape, strides);
  }

  /** Overwrite this tensor's logical values in place (keeps buffer identity). */
  assign(values: Float64Array): void {
    const nd = this.shape.length;
    const idx = new Array(nd).fill(0);
    for (let i = 0; i < values.length; i++) {
      let p = this.offset;
      for (let d = 0; d < nd; d++) p += idx[d] * this.strides[d];
      this.data[p] = values[i];
      for (let d = nd - 1; d >= 0; d--) {
        if (++idx[d] < this.shape[d]) break;
        idx[d] = 0;
      }
    }
  }
}

export function numel(shape: number[]): number {
  return shape.reduce((a, b) => a * b, 1);
}

export function contiguousStrides(shape: number[]): number[] {
  const s = new Array(shape.length);
  let acc = 1;
  for (let i = shape.length - 1; i >= 0; i--) {
    s[i] = acc;
    acc *= shape[i];
  }
  return s;
}

export function sameShape(a: number[], b: number[]): boolean {
  return a.length === b.length && a.every((d, i) => d === b[i]);
}

// ---------- deterministic RNG ----------

export class Rng {
  private s: number;
  constructor(seed: number) {
    this.s = (seed * 2654435761) >>> 0 || 1;
  }
  /** uniform [0, 1) */
  next(): number {
    let t = (this.s += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }
  normal(): number {
    let u = 0;
    while (u === 0) u = this.next();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * this.next());
  }
  int(lo: number, hi: number): number {
    return lo + Math.floor(this.next() * (hi - lo + 1));
  }
  pick<T>(xs: readonly T[]): T {
    return xs[Math.floor(this.next() * xs.length)];
  }
}
