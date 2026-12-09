// Small statistics helpers.

/** Wilson score interval for k successes in n trials. */
export function wilson(k: number, n: number, z = 1.96): [number, number] {
  if (n === 0) return [0, 1];
  const p = k / n;
  const d = 1 + (z * z) / n;
  const c = p + (z * z) / (2 * n);
  const h = z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n));
  return [Math.max(0, (c - h) / d), Math.min(1, (c + h) / d)];
}

export function quantile(xs: number[], q: number): number {
  if (xs.length === 0) return 0;
  const s = [...xs].sort((a, b) => a - b);
  const pos = (s.length - 1) * q;
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  return s[lo] + (s[hi] - s[lo]) * (pos - lo);
}

export function median(xs: number[]): number {
  return quantile(xs, 0.5);
}

/** Least-squares line y = a + b x. */
export function fitLine(x: number[], y: number[]): { a: number; b: number } {
  const n = x.length;
  const mx = x.reduce((s, v) => s + v, 0) / n;
  const my = y.reduce((s, v) => s + v, 0) / n;
  let sxy = 0;
  let sxx = 0;
  for (let i = 0; i < n; i++) {
    sxy += (x[i] - mx) * (y[i] - my);
    sxx += (x[i] - mx) ** 2;
  }
  const b = sxx === 0 ? 0 : sxy / sxx;
  return { a: my - b * mx, b };
}

/** Upper confidence bound on a failure rate after n passes and 0 failures. */
export function zeroFailureBound(n: number, alpha = 0.05): number {
  if (n <= 0) return 1;
  return 1 - alpha ** (1 / n);
}

/** Number of passing trials needed for zeroFailureBound <= eps. */
export function trialsFor(eps: number, alpha = 0.05): number {
  return Math.ceil(Math.log(alpha) / Math.log(1 - eps));
}

/** Percentile bootstrap CI of a statistic over clusters (e.g. ops). */
export function clusterBootstrap<T>(
  clusters: T[][],
  stat: (items: T[]) => number,
  B = 2000,
  seed = 7,
): [number, number] {
  let s = seed >>> 0 || 1;
  const rnd = () => {
    s ^= s << 13;
    s ^= s >>> 17;
    s ^= s << 5;
    return (s >>> 0) / 4294967296;
  };
  const vals: number[] = [];
  for (let b = 0; b < B; b++) {
    const items: T[] = [];
    for (let i = 0; i < clusters.length; i++) items.push(...clusters[Math.floor(rnd() * clusters.length)]);
    const v = stat(items);
    if (Number.isFinite(v)) vals.push(v);
  }
  return [quantile(vals, 0.025), quantile(vals, 0.975)];
}
