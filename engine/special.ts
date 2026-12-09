// Special functions in float64, accurate far below bf16 resolution.

const TWO_OVER_SQRT_PI = 1.1283791670955126;

/** erf(x): Taylor series for |x| < 2.5, continued fraction for erfc beyond. */
export function erf(x: number): number {
  if (Number.isNaN(x)) return NaN;
  const a = Math.abs(x);
  if (a < 2.5) {
    let term = a;
    let sum = a;
    const x2 = a * a;
    for (let n = 1; n < 80; n++) {
      term *= -x2 / n;
      const t = term / (2 * n + 1);
      sum += t;
      if (Math.abs(t) < 1e-17 * Math.abs(sum)) break;
    }
    const r = TWO_OVER_SQRT_PI * sum;
    return x < 0 ? -r : r;
  }
  const r = 1 - erfcPos(a);
  return x < 0 ? -r : r;
}

/** erfc for x >= 2.5 via Lentz continued fraction. */
function erfcPos(x: number): number {
  if (x > 27) return 0;
  // erfc(x) = exp(-x^2)/sqrt(pi) * 1/(x + 1/2/(x + 1/(x + 3/2/(x + ...))))
  const tiny = 1e-300;
  let f = x;
  let C = x;
  let D = 0;
  for (let n = 1; n < 300; n++) {
    const an = n / 2;
    D = x + an * D;
    D = D === 0 ? tiny : D;
    C = x + an / C;
    C = C === 0 ? tiny : C;
    D = 1 / D;
    const delta = C * D;
    f *= delta;
    if (Math.abs(delta - 1) < 1e-16) break;
  }
  return Math.exp(-x * x) / (Math.sqrt(Math.PI) * f);
}

/** erfc(x) with good relative accuracy for large positive x. */
export function erfc(x: number): number {
  if (Number.isNaN(x)) return NaN;
  if (x >= 2.5) return erfcPos(x);
  return 1 - erf(x);
}

/** Abramowitz & Stegun 7.1.26 polynomial erf (|error| <= 1.5e-7). */
export function erfAS(x: number, F: (v: number) => number): number {
  const s = x < 0 ? -1 : 1;
  const a = Math.abs(x);
  const t = F(1 / F(1 + F(0.3275911 * a)));
  const poly = F(
    t * F(0.254829592 + F(t * F(-0.284496736 + F(t * F(1.421413741 + F(t * F(-1.453152027 + F(t * 1.061405429)))))))),
  );
  return F(s * F(1 - F(poly * F(Math.exp(-a * a)))));
}
