import type { GrowthReport } from '../engine/gate';
import { fmtUlp } from './data';

const STOCK = '#9ca3af';
const fmtLen = (L: number) => (L >= 1_000_000 ? `${(L / 1_048_576).toFixed(0)}M` : L >= 10_000 ? `${Math.round(L / 1024)}k` : String(L));

/** Mean error (log scale) against reduction length (log scale): stock vs candidate. */
export function GrowthChart({ g }: { g: GrowthReport }) {
  const W = 470;
  const H = 120;
  const pad = { l: 44, r: 14, t: 10, b: 24 };
  const eps = 0.02;
  const ly = (v: number) => Math.log2(v + eps);
  const xs = g.lengths.map(Math.log2);
  const xl = g.long ? Math.log2(g.long.len) : null;
  const allY = [...g.stock, ...g.candidate, ...(g.long ? [g.long.stock, g.long.candidate] : [])].map(ly);
  const x0 = Math.min(...xs);
  const x1 = Math.max(...xs, xl ?? -Infinity);
  const y0 = Math.min(...allY) - 0.3;
  const y1 = Math.max(...allY) + 0.3;
  const X = (x: number) => pad.l + ((x - x0) / (x1 - x0 || 1)) * (W - pad.l - pad.r);
  const Y = (y: number) => H - pad.b - ((y - y0) / (y1 - y0 || 1)) * (H - pad.t - pad.b);
  const line = (vals: number[]) => vals.map((v, i) => `${i ? 'L' : 'M'}${X(xs[i]).toFixed(1)},${Y(ly(v)).toFixed(1)}`).join(' ');
  const yTicks = [y0 + 0.3, (y0 + y1) / 2, y1 - 0.3];
  const candColor = g.flagged ? '#a23a2c' : '#0f5f74';
  const ticks = [...g.lengths.map((L, i) => ({ L, x: xs[i] })), ...(g.long && xl !== null ? [{ L: g.long.len, x: xl }] : [])];
  return (
    <div className="rounded-lg border border-line bg-white px-4 pb-2 pt-3">
      <div className="flex justify-between text-[14px]">
        <span className="font-medium">Mean error vs reduction length</span>
        <span className="text-muted">
          <span className="mr-3">
            <span className="mr-1 inline-block h-0 w-3 border-t-2 border-dashed border-[#9ca3af] align-middle" />
            stock
          </span>
          <span>
            <span className="mr-1 inline-block h-0.5 w-3 align-middle" style={{ background: candColor }} />
            candidate
          </span>
        </span>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} className="mt-1 w-full" role="img" aria-label="error growth chart">
        {yTicks.map((t) => (
          <g key={t}>
            <line x1={pad.l} x2={W - pad.r} y1={Y(t)} y2={Y(t)} stroke="#eceae5" />
            <text x={pad.l - 6} y={Y(t) + 4} textAnchor="end" fontSize="11" fill="#6b7280" fontFamily="IBM Plex Mono">
              {fmtUlp(Math.max(0, 2 ** t - eps))}
            </text>
          </g>
        ))}
        {ticks.map((t) => (
          <text key={t.L} x={X(t.x)} y={H - 6} textAnchor="middle" fontSize="11" fill="#6b7280" fontFamily="IBM Plex Mono">
            {fmtLen(t.L)}
          </text>
        ))}
        <path d={line(g.candidate)} fill="none" stroke={candColor} strokeWidth="1.5" />
        <path d={line(g.stock)} fill="none" stroke={STOCK} strokeWidth="1.5" strokeDasharray="4 3" />
        {g.long && xl !== null && (
          <>
            <line x1={X(xs[xs.length - 1])} x2={X(xl)} y1={Y(ly(g.candidate[g.candidate.length - 1]))} y2={Y(ly(g.long.candidate))} stroke={candColor} strokeWidth="1" strokeDasharray="1 3" />
            <circle cx={X(xl)} cy={Y(ly(g.long.stock))} r="3" fill="white" stroke={STOCK} strokeWidth="1.5" />
            <circle cx={X(xl)} cy={Y(ly(g.long.candidate))} r="3" fill={candColor} />
          </>
        )}
      </svg>
      <div className="text-[13px] text-muted">
        {g.long
          ? `Measured at ${g.long.len.toLocaleString('en-US')}: ${fmtUlp(g.long.candidate)} vs stock ${fmtUlp(g.long.stock)} ulp (fit predicted ${fmtUlp(g.long.predCandidate)}).`
          : `Slope ${g.slopeCandidate.toFixed(2)} vs stock ${g.slopeStock.toFixed(2)}; extrapolated to ${g.prodLen.toLocaleString('en-US')}: ${fmtUlp(g.predCandidate)} vs ${fmtUlp(g.predStock)} ulp.`}
      </div>
    </div>
  );
}
