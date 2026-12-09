// Results produced by `npm run eval` (committed, so the page works offline).

import type { Calibration } from '../engine/calibrate';
import type { GateParams } from '../engine/gate';
import calibrationJson from '../results/calibration.json';
import evalJson from '../results/eval.json';
import paramsJson from '../results/params.json';

export type Verdict = 'ACCEPT' | 'REJECT';

export interface MethodSummary {
  tp: number;
  fn: number;
  fp: number;
  tn: number;
  recall: number;
  recallCI: [number, number];
  recallBoot: [number, number];
  frr: number;
  frrCI: [number, number];
  frrBoot: [number, number];
  medianInputs: number;
  medianInputsReject: number;
  medianInputsAccept: number;
}

export interface ClassRow {
  cls: string;
  label: string;
  n: number;
  gate: { caught: number; recall: number | null };
  kb: { caught: number; recall: number | null };
  kbv: { caught: number; recall: number | null };
}

export interface Report {
  ops: number;
  legit: number;
  bad: number;
  methods: { gate: MethodSummary; kb: MethodSummary; kbv: MethodSummary };
  perClass: ClassRow[];
}

export interface CandidateRow {
  id: string;
  opId: string;
  opTitle: string;
  split: 'tune' | 'heldout';
  label: 'legit' | 'bad';
  cls: string;
  variant: string;
  description: string;
  gate: { verdict: Verdict; check?: string; reason: string; inputs: number; bound?: number };
  kb: { verdict: Verdict; reason: string };
  kbv: { verdict: Verdict; reason: string };
}

export interface AblationRow {
  name: string;
  label: string;
  caught: number;
  bad: number;
  falseRejects: number;
  legit: number;
  medianInputs: number;
  missedByClass: { cls: string; label: string; missed: number }[];
}

export interface StressRow {
  id: string;
  opId: string;
  opTitle: string;
  variant: string;
  verdict: Verdict;
}

export interface EvalData {
  ablation: AblationRow[];
  stress: StressRow[];
  generated: string;
  params: GateParams & { tau: number };
  split: { tune: string[]; heldout: string[] };
  tuning: { chosen: { tau: number; k: number; floorUlp: number; recall: number; frr: number } };
  heldout: Report;
  all: Report;
  candidates: CandidateRow[];
}

export const EVAL = evalJson as unknown as EvalData;
export const CALIBRATION = calibrationJson as unknown as Calibration;
export const PARAMS = paramsJson as GateParams & { tau: number };

export const pct = (x: number, d = 1) => `${(x * 100).toFixed(d)}%`;
export const ci = (c: [number, number]) => `${pct(c[0])} to ${pct(c[1])}`;

export function fmtNum(v: number | string | undefined): string {
  if (v === undefined) return '';
  if (typeof v === 'string') return v;
  if (Number.isNaN(v)) return 'NaN';
  if (!Number.isFinite(v)) return v > 0 ? 'Infinity' : '-Infinity';
  if (v === 0) return '0';
  const a = Math.abs(v);
  if (a >= 1e5 || a < 1e-3) return v.toExponential(3);
  return Number(v.toPrecision(6)).toString();
}

export function fmtUlp(v: number | string | undefined): string {
  if (v === undefined) return '';
  if (typeof v === 'string' || !Number.isFinite(v)) return 'NaN/Inf';
  if (v >= 1000) return `${Math.round(v).toLocaleString('en-US')}`;
  if (v >= 10) return v.toFixed(1);
  return v.toFixed(2);
}
