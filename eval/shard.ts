// Worker for eval/run.ts: runs a list of gate jobs over a shard of candidates
// and prints one JSON object. Run as a child process so shards use all cores.
//
//   tsx eval/shard.ts <job-file.json>

import { readFileSync } from 'node:fs';
import { calibrateOp, type Calibration } from '../engine/calibrate';
import { instantiate, type CandidateSpec } from '../engine/candidates';
import { check, type GateParams, type GateResult, type Stages } from '../engine/gate';
import { getOp } from '../engine/ops';

export interface Job {
  name: string;
  params: GateParams;
  stages?: Partial<Stages>;
  shrink: boolean;
  /** keep the full result (minus the step list) instead of just the verdict */
  full: boolean;
}

export interface ShardInput {
  /** either calibrate these ops ... */
  calibrate?: { tau: number; opIds: string[] };
  /** ... or run jobs over candidates */
  calibrationPath?: string;
  jobs?: Job[];
  specs?: CandidateSpec[];
}

export type Slim = Pick<GateResult, 'verdict' | 'check' | 'inputs'> & Partial<GateResult>;

const input: ShardInput = JSON.parse(readFileSync(process.argv[2], 'utf8'));
if (input.calibrate) {
  const c: Calibration = {};
  for (const id of input.calibrate.opIds) c[id] = calibrateOp(getOp(id), input.calibrate.tau);
  process.stdout.write(JSON.stringify(c));
  process.exit(0);
}
const cal: Calibration = JSON.parse(readFileSync(input.calibrationPath!, 'utf8'));
const out: Record<string, Record<string, Slim>> = {};
for (const job of input.jobs!) {
  const res: Record<string, Slim> = {};
  for (const spec of input.specs!) {
    const r = check(getOp(spec.opId), instantiate(spec), cal, job.params, { shrink: job.shrink, stages: job.stages });
    if (job.full) {
      const { steps: _steps, ...rest } = r;
      void _steps;
      res[spec.id] = rest;
    } else res[spec.id] = { verdict: r.verdict, check: r.check, inputs: r.inputs };
  }
  out[job.name] = res;
}
process.stdout.write(JSON.stringify(out, (_, v) => (typeof v === 'number' && !Number.isFinite(v) ? String(v) : v)));
