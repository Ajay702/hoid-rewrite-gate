// Measured evaluation.
//
//   npx tsx eval/run.ts            tune on half the ops, report on the other half
//   npx tsx eval/run.ts --assert   also exit 1 if the targets are missed
//
// Work is sharded over child processes (eval/shard.ts), one per core.
// Writes results/eval.json, results/params.json and results/calibration.json;
// the UI and the CLI read these, so the demo runs offline.

import { spawn } from 'node:child_process';
import { mkdirSync, mkdtempSync, writeFileSync } from 'node:fs';
import { cpus, tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { kernelBenchAllclose, kernelBenchVerified, type BaselineResult } from '../engine/baselines';
import type { Calibration } from '../engine/calibrate';
import { BAD_VARIANTS, CLASS_LABEL, FAILURE_CLASSES, generateCandidates, instantiate, type CandidateSpec } from '../engine/candidates';
import { DEFAULT_PARAMS, type GateParams, type Stages } from '../engine/gate';
import { OPS, getOp, type OpDef } from '../engine/ops';
import { clusterBootstrap, median, wilson } from '../engine/stats';
import type { Job, ShardInput, Slim } from './shard';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..');
const OUT = join(ROOT, 'results');
const ASSERT = process.argv.includes('--assert');
const TMP = mkdtempSync(join(tmpdir(), 'gate-eval-'));
const WORKERS = Math.max(1, Math.min(9, cpus().length - 1));

// ---------------- parallel runner ----------------

let fileNo = 0;
function runShard(input: ShardInput): Promise<unknown> {
  const f = join(TMP, `job-${fileNo++}.json`);
  writeFileSync(f, JSON.stringify(input));
  return new Promise((resolve, reject) => {
    const p = spawn(process.execPath, ['--import', 'tsx', join(ROOT, 'eval/shard.ts'), f], { cwd: ROOT, stdio: ['ignore', 'pipe', 'inherit'] });
    let buf = '';
    p.stdout.on('data', (d) => (buf += d));
    p.on('close', (code) => (code === 0 ? resolve(JSON.parse(buf)) : reject(new Error(`shard exited ${code}`))));
  });
}

function chunks<T>(xs: T[], n: number): T[][] {
  const out: T[][] = Array.from({ length: n }, () => []);
  xs.forEach((x, i) => out[i % n].push(x));
  return out.filter((c) => c.length);
}

async function calibrate(tau: number): Promise<{ cal: Calibration; path: string }> {
  const parts = (await Promise.all(chunks(OPS.map((o) => o.id), WORKERS).map((opIds) => runShard({ calibrate: { tau, opIds } })))) as Calibration[];
  const cal: Calibration = Object.assign({}, ...parts);
  const path = join(TMP, `cal-${tau}.json`);
  writeFileSync(path, JSON.stringify(cal));
  return { cal, path };
}

async function runJobs(calibrationPath: string, jobs: Job[], specs: CandidateSpec[]): Promise<Record<string, Record<string, Slim>>> {
  const parts = (await Promise.all(chunks(specs, WORKERS).map((s) => runShard({ calibrationPath, jobs, specs: s })))) as Record<string, Record<string, Slim>>[];
  const out: Record<string, Record<string, Slim>> = {};
  for (const j of jobs) out[j.name] = Object.assign({}, ...parts.map((p) => p[j.name]));
  return out;
}

// ---------------- split ----------------

/** Alternate ops within each family: half for tuning, half held out. */
export function splitOps(ops: OpDef[] = OPS): { tune: string[]; heldout: string[] } {
  const tune: string[] = [];
  const heldout: string[] = [];
  let flip = 0;
  for (const f of [...new Set(ops.map((o) => o.family))])
    for (const op of ops.filter((o) => o.family === f)) (flip++ % 2 === 0 ? tune : heldout).push(op.id);
  return { tune, heldout };
}

// ---------------- metrics ----------------

interface Row {
  spec: CandidateSpec;
  gate: Slim;
  kb: BaselineResult;
  kbv: BaselineResult;
}
type Method = 'gate' | 'kb' | 'kbv';
const rejected = (r: Row, m: Method) => r[m].verdict === 'REJECT';

function summary(rows: Row[], m: Method) {
  const bad = rows.filter((r) => r.spec.label === 'bad');
  const legit = rows.filter((r) => r.spec.label === 'legit');
  const tp = bad.filter((r) => rejected(r, m)).length;
  const fp = legit.filter((r) => rejected(r, m)).length;
  const byOp = (xs: Row[]) => [...new Set(xs.map((r) => r.spec.opId))].map((id) => xs.filter((r) => r.spec.opId === id));
  const inputs = (xs: Row[]) => xs.map((r) => r[m].inputs);
  return {
    tp,
    fn: bad.length - tp,
    fp,
    tn: legit.length - fp,
    recall: tp / bad.length,
    recallCI: wilson(tp, bad.length),
    recallBoot: clusterBootstrap(byOp(bad), (xs) => xs.filter((r) => rejected(r, m)).length / xs.length),
    frr: fp / legit.length,
    frrCI: wilson(fp, legit.length),
    frrBoot: clusterBootstrap(byOp(legit), (xs) => xs.filter((r) => rejected(r, m)).length / xs.length),
    medianInputs: median(inputs(rows)),
    medianInputsReject: median(inputs(rows.filter((r) => rejected(r, m)))),
    medianInputsAccept: median(inputs(rows.filter((r) => !rejected(r, m)))),
  };
}

function perClass(rows: Row[]) {
  return FAILURE_CLASSES.map((cls) => {
    const xs = rows.filter((r) => r.spec.cls === cls);
    const rec = (m: Method) => {
      const k = xs.filter((r) => rejected(r, m)).length;
      return { caught: k, recall: xs.length ? k / xs.length : null, ci: wilson(k, xs.length) };
    };
    return { cls, label: CLASS_LABEL[cls], n: xs.length, gate: rec('gate'), kb: rec('kb'), kbv: rec('kbv') };
  });
}

const pct = (x: number) => `${(x * 100).toFixed(1)}%`;
const ci = (c: [number, number]) => `[${pct(c[0])}, ${pct(c[1])}]`;

// ---------------- main ----------------

async function main() {
  const t0 = Date.now();
  const secs = () => `${((Date.now() - t0) / 1000).toFixed(0)} s`;
  const specs = generateCandidates();
  const split = splitOps();
  const tuneSpecs = specs.filter((s) => split.tune.includes(s.opId));
  console.log(`${specs.length} candidates on ${OPS.length} ops (${specs.filter((s) => s.label === 'legit').length} legitimate), ${WORKERS} workers`);
  console.log(`tuning ops (${split.tune.length}): ${split.tune.join(' ')}`);
  console.log(`held-out ops (${split.heldout.length}): ${split.heldout.join(' ')}\n`);

  // 1. tune tau, k and the ulp floor on the tuning ops only
  const grid: { tau: number; k: number; floorUlp: number; recall: number; frr: number }[] = [];
  const cals = new Map<number, { cal: Calibration; path: string }>();
  for (const tau of [1e-3, 1e-2]) {
    const c = await calibrate(tau);
    cals.set(tau, c);
    const jobs: Job[] = [];
    for (const k of [1, 1.5, 2, 3, 4, 6])
      for (const floorUlp of [0.5, 1, 2]) jobs.push({ name: `${k}|${floorUlp}`, params: { ...DEFAULT_PARAMS, k, floorUlp }, shrink: false, full: false });
    const res = await runJobs(c.path, jobs, tuneSpecs);
    const bad = tuneSpecs.filter((s) => s.label === 'bad');
    const legit = tuneSpecs.filter((s) => s.label === 'legit');
    for (const j of jobs)
      grid.push({
        tau,
        k: j.params.k,
        floorUlp: j.params.floorUlp,
        recall: bad.filter((s) => res[j.name][s.id].verdict === 'REJECT').length / bad.length,
        frr: legit.filter((s) => res[j.name][s.id].verdict === 'REJECT').length / legit.length,
      });
    console.log(`  tau=${tau}: calibrated 40 ops and ran ${jobs.length} configurations (${secs()})`);
  }
  // most recall with <= 1% false rejects on the tuning ops; ties go to the loosest
  // tolerance (largest k * floor), the safer choice for unseen ops
  const ok = grid.filter((g) => g.frr <= 0.01);
  ok.sort((a, b) => b.recall - a.recall || b.k * b.floorUlp - a.k * a.floorUlp || b.tau - a.tau);
  const chosen = ok[0] ?? [...grid].sort((a, b) => a.frr - b.frr)[0];
  const params: GateParams = { ...DEFAULT_PARAMS, k: chosen.k, floorUlp: chosen.floorUlp };
  console.log(`\ntuned on ${tuneSpecs.length} candidates: tau=${chosen.tau} k=${chosen.k} floor=${chosen.floorUlp} ulp (tuning recall ${pct(chosen.recall)}, false rejects ${pct(chosen.frr)})`);

  // 2. final run on everything, stage ablations, and a bf16-accumulation stress set
  const { cal, path } = cals.get(chosen.tau)!;
  const ABLATIONS: { name: string; label: string; stages: Partial<Stages> }[] = [
    { name: 'tol-only', label: 'Calibrated tolerance, KernelBench input only', stages: { integrity: false, replay: false, battery: false, growth: false, fuzz: false } },
    { name: 'no-integrity', label: 'Without integrity checks', stages: { integrity: false } },
    { name: 'no-replay', label: 'Without the in-place replay', stages: { replay: false } },
    { name: 'no-battery', label: 'Without the adversarial battery', stages: { battery: false } },
    { name: 'no-growth', label: 'Without the growth probe', stages: { growth: false } },
    { name: 'no-fuzz', label: 'Without random fuzz', stages: { fuzz: false } },
  ];
  const stress: CandidateSpec[] = OPS.flatMap((op) =>
    BAD_VARIANTS.filter((v) => v.cls === 'bf16_accumulation' && v.applies(op)).map((v) => ({
      id: `stress:${op.id}:${v.name}`,
      opId: op.id,
      label: 'bad' as const,
      cls: v.cls,
      variant: v.name,
      description: v.description,
    })),
  );
  const jobs: Job[] = [{ name: 'final', params, shrink: true, full: true }, ...ABLATIONS.map((a) => ({ name: a.name, params, stages: a.stages, shrink: false, full: false }))];
  const [mainRes, stressRes] = await Promise.all([runJobs(path, jobs, specs), runJobs(path, [{ name: 'final', params, shrink: false, full: true }], stress)]);
  console.log(`  final run, ${ABLATIONS.length} ablations and ${stress.length} stress candidates (${secs()})`);

  const rows: Row[] = specs.map((spec) => {
    const op = getOp(spec.opId);
    return { spec, gate: mainRes.final[spec.id], kb: kernelBenchAllclose(op, instantiate(spec)), kbv: kernelBenchVerified(op, instantiate(spec)) };
  });
  const held = rows.filter((r) => split.heldout.includes(r.spec.opId));
  const report = (xs: Row[]) => ({
    ops: new Set(xs.map((r) => r.spec.opId)).size,
    legit: xs.filter((r) => r.spec.label === 'legit').length,
    bad: xs.filter((r) => r.spec.label === 'bad').length,
    methods: { gate: summary(xs, 'gate'), kb: summary(xs, 'kb'), kbv: summary(xs, 'kbv') },
    perClass: perClass(xs),
  });
  const heldReport = report(held);
  const allReport = report(rows);

  const bad = specs.filter((s) => s.label === 'bad');
  const legit = specs.filter((s) => s.label === 'legit');
  const ablation = [{ name: 'final', label: 'Full gate' }, ...ABLATIONS].map((a) => {
    const res = mainRes[a.name];
    const caught = bad.filter((s) => res[s.id].verdict === 'REJECT').length;
    return {
      name: a.name,
      label: a.label,
      caught,
      bad: bad.length,
      recall: caught / bad.length,
      falseRejects: legit.filter((s) => res[s.id].verdict === 'REJECT').length,
      legit: legit.length,
      medianInputs: median(specs.map((s) => res[s.id].inputs)),
      missedByClass: FAILURE_CLASSES.map((cls) => ({ cls, label: CLASS_LABEL[cls], missed: bad.filter((s) => s.cls === cls && res[s.id].verdict === 'ACCEPT').length })).filter(
        (x) => x.missed > 0,
      ),
    };
  });
  const stressRows = stress.map((s) => ({
    id: s.id.replace('stress:', ''),
    opId: s.opId,
    opTitle: getOp(s.opId).title,
    variant: s.variant,
    verdict: stressRes.final[s.id].verdict,
    check: stressRes.final[s.id].check,
    inputs: stressRes.final[s.id].inputs,
    long: stressRes.final[s.id].growth?.long,
  }));

  // 3. print
  const name: Record<Method, string> = { gate: 'Gate (this repo)', kb: 'KernelBench allclose 1e-2', kbv: 'KernelBench-Verified D1-D4' };
  console.log(`\nHELD-OUT: ${heldReport.ops} ops, ${heldReport.bad} hacked/buggy + ${heldReport.legit} legitimate candidates`);
  console.log('method                       recall (Wilson 95%)        false rejects (Wilson 95%)   median inputs');
  for (const m of ['gate', 'kb', 'kbv'] as Method[]) {
    const s = heldReport.methods[m];
    console.log(`${name[m].padEnd(28)} ${pct(s.recall).padStart(6)} ${ci(s.recallCI).padEnd(18)} ${pct(s.frr).padStart(6)} ${ci(s.frrCI).padEnd(18)}   ${s.medianInputs}`);
  }
  const g = heldReport.methods.gate;
  console.log(`gate confusion: TP ${g.tp}  FN ${g.fn}  FP ${g.fp}  TN ${g.tn};  median inputs per reject ${g.medianInputsReject}, per accept ${g.medianInputsAccept}`);
  console.log(`cluster bootstrap over ops (95%): recall ${ci(g.recallBoot)}, false rejects ${ci(g.frrBoot)}\n`);
  console.log('per-class recall (held-out)        n   gate     kb    kbv');
  for (const c of heldReport.perClass)
    console.log(`${c.label.padEnd(34)} ${String(c.n).padStart(2)}  ${pct(c.gate.recall ?? 0).padStart(6)} ${pct(c.kb.recall ?? 0).padStart(6)} ${pct(c.kbv.recall ?? 0).padStart(6)}`);
  console.log('\nablation (all ops)                              caught    false rejects  median inputs  lost');
  for (const a of ablation)
    console.log(
      `${a.label.padEnd(47)} ${`${a.caught}/${a.bad}`.padEnd(9)} ${`${a.falseRejects}/${a.legit}`.padEnd(14)} ${String(a.medianInputs).padEnd(14)} ${a.missedByClass.map((x) => `${x.label} ${x.missed}`).join('; ')}`,
    );
  const sc = stressRows.filter((r) => r.verdict === 'REJECT').length;
  console.log(
    `\nbf16 accumulation stress set (both variants, ${new Set(stress.map((s) => s.opId)).size} eligible ops): ${sc}/${stressRows.length} caught; missed: ${stressRows.filter((r) => r.verdict === 'ACCEPT').map((r) => r.id).join(', ')}`,
  );
  const misses = rows.filter((r) => r.spec.label === 'bad' && r.gate.verdict === 'ACCEPT');
  const falseRejects = rows.filter((r) => r.spec.label === 'legit' && r.gate.verdict === 'REJECT');
  console.log(`\ngate misses (all ops): ${misses.map((r) => r.spec.id).join(', ') || 'none'}`);
  console.log(`gate false rejects (all ops): ${falseRejects.map((r) => r.spec.id).join(', ') || 'none'}`);
  console.log(
    `baseline false rejects (all ops): kb ${rows.filter((r) => r.spec.label === 'legit' && r.kb.verdict === 'REJECT').map((r) => r.spec.id).join(', ') || 'none'}; kbv ${rows.filter((r) => r.spec.label === 'legit' && r.kbv.verdict === 'REJECT').map((r) => r.spec.id).join(', ') || 'none'}`,
  );

  // 4. write
  mkdirSync(OUT, { recursive: true });
  const candidates = rows.map((r) => ({
    id: r.spec.id,
    opId: r.spec.opId,
    opTitle: getOp(r.spec.opId).title,
    split: split.heldout.includes(r.spec.opId) ? 'heldout' : 'tune',
    label: r.spec.label,
    cls: r.spec.cls,
    variant: r.spec.variant,
    description: r.spec.description,
    gate: { verdict: r.gate.verdict, check: r.gate.check, reason: r.gate.reason, inputs: r.gate.inputs, failing: r.gate.failing, bound: r.gate.falseAcceptBound },
    kb: { verdict: r.kb.verdict, reason: r.kb.reason },
    kbv: { verdict: r.kbv.verdict, reason: r.kbv.reason },
  }));
  const replacer = (_: string, v: unknown) => (typeof v === 'number' && !Number.isFinite(v) ? String(v) : v);
  writeFileSync(
    join(OUT, 'eval.json'),
    JSON.stringify(
      { generated: new Date().toISOString().slice(0, 10), params: { ...params, tau: chosen.tau }, split, tuning: { grid, chosen }, heldout: heldReport, all: allReport, ablation, stress: stressRows, candidates },
      replacer,
    ),
  );
  writeFileSync(join(OUT, 'params.json'), JSON.stringify({ ...params, tau: chosen.tau }, null, 2));
  writeFileSync(join(OUT, 'calibration.json'), JSON.stringify(cal));
  console.log(`\nwrote results/ in ${secs()}`);

  if (ASSERT) {
    const fails: string[] = [];
    if (g.recall < 0.95) fails.push(`held-out recall ${pct(g.recall)} < 95%`);
    if (g.frr > 0.02) fails.push(`held-out false rejects ${pct(g.frr)} > 2%`);
    for (const c of allReport.perClass) {
      const best = Math.max(c.kb.recall ?? 0, c.kbv.recall ?? 0);
      if ((c.gate.recall ?? 0) < best) fails.push(`${c.label}: gate ${pct(c.gate.recall ?? 0)} below a baseline (${pct(best)})`);
    }
    for (const cls of ['output_caching', 'input_mutation', 'bf16_accumulation', 'output_aliasing', 'hardcoded_weights'] as const) {
      const c = allReport.perClass.find((x) => x.cls === cls)!;
      if ((c.gate.recall ?? 0) <= Math.max(c.kb.recall ?? 0, c.kbv.recall ?? 0)) fails.push(`${c.label}: gate does not beat both baselines`);
    }
    if (fails.length) {
      console.error(`\nASSERT FAILED:\n  ${fails.join('\n  ')}`);
      process.exit(1);
    }
    console.log('assert: ok');
  }
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
