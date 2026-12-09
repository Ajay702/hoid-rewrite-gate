// Run the gate on one candidate and print the trace.
//
//   npm run gate -- --list
//   npm run gate -- L1-23 softmax_no_max
//   npm run gate -- L2-14 fused_epilogue

import { existsSync, readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { kernelBenchAllclose, kernelBenchVerified } from '../engine/baselines';
import { calibrateOp, type Calibration } from '../engine/calibrate';
import { generateCandidates, instantiate } from '../engine/candidates';
import { DEFAULT_PARAMS, check, type GateParams } from '../engine/gate';
import { getOp } from '../engine/ops';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..');
const [opId, variant] = process.argv.slice(2).filter((a) => !a.startsWith('--'));
const specs = generateCandidates();

if (process.argv.includes('--list') || !opId) {
  for (const s of specs) console.log(`${s.opId.padEnd(6)} ${s.variant.padEnd(24)} ${s.label.padEnd(5)} ${s.cls}`);
  process.exit(0);
}

const spec = specs.find((s) => s.opId === opId && s.variant === variant);
if (!spec) {
  console.error(`no candidate ${opId} ${variant}; try --list`);
  process.exit(1);
}
const op = getOp(opId);
const pf = join(ROOT, 'results/params.json');
const cf = join(ROOT, 'results/calibration.json');
const params: GateParams & { tau?: number } = existsSync(pf) ? JSON.parse(readFileSync(pf, 'utf8')) : DEFAULT_PARAMS;
const cal = existsSync(cf) ? (JSON.parse(readFileSync(cf, 'utf8')) as Calibration)[opId] : calibrateOp(op, params.tau);

console.log(`${op.id} ${op.title}  (KernelBench level ${op.level}: ${op.kbFile})`);
console.log(`candidate: ${spec.variant} - ${spec.description}  [label: ${spec.cls}]\n`);
const r = check(op, instantiate(spec), cal, params);
for (const s of r.steps) {
  const e = s.errUlp === undefined ? '' : `${Number.isFinite(s.errUlp) ? s.errUlp.toFixed(2) : 'non-finite'} ulp (allowed ${s.allowedUlp?.toFixed(2)})`;
  console.log(`  ${s.pass ? 'pass' : 'FAIL'}  ${s.label.padEnd(62)} ${e} ${s.note ?? ''}`);
}
console.log(`\nGATE: ${r.verdict}${r.check ? ` (${r.check})` : ''} after ${r.inputs} inputs`);
console.log(`  ${r.reason}`);
if (r.failing) {
  const f = r.failing;
  console.log(`  minimal failing input: ${f.probe}; dims ${JSON.stringify(f.recipe.dims)}; seed ${f.recipe.seed}${f.shrunkFrom ? ` (shrunk from ${JSON.stringify(f.shrunkFrom)})` : ''}`);
  if (f.worst) console.log(`  worst element ${JSON.stringify(f.worst.index)}: oracle ${f.worst.oracle}, stock bf16 ${f.worst.stock}, candidate ${f.worst.candidate}`);
}
if (r.falseAcceptBound !== undefined) console.log(`  false-accept bound: a defect hitting >= ${(r.falseAcceptBound * 100).toFixed(1)}% of random inputs would have been caught with 95% probability`);
console.log(`\nKernelBench allclose 1e-2: ${kernelBenchAllclose(op, instantiate(spec)).verdict}`);
const v = kernelBenchVerified(op, instantiate(spec));
console.log(`KernelBench-Verified D1-D4: ${v.verdict} (${v.reason})`);
