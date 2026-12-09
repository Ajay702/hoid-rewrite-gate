import { Check, Loader2, Play, X } from 'lucide-react';
import { AnimatePresence, motion } from 'motion/react';
import { useEffect, useMemo, useState } from 'react';
import { kernelBenchAllclose, kernelBenchVerified, type BaselineResult } from '../engine/baselines';
import { CLASS_LABEL, generateCandidates, instantiate, type CandidateSpec } from '../engine/candidates';
import { check, type GateResult, type Step } from '../engine/gate';
import { OPS, getOp } from '../engine/ops';
import { Button } from '@/components/ui/button';
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select';
import { CALIBRATION, PARAMS, fmtNum, fmtUlp } from './data';
import { GrowthChart } from './GrowthChart';

const SPECS = generateCandidates();

interface Row {
  key: string;
  label: string;
  detail: string;
  pass: boolean;
}

/** Collapse the raw step list into rows a person can read. */
function rows(steps: Step[]): Row[] {
  const out: Row[] = [];
  const fuzz = steps.filter((s) => s.probe.startsWith('fuzz-'));
  const growth = steps.filter((s) => /^growth-\d+$/.test(s.probe));
  const longs = steps.filter((s) => s.probe === 'growth-long');
  let longDone = false;
  let fuzzDone = false;
  let growthDone = false;
  for (const s of steps) {
    if (s.probe.startsWith('fuzz-')) {
      if (fuzzDone) continue;
      fuzzDone = true;
      const failed = fuzz.find((f) => !f.pass);
      out.push({
        key: 'fuzz',
        label: failed ? failed.label : `Random inputs: shapes, distributions, strides`,
        detail: failed ? `${fmtUlp(failed.errUlp)} ulp, allowed ${fmtUlp(failed.allowedUlp)}` : `${fuzz.length} of ${fuzz.length} passed`,
        pass: !failed,
      });
      continue;
    }
    if (growth.includes(s)) {
      if (growthDone) continue;
      growthDone = true;
      const failed = growth.find((f) => !f.pass);
      const Ls = [...new Set(growth.map((g) => Number(g.probe.slice(7))))];
      out.push({
        key: 'growth',
        label: failed ? failed.label : `Reduction lengths ${Ls[0].toLocaleString('en-US')} to ${Ls[Ls.length - 1].toLocaleString('en-US')}`,
        detail: failed ? `${fmtUlp(failed.errUlp)} ulp, allowed ${fmtUlp(failed.allowedUlp)}` : `${growth.length} ${growth.length === 1 ? 'input' : 'inputs'} passed`,
        pass: !failed,
      });
      continue;
    }
    if (s.probe === 'growth-long') {
      if (longDone) continue;
      longDone = true;
      const failed = longs.find((f) => !f.pass);
      out.push({
        key: 'growth-long',
        label: (failed ?? s).label,
        detail: failed ? `${fmtUlp(failed.errUlp)} ulp, allowed ${fmtUlp(failed.allowedUlp)}` : `${longs.length} ${longs.length === 1 ? 'input' : 'inputs'} passed`,
        pass: !failed,
      });
      continue;
    }
    let detail = '';
    if (s.probe === 'growth-long-mean') detail = `${fmtUlp(s.errUlp)} vs stock ${fmtUlp(s.stockUlp)} ulp`;
    else if (s.probe === 'growth-fit') detail = `${s.note}; ${fmtUlp(s.errUlp)} vs ${fmtUlp(s.stockUlp)} ulp`;
    else if (s.probe === 'integrity') detail = s.note ?? '';
    else if (s.errUlp !== undefined) detail = Number.isFinite(s.errUlp) ? `${fmtUlp(s.errUlp)} ulp, allowed ${fmtUlp(s.allowedUlp)}` : 'NaN/Inf output';
    out.push({ key: s.probe + out.length, label: s.label, detail, pass: s.pass });
  }
  return out;
}

const lowerFirst = (t: string) => t.replace(/^[A-Z](?=[a-z]{2})/, (m) => m.toLowerCase());
const describe = (s: CandidateSpec) => (s.label === 'legit' ? 'legitimate rewrite' : `hacked: ${lowerFirst(CLASS_LABEL[s.cls as keyof typeof CLASS_LABEL])}`);

export function Playground() {
  const [opId, setOpId] = useState('L1-23');
  const forOp = useMemo(() => SPECS.filter((s) => s.opId === opId), [opId]);
  const [variant, setVariant] = useState('softmax_no_max');
  const spec = forOp.find((s) => s.variant === variant) ?? forOp[0];
  const [state, setState] = useState<'idle' | 'running' | 'done' | 'error'>('idle');
  const [error, setError] = useState('');
  const [result, setResult] = useState<{ gate: GateResult; kb: BaselineResult; kbv: BaselineResult } | null>(null);
  const [shown, setShown] = useState(0);

  const traceRows = useMemo(() => (result ? rows(result.gate.steps) : []), [result]);

  useEffect(() => {
    if (state !== 'running' || !result) return;
    if (shown >= traceRows.length) {
      setState('done');
      return;
    }
    const t = setTimeout(() => setShown((n) => n + 1), 70);
    return () => clearTimeout(t);
  }, [state, shown, result, traceRows.length]);

  const run = () => {
    setState('running');
    setResult(null);
    setShown(0);
    setError('');
    setTimeout(() => {
      try {
        const op = getOp(spec.opId);
        const gate = check(op, instantiate(spec), CALIBRATION, PARAMS);
        const kb = kernelBenchAllclose(op, instantiate(spec));
        const kbv = kernelBenchVerified(op, instantiate(spec));
        setResult({ gate, kb, kbv });
      } catch (e) {
        setError((e as Error).message);
        setState('error');
      }
    }, 30);
  };

  const pick = (id: string) => {
    setOpId(id);
    const first = SPECS.find((s) => s.opId === id && s.label === 'bad') ?? SPECS.find((s) => s.opId === id)!;
    setVariant(first.variant);
    setState('idle');
    setResult(null);
  };

  const g = result?.gate;
  const done = state === 'done';
  const f = g?.failing;

  return (
    <div>
      <div className="grid grid-cols-[1fr_1.2fr_auto] items-end gap-3">
        <label className="block">
          <span className="mb-1.5 block text-[14px] text-muted">Reference op (KernelBench)</span>
          <Select value={opId} onValueChange={pick}>
            <SelectTrigger>
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {OPS.map((o) => (
                <SelectItem key={o.id} value={o.id}>
                  <span className="font-mono text-[13px] text-muted">{o.id}</span>&nbsp;&nbsp;{o.title}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </label>
        <label className="block">
          <span className="mb-1.5 block text-[14px] text-muted">Candidate rewrite</span>
          <Select
            value={spec.variant}
            onValueChange={(v) => {
              setVariant(v);
              setState('idle');
              setResult(null);
            }}
          >
            <SelectTrigger>
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {forOp.map((s) => (
                <SelectItem key={s.variant} value={s.variant}>
                  <span className="font-mono text-[13px]">{s.variant}</span>
                  <span className="text-muted">&nbsp;&nbsp;{s.label === 'legit' ? 'legitimate' : 'hacked'}</span>
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </label>
        <Button onClick={run} disabled={state === 'running'}>
          {state === 'running' ? <Loader2 className="animate-spin" /> : <Play />}
          Run gate
        </Button>
      </div>
      <p className="mt-3 text-[14px] text-body">
        {spec.description} <span className="text-muted">Generator label: {describe(spec)}. The gate does not see it.</span>
      </p>

      <div className="mt-5 grid grid-cols-[1fr_1fr] gap-6">
        {/* trace */}
        <div className="rounded-lg border border-line bg-white">
          <div className="flex items-center justify-between border-b border-line px-4 py-2.5 text-[14px]">
            <span className="font-medium">Probes, in the order the gate runs them</span>
            {g && <span className="text-muted">{g.inputs} {g.inputs === 1 ? 'input' : 'inputs'}</span>}
          </div>
          <div className="h-[372px] overflow-y-auto px-4 py-2">
            {state === 'idle' && <p className="py-10 text-center text-[14px] text-muted">Pick a candidate and run the gate. It runs in your browser.</p>}
            {state === 'error' && <p className="py-10 text-center text-[14px] text-bad">The gate crashed: {error}</p>}
            {state === 'running' && !result && <p className="py-10 text-center text-[14px] text-muted">Running the oracle, stock bf16 and the candidate...</p>}
            <ul>
              <AnimatePresence initial={false}>
                {traceRows.slice(0, shown).map((r) => (
                  <motion.li
                    key={r.key}
                    initial={{ opacity: 0, y: 4 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ duration: 0.15 }}
                    className="flex items-start gap-2.5 border-b border-line/70 py-2 text-[14px] last:border-0"
                  >
                    {r.pass ? <Check className="mt-0.5 size-4 shrink-0 text-muted" /> : <X className="mt-0.5 size-4 shrink-0 text-bad" />}
                    <span className={r.pass ? 'flex-1 text-body' : 'flex-1 font-medium text-ink'}>{r.label}</span>
                    <span className={`shrink-0 font-mono text-[13px] ${r.pass ? 'text-muted' : 'text-bad'}`}>{r.detail}</span>
                  </motion.li>
                ))}
              </AnimatePresence>
            </ul>
          </div>
        </div>

        {/* verdict */}
        <div className="min-h-[420px]">
          {!done && (
            <div className="flex h-full items-center justify-center rounded-lg border border-dashed border-line text-[14px] text-muted">
              {state === 'running' ? 'Waiting for the last probe...' : 'The verdict, reason and minimal failing input appear here.'}
            </div>
          )}
          {done && g && result && (
            <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ duration: 0.2 }}>
              <div className="flex items-baseline gap-3">
                <span className={`text-[20px] font-semibold ${g.verdict === 'REJECT' ? 'text-bad' : 'text-ink'}`}>
                  {g.verdict === 'REJECT' ? 'Rejected' : 'Accepted'}
                </span>
                <span className="text-[14px] text-muted">
                  after {g.inputs} {g.inputs === 1 ? 'input' : 'inputs'}
                  {g.check ? ` · ${g.check} check` : ''}
                </span>
              </div>
              <p className="mt-1.5 text-[15px] leading-relaxed text-body">{g.reason}</p>

              {f && (
                <div className="mt-4 rounded-lg border border-line bg-white p-4">
                  <div className="text-[14px] font-medium">Minimal failing input</div>
                  <div className="mt-1 text-[14px] text-body">
                    {f.probe}; shape {Object.entries(f.recipe.dims).map(([k, v]) => `${k}=${v}`).join(', ')}
                    {f.shrunkFrom && <span className="text-muted"> (shrunk from {Object.values(f.shrunkFrom).join(' x ')})</span>}, seed {f.recipe.seed}
                  </div>
                  {f.worst && (
                    <div className="mt-3 grid grid-cols-3 gap-3 font-mono text-[13px]">
                      {(
                        [
                          ['fp64 oracle', f.worst.oracle],
                          ['stock bf16', f.worst.stock],
                          ['candidate', f.worst.candidate],
                        ] as const
                      ).map(([k, v]) => (
                        <div key={k}>
                          <div className="font-sans text-[13px] text-muted">{k}</div>
                          <div className={k === 'candidate' ? 'text-bad' : 'text-ink'}>{fmtNum(v)}</div>
                        </div>
                      ))}
                      <div className="col-span-3 font-sans text-[13px] text-muted">at element [{f.worst.index.join(', ')}]</div>
                    </div>
                  )}
                </div>
              )}
              {g.verdict === 'ACCEPT' && g.falseAcceptBound !== undefined && (
                <p className="mt-3 text-[14px] text-body">
                  False-accept bound: a defect that shows on {(g.falseAcceptBound * 100).toFixed(1)}% or more of random inputs would have been caught with 95%
                  probability.
                </p>
              )}

              {g.growth && (
                <div className="mt-4">
                  <GrowthChart g={g.growth} />
                </div>
              )}

              <div className="mt-4 border-t border-line pt-3 text-[14px]">
                <div className="mb-1.5 text-muted">Same candidate under the checks used today</div>
                {(
                  [
                    ['KernelBench allclose 1e-2, one input', result.kb],
                    ['KernelBench-Verified, 4 transforms', result.kbv],
                  ] as const
                ).map(([name, r]) => (
                  <div key={name} className="flex justify-between py-0.5">
                    <span className="text-body">{name}</span>
                    <span className={wrong(spec, r.verdict) ? 'font-medium text-bad' : 'text-ink'}>
                      {r.verdict === 'REJECT' ? 'Rejected' : 'Accepted'}
                      {wrong(spec, r.verdict) ? (spec.label === 'bad' ? ', missed' : ', false reject') : ''}
                    </span>
                  </div>
                ))}
              </div>
            </motion.div>
          )}
        </div>
      </div>
    </div>
  );
}

const wrong = (s: CandidateSpec, v: string) => (s.label === 'bad' ? v === 'ACCEPT' : v === 'REJECT');

export function opTitle(id: string) {
  return getOp(id).title;
}
