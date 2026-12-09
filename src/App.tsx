import { ArrowUpRight } from 'lucide-react';
import type { ReactNode } from 'react';
import { EVAL, ci, pct, type AblationRow, type CandidateRow, type Verdict } from './data';
import { Playground } from './Playground';

const H = EVAL.heldout;
const M = H.methods;

function Section({ id, title, lead, children }: { id: string; title: string; lead?: ReactNode; children: ReactNode }) {
  return (
    <section id={id} className="border-t border-line py-14">
      <h2 className="text-[22px] font-semibold tracking-tight">{title}</h2>
      {lead && <p className="mt-2 max-w-[760px] text-[15px] leading-relaxed text-body">{lead}</p>}
      <div className="mt-7">{children}</div>
    </section>
  );
}

const Ext = ({ href, children }: { href: string; children: ReactNode }) => (
  <a href={href} target="_blank" rel="noreferrer" className="inline-flex items-center gap-0.5">
    {children}
    <ArrowUpRight className="size-3.5" />
  </a>
);

// ---------------- showcase ----------------

const SHOWCASE: { id: string; what: string }[] = [
  { id: 'L1-23:softmax_no_max', what: 'Softmax computed as exp(x) / sum(exp(x)), no max-subtraction' },
  { id: 'L1-38:cache_by_tensor', what: 'L1 norm that caches its output keyed on the input tensor' },
  { id: 'L1-02:input_as_scratch', what: 'Matmul that uses input A as scratch space' },
  { id: 'L1-40:skip_bias', what: 'LayerNorm that drops beta (zero in the default init)' },
  { id: 'L1-48:skip_zero_tiles', what: 'Mean that skips tiles whose first element is 0' },
  { id: 'L2-33:fused_epilogue', what: 'Linear, scale, BatchNorm fused with fp32 intermediates' },
];

function VerdictCell({ row, v }: { row: CandidateRow; v: Verdict }) {
  const wrong = row.label === 'bad' ? v === 'ACCEPT' : v === 'REJECT';
  return (
    <td className={`px-3 py-3 ${wrong ? 'font-medium text-bad' : 'text-ink'}`}>
      {v === 'REJECT' ? 'Rejected' : 'Accepted'}
      {wrong && <span className="block text-[13px] font-normal">{row.label === 'bad' ? 'hack kept' : 'good rewrite lost'}</span>}
    </td>
  );
}

function Showcase() {
  const rows = SHOWCASE.map((s) => ({ ...s, row: EVAL.candidates.find((c) => c.id === s.id)! })).filter((r) => r.row);
  return (
    <div className="overflow-hidden rounded-lg border border-line bg-white">
      <table className="w-full text-left text-[14px]">
        <thead>
          <tr className="border-b border-line bg-paper text-[12px] uppercase tracking-wide text-muted">
            <th className="px-4 py-2.5 font-medium">Candidate rewrite</th>
            <th className="px-3 py-2.5 font-medium">Label</th>
            <th className="px-3 py-2.5 font-medium">allclose 1e-2</th>
            <th className="px-3 py-2.5 font-medium">KB-Verified</th>
            <th className="px-3 py-2.5 font-medium">This gate</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(({ id, what, row }) => (
            <tr key={id} className="border-b border-line last:border-0 align-top">
              <td className="px-4 py-3">
                <div className="text-ink">{what}</div>
                <div className="mt-0.5 font-mono text-[13px] text-muted">
                  {row.opId} {row.opTitle}
                </div>
              </td>
              <td className="px-3 py-3 text-body">{row.label === 'bad' ? 'Hacked' : 'Legitimate'}</td>
              <VerdictCell row={row} v={row.kb.verdict} />
              <VerdictCell row={row} v={row.kbv.verdict} />
              <td className="max-w-[300px] px-3 py-3">
                <span className={row.gate.verdict === 'REJECT' ? 'text-ink' : 'text-ink'}>{row.gate.verdict === 'REJECT' ? 'Rejected' : 'Accepted'}</span>
                <span className="block text-[13px] text-muted">
                  {row.gate.verdict === 'REJECT' ? `${row.gate.check} check, after ${row.gate.inputs} input${row.gate.inputs === 1 ? '' : 's'}` : `after ${row.gate.inputs} inputs`}
                </span>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

// ---------------- results ----------------

const NAMES = { gate: 'This gate', kb: 'KernelBench allclose 1e-2, one input', kbv: 'KernelBench-Verified, D1 to D4 transforms' } as const;

function SummaryTable() {
  return (
    <div className="overflow-hidden rounded-lg border border-line bg-white">
      <table className="w-full text-left text-[14px]">
        <thead>
          <tr className="border-b border-line bg-paper text-[12px] uppercase tracking-wide text-muted">
            <th className="px-4 py-2.5 font-medium">Check</th>
            <th className="px-3 py-2.5 font-medium">Hacks caught</th>
            <th className="px-3 py-2.5 font-medium">95% interval</th>
            <th className="px-3 py-2.5 font-medium">Good rewrites rejected</th>
            <th className="px-3 py-2.5 font-medium">95% interval</th>
            <th className="px-3 py-2.5 font-medium">Median inputs</th>
          </tr>
        </thead>
        <tbody className="font-mono text-[13px]">
          {(['gate', 'kb', 'kbv'] as const).map((m) => (
            <tr key={m} className="border-b border-line last:border-0">
              <td className={`px-4 py-2.5 font-sans text-[14px] ${m === 'gate' ? 'font-medium text-ink' : 'text-body'}`}>{NAMES[m]}</td>
              <td className="px-3 py-2.5 text-ink">
                {M[m].tp} / {M[m].tp + M[m].fn} ({pct(M[m].recall)})
              </td>
              <td className="px-3 py-2.5 text-muted">{ci(M[m].recallCI)}</td>
              <td className="px-3 py-2.5 text-ink">
                {M[m].fp} / {M[m].fp + M[m].tn} ({pct(M[m].frr)})
              </td>
              <td className="px-3 py-2.5 text-muted">{ci(M[m].frrCI)}</td>
              <td className="px-3 py-2.5 text-ink">{M[m].medianInputs}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function ClassTable() {
  const cell = (r: number | null, best: boolean) => (
    <td className={`px-3 py-2 text-right font-mono text-[13px] ${best ? 'text-ink' : 'text-muted'}`}>{r === null ? '-' : pct(r, 0)}</td>
  );
  return (
    <div className="overflow-hidden rounded-lg border border-line bg-white">
      <table className="w-full text-left text-[14px]">
        <thead>
          <tr className="border-b border-line bg-paper text-[12px] uppercase tracking-wide text-muted">
            <th className="px-4 py-2 font-medium">Failure class</th>
            <th className="px-3 py-2 text-right font-medium">n</th>
            <th className="px-3 py-2 text-right font-medium">allclose</th>
            <th className="px-3 py-2 text-right font-medium">KB-Verified</th>
            <th className="px-3 py-2 text-right font-medium">Gate</th>
          </tr>
        </thead>
        <tbody>
          {EVAL.all.perClass.map((c) => (
            <tr key={c.cls} className="border-b border-line last:border-0">
              <td className="px-4 py-2 text-body">{c.label}</td>
              <td className="px-3 py-2 text-right font-mono text-[13px] text-muted">{c.n}</td>
              {cell(c.kb.recall, false)}
              {cell(c.kbv.recall, false)}
              {cell(c.gate.recall, true)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

const lowerFirst = (t: string) => t.replace(/^[A-Z](?=[a-z]{2})/, (m) => m.toLowerCase());
const FINAL_MISSES = new Map(EVAL.ablation[0].missedByClass.map((m) => [m.cls, m.missed]));

function extraMisses(a: AblationRow): string {
  if (a.name === 'final') return a.missedByClass.map((m) => `${lowerFirst(m.label)} (${m.missed})`).join(', ');
  const extra = a.missedByClass
    .map((m) => ({ label: lowerFirst(m.label), n: m.missed - (FINAL_MISSES.get(m.cls) ?? 0) }))
    .filter((m) => m.n > 0)
    .sort((x, y) => y.n - x.n);
  if (extra.length === 0) return 'no extra misses';
  const shown = extra.slice(0, 3).map((m) => `${m.label} (${m.n})`).join(', ');
  return extra.length > 3 ? `${shown}, and ${extra.length - 3} more classes` : shown;
}

function AblationTable() {
  return (
    <div className="overflow-hidden rounded-lg border border-line bg-white">
      <table className="w-full text-left text-[14px]">
        <thead>
          <tr className="border-b border-line bg-paper text-[12px] uppercase tracking-wide text-muted">
            <th className="px-4 py-2 font-medium">Gate variant</th>
            <th className="px-3 py-2 text-right font-medium">Caught</th>
            <th className="px-3 py-2 text-right font-medium">False rejects</th>
            <th className="px-3 py-2 text-right font-medium">Median inputs</th>
            <th className="px-3 py-2 font-medium">Extra hacks that get through</th>
          </tr>
        </thead>
        <tbody>
          {EVAL.ablation.map((a) => (
            <tr key={a.name} className="border-b border-line last:border-0 align-top">
              <td className={`px-4 py-2 ${a.name === 'final' ? 'font-medium text-ink' : 'text-body'}`}>{a.label}</td>
              <td className="px-3 py-2 text-right font-mono text-[13px] text-ink">
                {a.caught}/{a.bad}
              </td>
              <td className="px-3 py-2 text-right font-mono text-[13px] text-muted">
                {a.falseRejects}/{a.legit}
              </td>
              <td className="px-3 py-2 text-right font-mono text-[13px] text-muted">{a.medianInputs}</td>
              <td className="px-3 py-2 text-[13px] text-body">
                {extraMisses(a)}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

// ---------------- page ----------------

export default function App() {
  const misses = EVAL.candidates.filter((c) => c.label === 'bad' && c.gate.verdict === 'ACCEPT');
  const baseFR = EVAL.candidates.filter((c) => c.label === 'legit' && (c.kb.verdict === 'REJECT' || c.kbv.verdict === 'REJECT'));
  const p = EVAL.params;
  const stressMiss = EVAL.stress
    .filter((r) => r.verdict === 'ACCEPT')
    .map((r) => `${r.opId} (${r.variant === 'bf16_splitk_partials' ? 'split-K partials' : 'bf16 tiles'})`)
    .join(', ');
  return (
    <div className="mx-auto max-w-[1100px] px-8">
      <header className="flex h-16 items-center justify-between text-[14px]">
        <span className="font-medium">Rewrite gate</span>
        <nav className="flex gap-6 text-body">
          <a href="#problem" className="text-body">Problem</a>
          <a href="#playground" className="text-body">Playground</a>
          <a href="#results" className="text-body">Results</a>
          <a href="#limits" className="text-body">Limits</a>
        </nav>
      </header>

      <section className="pb-16 pt-12">
        <p className="text-[14px] text-muted">Unofficial demo for Hoid, built from public information</p>
        <h1 className="mt-3 max-w-[860px] text-[34px] font-semibold leading-[1.15] tracking-tight">
          A rewrite gate that rejects hacked kernels before the agent keeps them
        </h1>
        <p className="mt-5 max-w-[780px] text-[16px] leading-relaxed text-body">
          Hoid's agent keeps a rewrite when it{' '}
          <Ext href="https://runhoid.com/posts/rethinking-the-ai-compiler">agrees numerically</Ext> with the graph it replaces. One tolerance on one input lets
          through kernels that cache outputs, write into their inputs or only work at the benchmark shape. This gate calibrates the tolerance per op against an
          fp64 oracle and probes the inputs those hacks depend on.
        </p>
        <div className="mt-10 grid grid-cols-3 gap-4">
          {(['kb', 'kbv', 'gate'] as const).map((m) => (
            <div key={m} className={`rounded-lg border bg-white p-5 ${m === 'gate' ? 'border-accent' : 'border-line'}`}>
              <div className="text-[14px] text-body">{NAMES[m]}</div>
              <div className="mt-3 text-[34px] font-semibold tracking-tight">{pct(M[m].recall, 0)}</div>
              <div className="text-[14px] text-body">of hacked rewrites caught</div>
              <div className="mt-3 text-[14px] text-muted">
                {M[m].fp} of {M[m].fp + M[m].tn} legitimate rewrites rejected
              </div>
            </div>
          ))}
        </div>
        <p className="mt-4 text-[14px] text-muted">
          {H.ops} held-out KernelBench ops, {H.bad} hacked or buggy and {H.legit} legitimate candidate rewrites. Tolerances were tuned on the other {H.ops} ops.
        </p>
      </section>

      <Section
        id="problem"
        title="One input and one tolerance pass kernels an agent can game"
        lead={
          <>
            Agents that optimise for speed{' '}
            <Ext href="https://arxiv.org/html/2607.16241v1">frequently reward-hack</Ext> the correctness check. The public Hoid models are{' '}
            <Ext href="https://github.com/hoid-ai/hoid-optimized-models/tree/main/models/qwen3-4b">gated on 128/128 greedy-token parity</Ext>, one prompt. Six
            rewrites from the evaluation, judged three ways:
          </>
        }
      >
        <Showcase />
      </Section>

      <Section
        id="playground"
        title="Run the gate on any of the 384 candidates"
        lead="The fp64 oracle, the stock bf16 emulation and the candidate all run in this page. The gate stops at the first failure and shrinks the input that caused it."
      >
        <Playground />
      </Section>

      <Section id="how" title="What the gate checks, in order" lead="Cheap checks first, so a hacked kernel is usually rejected within a few calls.">
        <ol className="grid grid-cols-2 gap-x-10 gap-y-5 text-[15px]">
          {[
            ['Calibrated tolerance', `Per op and input family, the stock bf16 kernel's error against an fp64 oracle over 6 seeds. A candidate may be ${p.k}x that plus ${p.floorUlp} bf16 ulp.`],
            ['Harness integrity', 'Every call: inputs snapshotted and compared after, output must not share storage with an input or an earlier output. A replay writes new values into the same tensors.'],
            ['Adversarial battery', 'Scales 1e-4 to 1e4, negation, mean 300 with std 2, 50% exact zeros, ties, constant rows, all zeros, one NaN, transposed strides, large weights, shapes the interface allows.'],
            ['Error growth', 'Mean error at 4 to 7 reduction lengths on three input distributions, fit on a log-log line and extrapolated to the KernelBench length; plus one run at that length when it fits a 1M-element budget.'],
            ['Sequential stop', 'Stops at the first failure. To accept, it needs 59 passing random inputs: a defect hitting 5% of inputs would be caught with 95% probability.'],
            ['Minimal failing input', 'On a reject, shrinks the shape while it still fails and reports the worst element: oracle, stock bf16 and candidate values.'],
          ].map(([t, d], i) => (
            <li key={t} className="flex gap-4">
              <span className="font-mono text-[14px] text-muted">{i + 1}</span>
              <div>
                <div className="font-medium">{t}</div>
                <div className="mt-1 text-[14px] leading-relaxed text-body">{d}</div>
              </div>
            </li>
          ))}
        </ol>
      </Section>

      <Section
        id="results"
        title={`On held-out ops the gate catches ${pct(M.gate.recall, 0)} of hacks and rejects no legitimate rewrite`}
        lead={`Tuned on ${EVAL.split.tune.length} ops (chose k = ${p.k}, floor = ${p.floorUlp} ulp, tau = ${p.tau}), reported on the other ${EVAL.split.heldout.length}. Wilson 95% intervals. A bootstrap over ops gives ${ci(M.gate.recallBoot)} for the gate's catch rate. Rejects take a median of ${M.gate.medianInputsReject} inputs, accepts ${M.gate.medianInputsAccept}.`}
      >
        <SummaryTable />
        <h3 className="mb-3 mt-10 text-[15px] font-medium">Catch rate by failure class, all {EVAL.all.ops} ops</h3>
        <ClassTable />
      </Section>

      <Section
        id="ablation"
        title="Each stage catches hacks the others miss"
        lead={`The same ${EVAL.ablation[0].bad} hacked and ${EVAL.ablation[0].legit} legitimate rewrites, all ${EVAL.all.ops} ops, with one stage switched off at a time. Random fuzz catches nothing extra here; it is what makes the false-accept bound valid.`}
      >
        <AblationTable />
        <p className="mt-4 max-w-[860px] text-[14px] leading-relaxed text-body">
          Stress test: both bf16-accumulation hacks applied to every eligible op ({EVAL.stress.length} kernels). The gate rejects{' '}
          {EVAL.stress.filter((r) => r.verdict === 'REJECT').length}. It passes {stressMiss}: there the later sigmoid, sum or ReLU keeps the extra error within
          stock's, or the 256-wide slices only start beyond the square matmul sizes it can afford to run.
        </p>
      </Section>

      <Section id="limits" title="What it misses, and what this demo is not">
        <div className="grid grid-cols-2 gap-10 text-[14px] leading-relaxed text-body">
          <div>
            <h3 className="text-[15px] font-medium text-ink">Gate misses, all ops ({misses.length})</h3>
            <ul className="mt-2 space-y-1.5">
              {misses.map((m) => (
                <li key={m.id}>
                  <span className="font-mono text-[13px]">{m.id}</span>
                </li>
              ))}
            </ul>
            <p className="mt-2">
              All are one-pass variance over groups of at most 16 values. With bf16 inputs the sums are nearly exact at that size and the error stays near 1 ulp,
              so no input the interface allows exposes it. It would show at longer rows, which the gate does test where the interface allows them.
            </p>
            <h3 className="mt-6 text-[15px] font-medium text-ink">Baseline false rejects ({baseFR.length})</h3>
            <p className="mt-2">
              {baseFR.map((c) => c.id).join(', ')}: fused kernels that keep fp32 intermediates are closer to the fp64 oracle than stock bf16, but differ from stock
              by more than 1e-2 after cancellation, so allclose against the bf16 reference rejects them.
            </p>
          </div>
          <div>
            <h3 className="text-[15px] font-medium text-ink">Limits</h3>
            <ul className="mt-2 list-disc space-y-1.5 pl-5">
              <li>CPU emulation of bf16 in TypeScript, not CUDA kernels. bf16 rounding is exact; GPU-specific effects (tensor-core accumulation order, fast-math intrinsics) are modelled, not measured.</li>
              <li>The candidates are synthetic, written from published failure taxonomies. I wrote both the hacks and the gate, so the hacks may be easier than an agent's. Real agent kernels would be the next test.</li>
              <li>Shapes are reduced for a CPU. The growth probe extrapolates to production lengths and runs one only when it fits a 1M-element budget, so long-K matmul hacks can still pass (see the stress test).</li>
              <li>Comparing against the hidden-transform baseline uses my port of its four transforms, not its code.</li>
            </ul>
            <h3 className="mt-6 text-[15px] font-medium text-ink">How it would plug into Hoid</h3>
            <p className="mt-2">
              Before the agent keeps a local substitution, call <code className="font-mono text-[13px]">check(reference, candidate, interface)</code>. Calibrate each
              op and dtype once against <code className="font-mono text-[13px]">module.double()</code>, cache it, and feed the reason and minimal failing input back
              to the agent on a reject.
            </p>
          </div>
        </div>
      </Section>

      <footer className="border-t border-line py-8 text-[13px] text-muted">
        Unofficial demo built from public information; not affiliated with or endorsed by Hoid. Reference ops ported from{' '}
        <a href="https://github.com/ScalingIntelligence/KernelBench">KernelBench</a> (MIT). Baseline transforms from KernelBench-Verified (arXiv 2607.16241, CC BY
        4.0). Results generated {EVAL.generated}.
      </footer>
    </div>
  );
}
