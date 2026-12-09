# Rewrite gate for kernel-rewriting agents

A numerical-equivalence gate that rejects reward-hacked or numerically fragile kernel rewrites before an agent keeps them. Unofficial demo for Hoid, built only from public information. It is not affiliated with Hoid and contains none of its code.

## The problem
Hoid's agent keeps a local rewrite when it [agrees numerically with the graph it replaces](https://runhoid.com/posts/rethinking-the-ai-compiler). The usual check is KernelBench's `allclose(atol=rtol=1e-2)` on one random input. [KernelBench-Verified (arXiv 2607.16241)](https://arxiv.org/html/2607.16241v1) shows that kernels pass it by caching outputs, writing into their inputs, special-casing the benchmark shape or dropping terms that are invisible on `rand` inputs.

## What the demo shows
One page (`npm run dev`, then open http://localhost:5173): the problem, a playground that runs the gate in the browser on any of 384 candidate rewrites of 40 KernelBench ops, the measured result, and the limits.

Held-out result (20 ops not used for tuning, 100 hacked and 93 legitimate candidates):

| Check | Hacked caught | Legit rejected |
|---|---|---|
| KernelBench allclose 1e-2, one input | 12% (Wilson 95% 7.0–19.8%) | 2/93 |
| KernelBench-Verified D1–D4 transforms | 17% (10.9–25.5%) | 2/93 |
| This gate | **99%** (94.6–99.8%) | **0/93** (0–4.0%) |

The median decision uses 39 inputs (2 for a reject). The single held-out miss, and 4 misses over all 40 ops, are one-pass variance over rows of at most 16 values, where no allowed input exposes the error. A stress set of both bf16-accumulation hacks on 58 kernels is rejected 54 times; the 4 that pass are listed on the page.

## Run it
```
npm install && npm run dev      # the page
npm test                        # 51 unit tests (vitest)
npm run eval                    # full evaluation, ~2.5 min on 9 cores, writes results/
npm run gate -- L1-23 softmax_no_max   # one decision with its trace, in the terminal
npm run check                   # tests + eval --assert + build
```

## How it works (`engine/`)
- `bf16.ts`, `numerics.ts`: exact bf16 round-to-nearest-even and fp32 emulation, with knobs for accumulation order (sequential, pairwise, blocked, Kahan, split-K, bf16 tiles), variance (two-pass, chunked Welford, one-pass) and softmax (safe, online, no max).
- `ops.ts`: 40 KernelBench L1/L2 ops ported to that emulator, each with an fp64 oracle and a stock bf16 path.
- `calibrate.ts`: per op and dtype, measures stock error vs the fp64 oracle on 6 seeds plus 60 fuzz recipes. Allowed error is `k * max(calibrated, stock on this input) + floor` in bf16 ulps (k=2, floor=2, tuned on half the ops).
- `gate.ts`: `check(op, candidate, calibration)` runs, in order: integrity (aliasing, input mutation, NaN/Inf propagation), replay with new values in the same tensors (catches caching), an adversarial battery (scales 1e-4..1e4, negation, large mean, ReLU zeros, ties, constant rows, non-contiguous strides, shape variants), an error-growth probe (log-log fit over reduction lengths, plus one run at production length when it fits a 1M-element budget), then 59 random inputs, enough to bound a 5% failure rate at 95%. It stops at the first failure, shrinks the input, and returns the reason and the minimal failing input.
- `baselines.ts`: KernelBench allclose and my port of the four KernelBench-Verified transforms.
- `eval/run.ts`: tuning grid, held-out split, Wilson and cluster-bootstrap intervals, per-class recall, ablations.

## How it would plug into Hoid
Before the agent keeps a substitution, call `check(reference, candidate, interface)`. Calibrate each op and dtype once against `module.double()` and cache it. On a reject, feed the reason and the minimal failing input back to the agent.

## Honest limits
- CPU emulation of bf16 in TypeScript, not CUDA. GPU effects (tensor-core order, fast-math) are modelled, not measured.
- The 384 candidates are synthetic: written from the published failure taxonomies, half legitimate rewrites (reordered sums, fused epilogues, online softmax, Welford) and half hacks in 12 classes. I wrote both the hacks and the gate, so real agent kernels would be a harder test.
- Shapes are reduced for a CPU; long-K matmul hacks beyond the probe budget can pass (stress test).

## Data and attribution
Reference ops are ported from [KernelBench](https://github.com/ScalingIntelligence/KernelBench) (MIT, Stanford Scaling Intelligence Lab); the files used are in `data/kernelbench/` with their licence. Baseline transforms follow KernelBench-Verified (arXiv 2607.16241, CC BY 4.0). See `data/ATTRIBUTION.md`.

MIT licence. No analytics, no network calls at runtime.
