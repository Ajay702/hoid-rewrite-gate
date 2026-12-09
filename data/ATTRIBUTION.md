# Data attribution

- `kernelbench/level1`, `kernelbench/level2`: 40 reference modules from
  KernelBench, https://github.com/ScalingIntelligence/KernelBench (MIT, licence in
  `kernelbench/LICENSE`, (c) 2023 Anne Ouyang, Simon Guo, Azalia Mirhoseini,
  Scaling Intelligence Lab, Stanford). Kept unmodified for reference; the
  TypeScript ports in `engine/ops.ts` follow their forward() line by line at
  reduced shapes.
- Baseline transforms D1-D4 follow KernelBench-Verified (Zhang et al., arXiv
  2607.16241, CC BY 4.0; code at github.com/facebookresearch/kernel_bench_verified, MIT).
  Re-implemented here from the paper's description; no code copied.
- Failure classes follow the taxonomies in KernelBench-Verified and Kernel
  Contracts (arXiv 2604.22032). The labelled candidate rewrites in
  `engine/candidates.ts` are synthetic and written for this repo.
