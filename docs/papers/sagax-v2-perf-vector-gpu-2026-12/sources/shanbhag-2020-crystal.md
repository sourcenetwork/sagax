https://arxiv.org/abs/2003.05978

Shanbhag, Madden, Yu. "A Study of the Fundamental Performance Characteristics of GPUs and CPUs for Database Analytics" (Crystal). ACM SIGMOD 2020.

Load-bearing facts:
- GPU analytical execution speedups over CPUs track hardware HBM/GDDR memory-bandwidth ratios closely once operators avoid intermediate global-memory materialization.
- Crystal introduces a tile-based block-wide execution model (keeping tiles in registers/shared memory across fused `Filter -> Project -> Agg/Probe` stages) instead of per-operator kernel launches with materialized columns between operators.
- Kernel launch overhead (typically ~5-20 us per launch) and PCIe transfer overhead dominate if tiles/batches are small (e.g., 1,024 rows); GPU execution requires large device-resident batches (64K-1M+ rows) or persistent resident tables.

Critique / relevance to SAGAX:
- Explains two mandatory rules for SAGAX's GPU design:
  1. Never run GPU kernels at SAGAX's CPU `DEFAULT_CHUNK_CAP = 1024`; GPU stages require super-batch sizes (64K-1M rows) and device-resident buffer handles (`DeviceBuf`).
  2. Fuse `Filter -> Distance -> Partial TopK / Reduction` inside a single GPU kernel or tile pass rather than dispatching separate per-operator kernels.
