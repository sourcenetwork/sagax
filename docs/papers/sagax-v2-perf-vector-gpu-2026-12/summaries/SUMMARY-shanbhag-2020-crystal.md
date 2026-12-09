# SUMMARY-shanbhag-2020-crystal

Claim: GPU analytical query speedups track device memory bandwidth only when kernels fuse operators over large tile-sized batches (avoiding global-memory materialization and small-batch launch overhead).

Method: ACM SIGMOD 2020 hardware/bandwidth study and tile-based GPU execution library (Crystal).

Result: Kernel launches cost ~5-20 us and PCIe transfers bottleneck small batches; block-wide register/shared-memory tile fusion saturates GPU memory bandwidth.

Evidence tier: 1 (peer-reviewed ACM SIGMOD 2020 paper).

Performance: Proves SAGAX's `DEFAULT_CHUNK_CAP = 1024` is ~64x-1000x too small for GPU dispatch; GPU stages must consume 64K-1M+ row device-resident batches and fuse `Filter -> Distance -> Partial TopK`.

Correctness: Preserves exact equivalence with CPU stages via step-boundary fallback when batches are small (`< min_rows`) or host-resident.

Relevance: Establishes Phase 1's dual CPU/GPU tile sizing + `DeviceBuf` and Phase 7's kernel-fusion and `min_rows` gating rules.
