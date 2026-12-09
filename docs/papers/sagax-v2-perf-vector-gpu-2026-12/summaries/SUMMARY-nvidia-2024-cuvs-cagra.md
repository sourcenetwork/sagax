# SUMMARY-nvidia-2024-cuvs-cagra

Claim: GPU-native graph ANN (CAGRA) delivers up to 4.7x lower single-query latency, 33x-77x higher batched QPS, and 12.3x faster graph index construction than CPU HNSW.

Method: NVIDIA cuVS / CAGRA ICDE 2024 paper and benchmarks on Deep100M.

Result: Warp/block parallel graph traversal removes CPU pointer-chasing stalls; production engines combine GPU graph build/search with CPU serving depending on VRAM limits.

Evidence tier: 1 (ICDE 2024 paper + official RAPIDS cuVS docs).

Performance: High-QPS/batch GPU vector retrieval complements CPU HNSW and brute-force SIMD scans.

Correctness: Keeping vector indices behind SAGAX's `Step::NeedAnn` + `DeviceBatch` host plug lets hosts back `VectorIndexScan` with CPU HNSW/DiskANN or GPU cuVS/CAGRA transparently with zero CUDA deps in `sagax`.

Relevance: Confirms Phase 6 (`NeedAnn`) + Phase 7 (`DeviceBatch`) cleanly unify CPU and GPU vector indices.
