# SUMMARY-gao-2024-rabitq

Claim: RaBitQ provides 1-bit (and multi-bit) binary vector quantization with a strict theoretical error bound, achieving ~21x memory compression and multi-fold QPS gains over IVF_PQ when paired with fast rescoring.

Method: ACM SIGMOD 2024 (and 2025 multi-bit) paper using centered/normalized random rotation + bitwise `AND`/`POPCNT` distance estimation.

Result: Superior recall-vs-QPS trade-off against PQ variants (e.g., ~96.8% recall@10 with multi-bit / rescoring in LanceDB benchmarks).

Evidence tier: 1 (peer-reviewed ACM SIGMOD 2024 paper + tier-2 engine benchmark).

Performance: Compresses high-dim embeddings 4x (`i8`) to 32x (`1-bit`) and evaluates distances via hardware `popcnt` instructions.

Correctness: Approximate quantization requires exact rescoring on top candidates (`rerank_exact: true`) when exact TopK semantics are required.

Relevance: Justifies adding `FixedVectorF16`, `FixedVectorI8`, and `FixedVectorBits` (`Buf<u64>`) types + `popcnt` SIMD kernels in Phases 1 and 6.
