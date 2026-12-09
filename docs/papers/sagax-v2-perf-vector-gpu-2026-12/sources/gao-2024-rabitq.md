https://arxiv.org/abs/2405.12497
https://lancedb.com/blog/benchmarking-rabitq-on-lancedb/

Gao, Long. "RaBitQ: Quantizing High-Dimensional Vectors with a Theoretical Error Bound for Approximate Nearest Neighbor Search". ACM SIGMOD 2024 (and multi-bit extension SIGMOD 2025).

Load-bearing facts:
- RaBitQ centers, normalizes, and randomly rotates vectors before 1-bit (or multi-bit) quantization, yielding a sharp theoretical error bound on inner product and Euclidean distance rather than heuristic PQ codebooks.
- Distance estimation runs via bitwise `AND` + `POPCNT` instructions (~21x memory reduction vs `f32` in DuckDB's `hnsw_acorn` integration, high recall@10 ~96.8% with multi-bit / rescore).
- Combined with fast rescoring of top candidates against full-precision vectors, RaBitQ beats IVF_PQ on both QPS/core and recall.

Critique / relevance to SAGAX:
- Validates adding first-class `FixedVectorF16`, `FixedVectorI8`, and `FixedVectorBits` (`Buf<u64>`) column types + `popcnt`-based Hamming/asymmetric binary distance primitives in `sagax-simd` with zero external libraries.
