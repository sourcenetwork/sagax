https://arxiv.org/abs/2403.04871

Patel, Kraft, Guestrin, Zaharia. "ACORN: Performant and Predicate-Agnostic Search Over Vector Embeddings and Structured Data". ACM SIGMOD 2024.

Load-bearing facts:
- Standard HNSW fails under selective metadata filters: post-filtering suffers recall collapse (<10% selectivity yields <k results); strict pre-filtering fractures the HNSW graph into disconnected components.
- ACORN traverses predicate subgraphs using expanded neighbor lists (`ACORN-gamma` at build time) or 2-hop neighbor exploration (`ACORN-1` at query time), maintaining high recall across arbitrary SQL predicates without per-predicate specialized indexes.

Critique / relevance to SAGAX:
- Because SAGAX keeps ANN graph storage on the host (matching SAGAX's storage boundary), SAGAX should NOT run post-filtering blindly; instead `Step::NeedAnn` must pass an optional precomputed predicate bitset (`BitsRef`) and `k * oversample` / `ef` hints into the host ANN index, plus allow selectivity-aware fallback to brute-force SIMD scan when selectivity is tiny (<1%) or when the host index supports ACORN/integrated traversal.
