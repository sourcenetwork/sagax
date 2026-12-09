# SUMMARY-filtered-ann-2025-systems

Claim: Production vector engines (Qdrant, Milvus, pgvector 0.8+) avoid recall collapse by combining payload-bitmap pre-filtering, iterative paginated index scans, and dynamic fallback to bitmapped SIMD brute-force scans below a low-selectivity threshold.

Method: Architecture documentation and empirical comparisons across Qdrant, Milvus (Filtered-DiskANN), and pgvector iterative scans.

Result: Iterative index scans eliminate `< k` short-result failures; Qdrant keeps filtered latency low (1-3 ms) by switching to bitmapped brute-force scan when selectivity is tiny.

Evidence tier: 2 (vendor engineering documentation and system architectures).

Performance: Dynamic switching prevents graph traversal overhead from exceeding a cache-resident linear SIMD scan on small filtered subsets.

Correctness: Iterative cursor pagination in `Step::NeedAnn` guarantees `k` valid post-filtered results whenever at least `k` rows satisfy the predicate.

Relevance: Defines the cursor, bitmap pushdown, and exact-rerank pipeline for `PlanNode::VectorIndexScan` in Phase 6.
