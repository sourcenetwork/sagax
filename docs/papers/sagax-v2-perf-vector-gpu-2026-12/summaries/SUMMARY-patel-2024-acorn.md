# SUMMARY-patel-2024-acorn

Claim: Standard HNSW suffers severe recall collapse under selective metadata post-filtering and graph disconnection under strict pre-filtering; predicate-aware graph traversal (ACORN) preserves high recall across arbitrary SQL filters.

Method: ACM SIGMOD 2024 paper proposing expanded neighbor lists (`ACORN-gamma`) and 2-hop neighbor exploration (`ACORN-1`) over filtered subgraphs.

Result: Maintains high recall across arbitrary metadata predicate selectivities without building per-predicate specialized indices.

Evidence tier: 1 (peer-reviewed ACM SIGMOD 2024 paper).

Performance: Avoids both empty post-filter results and unindexed linear scans at moderate selectivities (1%-50%).

Correctness: Requires the ANN index to receive the filter predicate or precomputed row/doc-id bitmap (`BitsRef`) and oversampling/pagination when post-filtering residual predicates.

Relevance: Shapes `Step::NeedAnn(AnnRequest)` in Phase 6 so SAGAX passes `filter_bitmap: Option<BitsRef>` and `oversample` into host vector indices.
