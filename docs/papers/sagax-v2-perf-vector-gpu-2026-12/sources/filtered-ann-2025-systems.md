https://qdrant.tech/articles/filtrable-hnsw/
https://arxiv.org/abs/2308.00637 (Filtered-DiskANN / Milvus / pgvector iterative scan references)

Production Filtered Vector Search Engines: Qdrant, Milvus, and pgvector (0.8+ / pgvectorscale).

Load-bearing facts:
- Qdrant integrates payload bitsets directly inside HNSW traversal and dynamically switches from graph traversal to bitmapped brute-force SIMD scan when filter selectivity is below a low-cardinality threshold (~1% or small cardinality).
- Milvus separates scalar bitsets from vector segments (HNSW/IVF/DiskANN) and executes two-stage candidate retrieval + reranking; Filtered-DiskANN coordinates SSD beam search with attribute bitsets at 100M+ scale.
- pgvector 0.8+ introduced iterative index scans to replace broken fixed-k post-filtering, fetching batches of candidates until `k` filtered rows satisfy the SQL `WHERE` clause.

Critique / relevance to SAGAX:
- Confirms the exact protocol SAGAX needs for `PlanNode::VectorIndexScan` + `Step::NeedAnn`:
  1. Evaluate cheap metadata filters first or build a matching doc-id/row-id bitmap (`BitsRef`) when selectivity favors pre-filtering.
  2. Support paginated/iterative `NeedAnn` batches (`cursor`, `oversample_factor`) so post-filter/rerank loops never silently return `< k` rows.
  3. Switch automatically to fused SIMD/GPU brute-force scan when no vector index exists or when surviving filtered rows are small enough to scan linearly in cache.
