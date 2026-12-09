https://docs.rapids.ai/api/cuvs/stable/
https://arxiv.org/abs/2308.15136

NVIDIA RAPIDS cuVS & CAGRA ("CAGRA: Highly Parallel Graph Construction and Approximate Nearest Neighbor Search for GPUs", ICDE 2024 / arXiv).

Load-bearing facts:
- GPU graph-based ANN (CAGRA) parallelizes neighbor expansion and distance evaluation across warps/thread blocks instead of sequential CPU pointer-chasing.
- On Deep100M, CAGRA achieves up to 4.7x lower single-query latency, 33x-77x higher batched QPS (batch=10k at 90-95% recall), and up to 12.3x faster graph index construction than CPU HNSW.
- Production systems (Milvus, Elasticsearch) often build or serve ANN graphs on GPU via cuVS and seamlessly convert/rerank across GPU and CPU tiers depending on VRAM budget.

Critique / relevance to SAGAX:
- Confirms that host-owned vector indices accessed through SAGAX's `Step::NeedAnn` + `DeviceBatch` work seamlessly for GPU-accelerated ANN (CAGRA/IVF-Flat/IVF-PQ) without embedding CUDA or cuVS into `sagax` crates.
