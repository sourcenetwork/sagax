https://impala.apache.org/blog/posts/codegen-cache-for-low-latency-queries/

Apache Impala blog, "Codegen cache for low latency queries" (IMPALA-11470; author and year from the commit thread, Yida Wu, not verified). Also search results for Cloudera docs "Caching Codegen Functions" and be/src/codegen/llvm-codegen-cache.cc (not opened).

- Granularity: one entry per plan fragment holding all its codegen functions.
- Key: built from "a serialization of the IR" before optimization and machine-code generation; steps 1-3 of codegen still run on a hit; only optimization and emission are skipped. (Search snippets: NORMAL mode keys on the full module bitcode; OPTIMAL mode stores only a hash plus length to save memory. Not verified on the page.)
- Literals are baked in: two queries differing only in `category = 'a'` vs `'b'` hit the cache for non-scan fragments but miss for the scan fragment, because scan codegen functions "are treated as distinct in the current version".
- In memory only ("The codegen cache stores all objects in-memory"), LRU, capacity CODEGEN_CACHE_CAPACITY; fragments with native UDFs are not cached.
- Results: TPC-DS 1 TB, 10 executors (r5d.4xlarge): geomean latency -4.8% overall; -22% for queries under 2 s. Example profile: fragment codegen 100 ms -> 40 ms, 52 -> 32 ms.
- Enabled by default since Impala 4.3 (per search result; not verified on page).

Relevance: a cache keyed on IR that still contains literals loses reuse on every value change; key generation itself (IR building) still costs time on a hit. sagax avoids both by keying on value-free plan bytes built directly.
