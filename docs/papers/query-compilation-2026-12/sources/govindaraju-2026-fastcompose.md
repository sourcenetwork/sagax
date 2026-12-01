https://www.vldb.org/pvldb/vol19/p3996-govindaraju.pdf

Govindaraju, Shen, Chinta, Fernando, Pfeil, Polychroniou, Chainani (Amazon). "FastCompose: Eliminating Compilation Cold Starts in Query Execution with Composition". PVLDB 19(12):3996-4008, 2026. Deployed across Redshift (March 2026 feature).

Redshift's code cache (Sec. 1, 2)
- Each segment is compiled (C++ text, g++) into a shared library and cached; "Redshift's two-tier code cache (local per-node, remote shared [8]) achieves a hit rate above 99.9% in steady state, but this understates the cold-start problem: software upgrades clear local caches, adaptive optimization produces new plan shapes, and predicate variations generate previously unseen segments" (Sec. 2.3).
- A query is cold "when even a single segment misses the code cache, delaying the entire query" (Sec. 1).
- "The generated content determines the cache key" (Sec. 4.7): the key is the generated code, not the plan.
- Shared libraries chosen over in-memory JIT because compute nodes "periodically restart worker processes, discarding in-memory JIT code. Dynamic libraries persist across restarts" (Sec. 5).

Table 3, existing mitigations and why they fall short
- Compilation caching: "Local caches are invalidated by upgrades and evicted under memory pressure. Predicate changes and adaptive optimization produce new plans that miss even the remote cache."
- Serverless compilation: "2-3x speedup ... but a 3 s compilation reduced to 1.5 s still dominates a 100 ms query."
- Constant parameterization: "Reuses compiled code when only predicate values change, but a different number of predicates produces different code. Even with the same predicates, selectivity changes can reorder evaluation, producing new code paths. Also removes the opportunity for certain compiler optimizations."
- Separate engines (interpreter + compiler): duplicate operator implementations, semantic-equivalence testing burden.

Composition: glue code calling precompiled operators through function pointers, compiled by LLVM in milliseconds; full g++ compilation proceeds in the background and replaces it (three tiers: composed now, cached composed, compiled).

Results
- Table 5 (normalized to warm compiled cache; 48-RPU serverless): Cold Compilation 26.3x (TPC-DS 100G), 39.1x (TPC-H 100G), 2.2x (TPC-DS 3T), 1.8x (TPC-H 3T). Cold FastCompose 3.8x, 3.3x, 1.1x, 1.1x. Speedups 7.0x, 12.0x, 2.0x, 1.6x.
- Composed execution "within 10% of fully compiled execution" at 3 TB (Sec. 6.1). Compose-only is 12% (TPC-DS 100G), 22% (TPC-DS 3T), 63% (TPC-H 100G) slower than FastCompose with background compilation.
- Table 6: composition 16-49 ms at p0-p25, 91 ms median, vs 2.4-5.5 s for g++ (61x at p50).
- Table 7: object size median 43 KB composed vs 230 KB compiled.
- Table 8: enterprise dashboard, 363K queries: total duration 4.35x (cold compile) vs 1.25x (cold FastCompose) of warm.
- Remaining gap sources: nested per-tuple expression calls and tight loops that a compiler fuses (Sec. 6.1).

Relevance: a production system at fleet scale with a persistent code cache still finds cold misses dominant after upgrades and on new shapes. It also states the limits of parameterized plans that sagax adopts.
