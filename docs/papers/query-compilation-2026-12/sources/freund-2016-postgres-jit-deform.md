https://www.postgresql.org/message-id/20191204194332.eurzkwkqhlsbbd73@alap3.anarazel.de
https://www.postgresql.org/message-id/20161206232231.ajn6r5bww63v4ntu%40alap3.anarazel.de (2016 thread; numbers below from search summary, message not opened)

Andres Freund (PostgreSQL JIT author), pgsql-hackers. 2019-12-04 reply "Why JIT speed improvement is so modest?" read 2026-12-01.

Load-bearing facts (2019 reply, read):
- "The order of sequential scan memory accesses is bad. In my experiments, fixing that yields larger JIT improvements, because less time is spent stalling due to cache misses during tuple deforming (needing the tuple's natts at the start prevents out-of-order from hiding the relevant latency)."
- "The code generated for JIT isn't that good. In particular, the external memory references included in the generated code limit the optimization potential quite substantially."
- On TPC-H Q1: "we spend about 1/3 of the whole query time within TupleHashTable*", the aggregate hash computation, which is not JIT compiled as a whole; float accumulators use arrays as transition state; visibility checks (HeapTupleSatisfiesVisibility) per row; "JITing expression eval doesn't fix that."
- Proposes NOT NULL knowledge so JIT deforming becomes "a reference to an hardcoded offset".
- Dismisses third-party Q1 claims (8x, 3x) as measured before generic aggregation improvements, and a 10x columnar extension as not comparable because it processes more than one tuple at a time.

Not verified (search summary only, messages not opened): Dec 2016 WIP: TPC-H Q1 about 30.3 s without JIT vs about 24.4 s with JIT deforming and expressions (about 20%); 2018 report (Knizhnik) of up to 2x from JIT deforming with many attributes.

Relevance: JIT of decoding alone gives modest gains when the scan order stalls on memory and when the per-row work elsewhere (hashing, visibility) dominates; a layout known ahead (fixed offsets, NOT NULL) is what makes compiled deforming cheap. In the plan, the three point reads per row in defradb.rs's full scan are the analogue of the visibility cost.
