https://www.vldb.org/pvldb/vol9/p972-karpathiotakis.pdf

Karpathiotakis, Alagiannis, Ailamaki. "Fast Queries Over Heterogeneous Data Through Engine Customization" (Proteus). PVLDB 9(12), 2016. Read from the PDF, 2026-12-01.

Load-bearing facts:
- Abstract / Sec 1: Proteus generates a query engine per query over CSV, JSON and binary data via code generation (LLVM); on a real-world heterogeneous workload it is "about 3x to 9x faster than the state-of-the-art alternatives".
- Sec 4 (input plug-ins, JSON): a structural index is built on first access, one per JSON object, holding token positions and types ("Level 1"), plus an optional per-object associative array of field names ("Level 0"). If every object has the same fields in the same order (machine-generated data), Proteus verifies this while building the index, drops Level 0 and computes field positions deterministically; same for fixed-length CSV ("injects them in the code instead of using a structural index").
- Sec 4: "schema flexibility introduces overhead even when using a structural index" through bookkeeping and more complex generated code.
- Sec 4: caches: values read from verbose formats are cached in compact binary form, matched by the physical plan of the cached expression; caching is a plan operator.
- Sec 6 (TPC-H SF10 as JSON, 20 GB lineitem): structural index about 21% of the JSON size (15% for orders); building it is about 4x faster than loading into MongoDB; PostgreSQL needs 27 GB and MongoDB 30 GB for the same data. Proteus fastest on projection/aggregation queries over JSON "because its lightweight generated code path makes it more efficient for the CPU-intensive task of processing JSON entries"; MongoDB competitive with PostgreSQL only for COUNT.

Critique / hidden assumptions:
- Read-only raw files, warm OS caches, numeric fields; compile time per query is paid on every query (no cache of generated engines discussed in what was read).
- Text JSON, not a binary self-describing format; the per-row parse cost is much higher than for a length-prefixed binary format, so the relative gain of specialization is larger than it would be for the plan's DFV parts.
- Comparisons are against 2015-era systems (PostgreSQL 9.4.1, MongoDB 3.0.3).
