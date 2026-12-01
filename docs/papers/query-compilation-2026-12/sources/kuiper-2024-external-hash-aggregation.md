https://ir.cwi.nl/pub/34106/34106.pdf

Kuiper, Boncz, Muehleisen. "Robust External Hash Aggregation in the Solid State Age". ICDE 2024. Read from the PDF, 2026-12-01.

Load-bearing facts:
- Abstract: goal is no "performance cliff" when intermediates exceed memory. Two techniques: one memory manager for temporary and persistent data, and a page layout for temporary data that is fast in memory and spillable as is.
- Sec IV: layout rules: row-major fixed-size rows; variable-size data on separate pages; explicit addressing (page id + offset) for variable-size data, so pages can be evicted and reloaded without (de)serialization; pointers recomputed on reload.
- Sec V / Fig 3 (DuckDB aggregation): each thread pre-aggregates into a small fixed-size linear-probing table with one level of indirection (offsets -> array of pointers to rows); rows are radix partitioned into spillable pages; then partitions are aggregated independently. Downside stated: with many unique groups in random order, groups enter thread-local tables many times, so memory grows with input size rather than output size.
- Sec VI / Fig 5 (thin groupings, SF1 to SF128, 32 GB machine): when HyPer switches to external aggregation execution time rises more than 10x for a 2x data growth; DuckDB and ClickHouse rise by about 3x; Umbra (no external aggregation at the time) aborts at SF64 and SF128.
- Sec VI: in memory (SF2 to SF32) DuckDB and Umbra are fastest; geometric means normalized to DuckDB in Tables II and III.

Critique:
- Authors' own system; the comparison measures whole systems. The design assumes a buffer manager the engine owns; in the plan the host owns spill, so the layout rule (explicit addressing, no raw pointers in spilled pages) is what transfers, not the buffer manager.
