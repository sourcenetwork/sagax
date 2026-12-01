https://ir.cwi.nl/pub/33316/33316.pdf

Kuiper, Muehleisen. "These Rows Are Made for Sorting and That's Just What We'll Do". ICDE 2023. Read from the PDF, 2026-12-01.

Load-bearing facts:
- Abstract: "sorting rows is almost always more efficient than sorting columnar data, even if this requires converting the data from columns to rows and back"; interpreted engines pay overhead interpreting rows, which "can be overcome with several existing techniques"; DuckDB (vectorized interpreted) "matches or outperforms compiled query engines that sort using a row data format" (HyPer, Umbra) and beats columnar sorts (ClickHouse, MonetDB).
- Sec VI.A / Fig 5: normalized keys: all key columns encoded into one order-preserving byte string (NULL byte prefix, descending by bit inversion, collation applied before encoding), compared with memcmp. For strings only a prefix is encoded; ties fall back to comparing the full string.
- Sec VI.B / Fig 6: statically sized (compile-time constant) memcmp/memcpy vs dynamic: x86 memcmp static 5% faster for sizes <= 16 and often slower above; ARM memcmp static 25% faster under 16 bytes; ARM memcpy static 55% faster on average, 92% for <= 16 bytes, 121% for <= 8 bytes. DuckDB dispatches to precompiled fixed-size variants.
- Sec VI.C / Fig 7: radix sort on normalized keys (LSD for keys <= 4 bytes, MSD otherwise) beats pdqsort on uniform random data; pdqsort wins on low-cardinality and skewed inputs; radix sort has virtually no branch mispredictions but uses twice the memory.
- Sec VII / Fig 9: pipeline: vectors -> 8-byte aligned rows, keys normalized and stored apart from payload, sorted runs, parallel merge with Merge Path, back to vectors.
- Sec VII / Fig 11: sorting by four key columns vs one: MonetDB about 3x slower, ClickHouse about 4x slower; row-based engines degrade less (Umbra up to 2.43x and 2.96x, DuckDB and HyPer about 1.5x).

Critique:
- Microbenchmarks on two CPUs (one x86, one ARM); the static-size effect is CPU and libc specific.
