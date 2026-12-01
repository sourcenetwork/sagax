# SUMMARY kuiper-2023-rows-made-for-sorting
Source: ../sources/kuiper-2023-rows-made-for-sorting.md

- Claim: Sorting relational data is fastest on a row layout with normalized (memcmp-comparable) keys, using radix sort or pdqsort depending on key width.
- Method: Microbenchmarks of layouts, comparison styles and algorithms; DuckDB vs MonetDB, ClickHouse, HyPer on multi-key sorts; x86 and ARM.
- Result: Rows beat columns for multi-key sorts. Static fixed-size memcpy on ARM 55% faster on average (121% at 8 bytes or less); memcmp of known small size 25% faster under 16 bytes. Four keys instead of one: MonetDB 3x and ClickHouse 4x slower, DuckDB and HyPer 1.5x.
- Evidence tier: 1
- Performance: Normalized keys remove per-column comparator dispatch; size-specialized copies matter most on ARM.
- Correctness: Normalized keys must encode NULL order, collation, sign and float order correctly; variable-length keys need a prefix plus tie-break.
- Relevance: The plan's sort and top-k should build normalized key rows and use monomorphized fixed-width compare and copy (const generic widths 4, 8, 16, ...). This is the one place where vectorized execution loses to rows (Kersten notes composite keys hurt vectorization).
