https://www.vldb.org/pvldb/vol11/p230-psaropoulos.pdf

Psaropoulos, Legler, May, Ailamaki. "Interleaving with Coroutines: A Practical Approach for Robust Index Joins". PVLDB 11(2), 2017. Read from the PDF, 2026-12-01.

Load-bearing facts:
- Abstract: given a group of index lookups, hide one lookup's cache misses with instructions from others (instruction stream interleaving). Implemented in SAP HANA for binary search and CSB+-tree traversal (IN-predicate dictionary lookups). Coroutines "perform similarly to prior interleaving techniques" (group prefetching GP, AMAC) while staying close to the original code.
- Sec 2: CPI rises about 7x (6x) between a 1 MB and a much larger array for sequential lookups (integers, strings).
- Sec 5.3 (arrays larger than LLC): GP fastest, 2.7-3.7x (integers) and 1.8-2.2x (strings) faster than sequential; CORO and AMAC 2.0-2.4x and 1.8-2.3x for integers, 1.4-2.1x and 1.2-1.9x for strings.
- Sec 5.3 / Fig 4: sorting the lookup keys first makes sequential lookups up to 2.6x (1.8x) faster through temporal locality; interleaving still adds gains on top, since sorting does not remove compulsory misses.
- Sec 5.4.4: GP, AMAC and CORO execute 1.8x, 4.4x and 5.4x more instructions than the baseline; Fig 7: best group size 10 for GP, 5-6 for AMAC and CORO (256 MB int array).
- Sec 5.4: with a group size of 1 all interleaving variants are slower than the baseline; interleaving must be switched on only when data is not cached.

Critique: one Intel machine, read-only indexes, lookups known in advance as a batch (exactly the precondition the plan's "need these keys" step provides).
