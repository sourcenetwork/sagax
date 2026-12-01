https://www.vldb.org/pvldb/vol11/p1702-jonathan.pdf

Jonathan, Minhas, Hunter, Levandoski, Nishanov. "Exploiting Coroutines to Attack the Killer Nanoseconds". PVLDB 11(11), 2018. Read from the PDF, 2026-12-01.

Load-bearing facts:
- Compares GP, AMAC and C++ stackless coroutines on hash probe, binary search, Masstree and Bw-tree (Clang 5/6 and MSVC 2017).
- Sec 2: "Stackful coroutines are up to 93% slower than stackless coroutines".
- Sec 4.1 / Fig 1a: hash table that fits in L3 (0.5 MB): naive is up to 2.7x, 2.9x and 5.1x faster than GP, AMAC and Coro; "the extra instructions for prefetching and interleaving are pure overhead". Best group size about 3 for AMAC/Coro, about 12 for GP.
- Sec 4.1 / Fig 1c: 10M-entry table (about 390 MB): naive is slower by up to 7.5x, 8.4x and 8.2x than GP, AMAC and Coro.
- Sec 4.1 / Fig 2: switching compiler (MSVC vs Clang) drops naive throughput 17% on cached data; compiler matters most when there are no stalls.
- Masstree with coroutines: 1.7x to 1.8x throughput (12 to 200 coroutines). Bw-tree: AMAC up to 50% better than naive; on average 1.43x (single thread).
- Binary search on small arrays (fit in cache): naive outperforms all interleaving variants by about 2x.

Critique: gains are entirely conditional on the working set exceeding cache; the right group size is workload and CPU specific. A host whose data is a cached regolith block (the plan's first host) may be in the "fits in cache" regime for hot data and the "miss" regime for cold data, so the switch must be adaptive.
