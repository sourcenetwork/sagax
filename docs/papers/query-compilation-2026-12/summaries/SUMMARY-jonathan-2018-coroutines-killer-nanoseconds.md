# SUMMARY jonathan-2018-coroutines-killer-nanoseconds
Source: ../sources/jonathan-2018-coroutines-killer-nanoseconds.md

- Claim: Interleaving with coroutines helps only when data misses cache; on cached data it is a large slowdown.
- Method: Hash and tree lookups with naive, interleaved and coroutine versions; table sizes from cache-resident to 390 MB; Masstree integration.
- Result: Cache-resident table: naive up to 2.7x, 2.9x and 5.1x faster than the interleaving variants. 390 MB table: naive 7.5x, 8.4x and 8.2x slower. Stackful coroutines up to 93% slower than stackless. Masstree 1.7-1.8x faster with interleaving.
- Evidence tier: 1
- Performance: The sign of the gain flips with cache residency.
- Correctness: None specific.
- Relevance: Adversarial check on psaropoulos-2017: interleaving must be chosen at run time from observed miss behaviour (or the host's cache hit rate), not fixed in the plan. For a regolith-backed host, cached vs cold blocks decide the direction.
