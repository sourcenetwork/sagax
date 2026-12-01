# SUMMARY psaropoulos-2017-interleaving-coroutines
Source: ../sources/psaropoulos-2017-interleaving-coroutines.md

- Claim: Interleaving independent lookups (group prefetching, AMAC, stackless coroutines) hides cache misses of index lookups; coroutines get most of the gain with simpler code.
- Method: Binary search over sorted arrays and similar lookups in SAP HANA-style code; group size sweeps; integer and string keys; Haswell.
- Result: Data beyond LLC: group prefetching 2.7-3.7x; coroutines and AMAC 2.0-2.4x on integers, 1.2-2.1x on strings. Sorting the probe keys first gives up to 2.6x. Instruction overhead 1.8x, 4.4x and 5.4x. Best group sizes about 10 (GP) and 5-6 (coroutines); group size 1 slower than the baseline.
- Evidence tier: 1
- Performance: Large only when the structure misses in cache.
- Correctness: No semantic change; ordering of results must be restored if callers expect input order.
- Relevance: The plan's `resume` step "need these keys" is a batch interface the host can serve with interleaved or prefetched reads. A full scan issuing three point reads per row is the case this addresses; the host decides how to overlap them. Sorting keys before lookup is a cheap first step independent of coroutines.
