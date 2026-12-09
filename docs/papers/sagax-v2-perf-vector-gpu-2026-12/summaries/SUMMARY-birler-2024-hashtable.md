# SUMMARY-birler-2024-hashtable

Claim: A minimal-instruction unchained hash directory carrying 16-bit Bloom tags outperforms Robin Hood open addressing by 2x on average (and up to 20x under skew) while keeping the hot probe path to ~10 instructions.

Method: DaMoN 2024 paper evaluating Umbra/CedarDB hash tables on TPC-H SF100/1000 and skewed n:m joins.

Result: Directory tags filter non-matching keys in ~5 instructions (~1/169 false-positive rate), and contiguous tuple storage + pipelined probes let the CPU overlap memory latency across probes.

Evidence tier: 1 (peer-reviewed DaMoN 2024 paper).

Performance: Reduces 3-4 sequential dependent cache misses per probe down to 1 directory miss for most keys and contiguous scan for matches.

Correctness: Relies on 48-bit pointer packing (not portable to `wasm32`); SAGAX achieves the same locality cleanly by packing `(tag, inline_key_i64, addr)` in a 1-cache-line slot struct + explicit 8-ahead prefetching.

Relevance: Core blueprint for SAGAX Phase 4's general hash-join probe overhaul.
