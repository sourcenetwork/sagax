# SUMMARY birler-2024-unchained-hash-tables
Source: ../sources/birler-2024-unchained-hash-tables.md

- Claim: For join build tables, a dense adjacency array with a small Bloom tag in each directory pointer beats open addressing and chaining.
- Method: Implemented in Umbra; microbenchmarks and TPC-H, JOB and graph queries against open addressing and other designs.
- Result: About 2x over open addressing on average; up to 20x on graph queries with large intermediate results. Filter check hot path 5 instructions; about 10 instructions from key to tuple pointer with CRC hashing; xxh3 needs about 4x the instructions.
- Evidence tier: 1
- Performance: Gains come from building after all tuples are known (exact sizing), filtering misses with the tag, and contiguous duplicates.
- Correctness: Relies on 48-bit virtual addresses (16 tag bits in a pointer) and on hardware CRC32.
- Relevance: Fits the plan's join build (rows retained, charged to the ledger, built once). Portability limits: wasm32 has 32-bit pointers (use an index plus a separate tag word) and no CRC instruction (needs a different cheap hash per target). The hash function must be chosen per target, and hashes that are persisted or spilled must not depend on that choice.
