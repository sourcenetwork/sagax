https://db.in.tum.de/~birler/papers/hashtable.pdf
(Local copy summary also in ../query-compilation-2026-12/sources/birler-2024-unchained-hash-tables.md)

Birler, Schmidt, Fent, Neumann. "Simple, Efficient, and Robust Hash Tables for Join Processing". ACM DaMoN 2024.

Load-bearing facts:
- Unchained hash table: contiguous build-side tuple storage ordered by hash prefix, a 64-bit directory of offsets + 16-bit Bloom filter tags (4-bit tag from a 2048-entry `u16` lookup table = 4 KB, ~1/169 false positive rate), pipelined probes, and write-combine buffers.
- Hot probe path uses minimal instructions (~10 instructions from loading the key to the filtered pointer); hardware CRC32 + multiply hash is ~4x fewer instructions than full xxh3 for 8-byte keys.
- Outperforms Robin Hood open addressing by 2x on average on relational queries (TPC-H SF100/1000) and by up to 20x under heavy n:m skew.

Critique / relevance to SAGAX:
- Assumes 48-bit virtual pointers (not portable to wasm32); SAGAX already uses 64-bit directory words and separate `RowAddr` / `u8` tags in `JoinTable`.
- Key transferable lessons for SAGAX `JoinTable`: (1) embed inline 64-bit key + bloom tag directly in the directory/slot cache line so non-matching and 1:1 probes avoid jumping to `KeptStore::cell`, and (2) pipeline/prefetch batches instead of chasing `tags -> entries -> store -> cell` sequentially one row at a time.
