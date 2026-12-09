http://0x80.pl/notesen/2018-03-11-simd-strstr.html
https://github.com/WojciechMula/sse4-strstr

Wojciech Mula SIMD substring search (`memmem` / `strstr` with first-and-last-byte broadcast filter) and fast block compression for spill I/O.

Load-bearing facts:
- Generic SIMD substring search for needle length `k >= 2`: broadcast first byte `F = needle[0]` and last byte `L = needle[k - 1]` into SIMD registers (`AVX2` 32B, `AVX-512` 64B, `NEON` 16B, `wasm simd128` 16B).
- Load unaligned vector `A` at `haystack + i` and vector `B` at `haystack + i + k - 1`, compute `mask = movemask((A == F) & (B == L))`, and verify interior bytes `[1..k-1]` only at set bits (`tzcnt` loop), avoiding branch mispredictions and per-byte scalar loops.
- For needles `k == 1`, scan `A == F` directly in SIMD lanes; for `k == 0`, return `true`.
- When applied over `LentOffsets` for ClickBench `URL LIKE '%google%'` (Q20-Q27), SIMD scans each row's slice (or spans cleanly within bounded offsets) without constructing `StringView`s for rejected rows.
- Fast spill block compression (pure-Rust LZ4-style hash-table match + literal/match tokens, or RLE/bitpack for numeric columns, ~150 LOC, zero deps) runs at multiple GB/s per core, trading negligible CPU cycles to cut `gp2` / S3 spill volume and IOPS by 2x-5x.

Critique / relevance to SAGAX:
- Replaces scalar `contains` (`crates/sagax-simd/src/text.rs:99-113`) cleanly across all CPU tiers with zero external crates.
- Requires tail/bounds clamping on the last `< 16/32/64` bytes of `data` so `loadu` never reads past buffer end.
