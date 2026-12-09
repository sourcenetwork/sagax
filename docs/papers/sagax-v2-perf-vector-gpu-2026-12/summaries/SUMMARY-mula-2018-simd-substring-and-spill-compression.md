# SUMMARY-mula-2018-simd-substring-and-spill-compression

Claim: Mula's two-byte SIMD (`first` + `last` byte) substring filter replaces scalar `contains` loops across AVX2/AVX-512/NEON/simd128 with zero branches on non-matching bytes, while lightweight pure-Rust block compression cuts cloud `gp2` spill I/O 2x-5x.

Method: Mula's `0x80.pl` SIMD `memmem` algorithm and standard LZ4-style / bitpack+RLE block compression mechanics.

Result: Checks 16/32/64 bytes per step with zero external dependencies, touching interior bytes only when both endpoints match; multi-GB/s pure-Rust block compression outpaces 128-250 MiB/s `gp2` throughput by >10x.

Evidence tier: 1 (published reference algorithm & open-source SIMD implementation).

Performance: Directly accelerates ClickBench Q20-Q27 (`LIKE '%...%'`) and reduces cloud spill duration on `gp2`/S3.

Correctness: Must guard tail bytes against out-of-bounds vector loads (`<= 16/32/64` bytes remaining in `data` buffer) and fall back to scalar byte check on the buffer tail.

Relevance: Directly implemented in Phase 2 (`sagax-simd/src/text.rs`) and Phase 5 (`ExternalSort` / `SpillStore` compression).
