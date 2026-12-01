# SUMMARY-kernel-2026-arm64-memory-layout

Claim: Linux arm64 runs with more than one base page size; the kernel documentation shows the 4 KB and 64 KB layouts.

Method: Kernel documentation page, read 2026-12-01.

Result: 4 KB and 64 KB layouts documented; 16 KB is not shown here but ships on Android 15 and later devices.

Evidence tier: 1

Performance: Not stated.

Correctness: Not applicable.

Relevance: The segment format's code pages and mapping offsets cannot assume 4096. Either the code tag carries the page size, or code is aligned to 64 KB so one segment maps on every arm64 kernel.
