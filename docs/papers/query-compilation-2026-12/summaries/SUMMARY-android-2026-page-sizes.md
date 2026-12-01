# SUMMARY-android-2026-page-sizes

Claim: Android arm64 devices may run 4 KB or 16 KB page kernels.

Method: Vendor documentation.

Result: As listed.

Evidence tier: 1

Performance: Google reports launch and boot gains on 16 KB devices (their numbers, not reproduced).

Correctness: Not applicable.

Relevance: Segment layout must use the run-time page size for code pages and mapping offsets; a segment written on a 4 KB device is not mappable page-by-page on a 16 KB one unless code is aligned to 16 KB.
