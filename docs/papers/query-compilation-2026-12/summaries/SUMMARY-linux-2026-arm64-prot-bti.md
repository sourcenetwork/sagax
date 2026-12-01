# SUMMARY-linux-2026-arm64-prot-bti

Claim: On Linux arm64 a page is BTI-guarded only if mapped or protected with PROT_BTI.

Method: Read kernel headers and docs, 2026-12-01.

Result: Generated code needs BTI landing pads only if the cache maps it with PROT_BTI; without PROT_BTI the pages are unguarded.

Evidence tier: 1

Performance: Not applicable.

Correctness: Source is definitive.

Relevance: The plan may choose: map with PROT_BTI and compile with Cranelift use_bti (landing pad at every entry the host calls indirectly), or map without. The code tag must include the BTI setting, because a BTI-compiled kernel and a plain one differ.
