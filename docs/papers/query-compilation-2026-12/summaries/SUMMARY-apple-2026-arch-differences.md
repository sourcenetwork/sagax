# SUMMARY-apple-2026-arch-differences

Claim: Page size differs between Intel and Apple silicon Macs.

Method: Vendor documentation.

Result: As listed (the value 16 KB is not stated in the text read).

Evidence tier: 1

Performance: Not applicable.

Correctness: Not applicable.

Relevance: Segment code pages must be sized from the run-time page size; a file written with 4 KB pages cannot be mapped page by page on a 16 KB system. The plan's 'code tag' must include the page size, or segments must align code to the largest page size of any target.
