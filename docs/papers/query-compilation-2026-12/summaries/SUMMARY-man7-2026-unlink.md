# SUMMARY-man7-2026-unlink

Claim: Unlink of an open file removes the name, not the data.

Method: Manual page.

Result: As listed.

Evidence tier: 1

Performance: Not applicable.

Correctness: Not applicable.

Relevance: Together with the POSIX mmap reference rule, confirms unlink-while-mapped on Linux; disk space returns only when the last mapping is gone, which the plan's cap accounting already counts.
