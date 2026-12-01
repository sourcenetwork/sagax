# SUMMARY-microsoft-2026-file-deletion-mapped

Claim: Windows cannot delete a file that has a mapped view, even with POSIX delete semantics.

Method: Vendor references.

Result: As listed.

Evidence tier: 1

Performance: Not applicable.

Correctness: Not applicable.

Relevance: The plan's eviction 'unlink the oldest file while code may still be mapped' fails on Windows. Eviction must stop using a segment, wait until its last view is unmapped, then delete; disk space stays charged until then.
