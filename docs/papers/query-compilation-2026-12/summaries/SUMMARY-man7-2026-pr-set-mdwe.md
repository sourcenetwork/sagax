# SUMMARY-man7-2026-pr-set-mdwe

Claim: A process can lock itself into memory-deny-write-execute.

Method: Manual page.

Result: As listed.

Evidence tier: 1

Performance: Not applicable.

Correctness: Not applicable.

Relevance: Under MDWE the copied mode via mprotect fails; a new read+execute file mapping does not (see linux-2026-mm-vma-mdwe).
