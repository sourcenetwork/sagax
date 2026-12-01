# SUMMARY-man7-2026-mmap

Claim: Linux mmap allows PROT_EXEC from a regular file opened read-only unless the mount is noexec or a security module refuses.

Method: Manual page.

Result: Conditions as listed.

Evidence tier: 1

Performance: Not stated.

Correctness: Not applicable.

Relevance: Grounds the from-file mode on Linux: read-only fd suffices for PROT_READ|PROT_EXEC; a noexec mount yields EPERM, which the startup probe must test; mapping count is bounded.
