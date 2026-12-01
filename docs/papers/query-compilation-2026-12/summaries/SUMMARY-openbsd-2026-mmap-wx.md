# SUMMARY-openbsd-2026-mmap-wx

Claim: OpenBSD forbids simultaneous W+X without a mount flag and a binary tag.

Method: Manual pages.

Result: As listed.

Evidence tier: 1

Performance: Not applicable.

Correctness: Not applicable.

Relevance: A W-then-X sequence (mprotect RW -> RX) and an R+X file mapping are not covered by the ENOTSUP text; whether they work is not verified here.
