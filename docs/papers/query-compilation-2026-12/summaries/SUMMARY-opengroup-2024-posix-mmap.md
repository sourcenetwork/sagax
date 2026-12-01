# SUMMARY-opengroup-2024-posix-mmap

Claim: POSIX keeps a mapped file alive until its last mapping goes away, independent of close and unlink.

Method: Standard text (POSIX.1-2024).

Result: As listed.

Evidence tier: 1

Performance: Not applicable.

Correctness: Normative.

Relevance: Supports the plan's 'unlink the oldest file while code in it may still be mapped' on every POSIX system (Linux, Android, macOS, iOS, BSDs). A segment that is fully allocated avoids the SIGBUS case.
