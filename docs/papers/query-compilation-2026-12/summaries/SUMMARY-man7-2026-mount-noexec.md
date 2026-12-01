# SUMMARY-man7-2026-mount-noexec

Claim: noexec forbids execution from a filesystem; mmap(2) documents it also refuses PROT_EXEC file mappings.

Method: Manual page.

Result: As listed.

Evidence tier: 1

Performance: Not applicable.

Correctness: Not applicable.

Relevance: The from-file probe must run in the configured directory, because noexec is per mount (/tmp, /dev/shm and container volumes are often noexec).
