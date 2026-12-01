# SUMMARY-systemd-2026-memorydenywriteexecute

Claim: A widely used service-hardening switch forbids mprotect-to-exec but not mapping a written file as executable.

Method: Vendor manual page.

Result: As listed.

Evidence tier: 1

Performance: Not applicable.

Correctness: Not applicable.

Relevance: A database run as a hardened systemd unit loses the copied mode but may keep the from-file mode, unless the unit also makes the cache directory noexec or filters memfd_create. The plan's fallback order (copied first, from-file after E2) is the wrong way round on such hosts.
