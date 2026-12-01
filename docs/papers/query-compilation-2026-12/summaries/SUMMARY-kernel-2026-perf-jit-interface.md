# SUMMARY-kernel-2026-perf-jit-interface

Claim: Linux perf symbolizes generated code through a pid map file or a jitdump file.

Method: Kernel tree documentation.

Result: As listed.

Evidence tier: 1

Performance: Not stated.

Correctness: Not applicable.

Relevance: Either mode can emit perf-<pid>.map lines per kernel. In from-file mode perf sees a file-backed executable mapping of a non-ELF file; whether perf then consults the map file is not verified.
