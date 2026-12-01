# SUMMARY-freebsd-2026-wx-sysctl

Claim: FreeBSD allows W+X by default and can be switched to W^X per system or per binary.

Method: Manual page and kernel source.

Result: As listed.

Evidence tier: 1

Performance: Not applicable.

Correctness: Not applicable.

Relevance: Copied mode works on default FreeBSD. With allow_wx=0 only simultaneous W+X is refused by the text read; whether RW -> RX mprotect is refused is not verified.
