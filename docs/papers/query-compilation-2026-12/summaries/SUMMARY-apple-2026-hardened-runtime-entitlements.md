# SUMMARY-apple-2026-hardened-runtime-entitlements

Claim: A library cannot grant itself JIT rights on macOS; the host executable's entitlements decide.

Method: Vendor documentation (JSON form), read 2026-12-01.

Result: As listed.

Evidence tier: 1

Performance: Not applicable.

Correctness: Not applicable.

Relevance: sagax is a library: its native tier on a notarized macOS app depends on the host app's entitlements. Running code from an unsigned data file under the hardened runtime is covered only by the 'extreme' disable-executable-page-protection, by inference from its text.
