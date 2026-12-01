# SUMMARY-apple-2026-platform-security

Claim: Apple silicon requires signed native code; on iOS-family devices only Apple-entitled processes get writable+executable memory.

Method: Vendor security guide.

Result: As listed.

Evidence tier: 1

Performance: Not applicable.

Correctness: Not applicable.

Relevance: Rules out the from-file mode on macOS arm64 for unsigned segment files (per the first sentence; page-level enforcement for non-hardened processes is not verified, see apple-2026-xnu-source) and rules out every native mode on iOS-family devices for third-party apps.
