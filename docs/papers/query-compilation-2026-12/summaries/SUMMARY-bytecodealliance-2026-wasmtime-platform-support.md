# SUMMARY-bytecodealliance-2026-wasmtime-platform-support

Claim: Cranelift has native backends for four 64-bit ISAs only; everything else is interpreted.

Method: Vendor documentation page, read 2026-12-01.

Result: x86_64, aarch64, s390x, riscv64 native; no 32-bit native backend; Pulley fallback.

Evidence tier: 1

Performance: Pulley described as slower than native; no number.

Correctness: Not applicable.

Relevance: Confirms no Cranelift tier on 32-bit ARM or x86, so the plan's interpreter is the only tier there.
