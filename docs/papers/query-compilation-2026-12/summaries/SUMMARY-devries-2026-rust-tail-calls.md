# SUMMARY devries-2026-rust-tail-calls
Source: ../sources/devries-2026-rust-tail-calls.md

- Claim: Guaranteed tail calls (`become`) and `loop_match` are progressing in Rust but are not stable.
- Method: Status report from people implementing the features.
- Result: `become` unstable, stabilization hoped for 2027; `loop_match` experimental. wasm32 needs the tail-call proposal enabled; PowerPC blocked.
- Evidence tier: 2
- Performance: No numbers relevant here.
- Correctness: Stable Rust cannot rely on either feature today.
- Relevance: The interpreter must use a plain `match` loop on stable Rust (as wasmi does). Tail-call dispatch is a possible later flavor behind a feature flag, not a design dependency; on wasm32 it would also require hosts with the tail-call proposal.
