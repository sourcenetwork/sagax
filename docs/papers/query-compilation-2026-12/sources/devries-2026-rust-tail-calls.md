https://trifectatech.org/blog/tail-calls-project-goal/
https://goals.rust-lang.org/2026/tail-call-loop-match.html (redirect target; content not read, only the redirect notice)
https://doc.rust-lang.org/nightly/core/keyword.become.html (listed by search; not opened)

Folkert de Vries (Trifecta Tech). "Rust should have stable tail calls". Blog, 2026-04-14. Read 2026-12-01.

Load-bearing facts:
- explicit_tail_calls (`become`) is unstable and marked incomplete_features; the goal is to stabilize `extern "Rust"` tail calls, "hopefully" in 2027.
- `#[loop_match]` (with const-continue) is experimental and "only useful when the next state is statically known"; computed-goto-like extension planned.
- wasm32: tail calls need the `tail-call` target feature, which the author calls problematic and immature; a cited external post reports poor performance of wasm tail calls in engines (no numbers in this post).
- PowerPC: the TOC mechanism blocks cross-object tail calls; LLVM cannot compile the jump-table example on 32 or 64-bit PowerPC.
- Checked working: x86, x86_64, aarch64, arm, s390x, riscv, loongarch.
- No interpreter benchmark numbers in the post; general claim: dispatch duplication "more in the 2% range these days".

Implication: as of 2026-12 a stable Rust interpreter cannot rely on guaranteed tail calls, and wasm32 (a shipped target of the plan) is the weakest target for them.
