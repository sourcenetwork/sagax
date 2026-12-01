https://github.com/rust-lang/rust/pull/124032
https://blog.rust-lang.org/2024/09/05/Rust-1.81.0/
https://github.com/Voultapher/sort-research-rs (design write-ups with benchmarks; not opened)

Rust standard library sort replacement (Bergdoll, Peters). PR merged 2024-06-20; shipped in Rust 1.81.0. Read 2026-12-01.

Load-bearing facts:
- PR #124032: slice::sort -> driftsort (stable), slice::sort_unstable -> ipnsort; "tailor-made ones that strike a balance of run-time, compile-time and binary-size". Detailed benchmarks are in the linked design documents (not read here, so no runtime number is quoted).
- PR text: the new sorts keep the safety guarantees and add "detecting strict weak ordering violations with a high chance and reporting it to users via a panic".
- Rust 1.81 announcement: both sorts "try to detect incorrect implementations of Ord ... and will now panic on such cases rather than returning effectively randomly arranged data."
- Rustc perf run on the PR: 2.2% mean instruction-count regression on compiler benchmarks; binary size up 1.5% mean (sort is more widely used than sort_unstable).

Relevance: a comparator built from host dialect functions (collations, float ordering, mixed types in self-describing values) that is not a strict weak order would make std sort panic. The plan's helpers must not panic; it needs a total-order comparator by construction (normalized keys compared with memcmp are total) or a sort that cannot panic.
