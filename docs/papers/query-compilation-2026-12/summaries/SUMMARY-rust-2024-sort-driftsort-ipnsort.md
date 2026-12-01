# SUMMARY rust-2024-sort-driftsort-ipnsort
Source: ../sources/rust-2024-sort-driftsort-ipnsort.md

- Claim: Rust 1.81 replaced the std stable and unstable sorts with driftsort and ipnsort, which are faster and may panic on a comparator that is not a total order.
- Method: Rust PR 124032 and the 1.81 release notes.
- Result: Shipped in Rust 1.81. The documented behaviour for an inconsistent Ord is now a possible panic (previously an unspecified order).
- Evidence tier: 2
- Performance: Not re-measured here.
- Correctness: A comparator over floats with NaN, or a comparator that reads mutable state, can panic inside std sort.
- Relevance: The plan forbids panics in helpers. Every comparator handed to std sort must be total (normalized keys compared with memcmp are total by construction; floats need total_cmp), or the executor must use its own sort.
