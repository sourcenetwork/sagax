# SUMMARY-datafusion-2026-group-and-stringview

Claim: DataFusion keeps grouping fast via contiguous typed `Vec<T>` state/key arrays (`GroupValuesPrimitive`) and accelerates string filters with 16-byte `StringViewArray` when data starts in views, whereas converting offset arrays to views per batch adds overhead.

Method: Apache DataFusion engineering blogs and `GroupValuesPrimitive` source structure.

Result: `GroupValuesPrimitive` removes per-group heap allocations and unlocks LLVM auto-vectorization; `StringViewArray` improves ClickBench filter times 30-35% and end-to-end string queries 20-200% vs `StringArray` when native to storage, but `.slice()` / conversion from `StringArray` carries overhead.

Evidence tier: 2 (maintainer blog / source documentation).

Performance: Contiguous typed accumulator and key vectors allow tight loops with 1 cache touch per row; avoiding eager `StringArray -> StringView` conversion saves per-chunk materialization on filtered-out rows.

Correctness: `CheckedBatch` already guarantees UTF-8 and valid monotonic offsets once at input admission.

Relevance: Guides SAGAX Phase 2 (filter directly on lent Arrow `(offsets, data)` slices) and Phase 3 (flat inline group states without `KeptStore::cell` indirection).
