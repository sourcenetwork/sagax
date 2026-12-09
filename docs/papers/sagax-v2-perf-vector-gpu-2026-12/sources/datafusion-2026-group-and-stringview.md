https://datafusion.apache.org/blog/2024/09/13/string-view-german-style-strings-part-1/
https://datafusion.apache.org/blog/2024/09/13/string-view-german-style-strings-part-2/
https://github.com/apache/datafusion/blob/main/datafusion/physical-plan/src/aggregates/group_values/primitive.rs

Apache DataFusion `GroupValuesPrimitive` and `StringViewArray` design notes.

Load-bearing facts:
- `GroupValuesPrimitive<T>` stores group keys directly in a single contiguous typed `Vec<T>` backed by hash slots instead of boxing per-group heap objects or converting primitive single-column keys into generic row bytes (`GroupValuesRows`).
- Accumulators in `AggregateStream` keep dense contiguous per-group state arrays (`Vec<T>`) indexed by group id, enabling LLVM auto-vectorization and avoiding per-group allocator calls.
- `StringViewArray` (16-byte German strings: 4-byte length, 4-byte prefix, 8-byte inline tail or buffer_id+offset) cuts ClickBench filter time by ~30-35% and end-to-end string-heavy queries by 20% to over 200% compared to offset-based `StringArray` when data is already in `StringViewArray` or decoded directly from Parquet.
- However, converting an existing `StringArray` (`offsets + data`) into `StringViewArray` per batch adds copy/materialization overhead when few columns or rows survive earlier numeric filters.

Critique / relevance to SAGAX:
- In `benches/datafusion`, `orders` is generated as Arrow `StringArray` (`id: 12B`, `country: 2B`).
- SAGAX currently pays the cost of converting Arrow `(offsets, data)` into `Vec<StringView>` per 1,024-row chunk (`bind_range`), even for rows rejected by numeric predicates. Evaluating short-string equality/prefix directly over `(offsets, data)` on the active selection avoids that materialization.
