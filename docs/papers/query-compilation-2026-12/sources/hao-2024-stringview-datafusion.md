https://datafusion.apache.org/blog/2024/09/13/string-view-german-style-strings-part-1/
https://datafusion.apache.org/blog/2024/09/13/string-view-german-style-strings-part-2

Xiangpeng Hao, Andrew Lamb. "Using StringView / German Style Strings to Make Queries Faster", parts 1 and 2. Apache DataFusion blog, 2024-09-13 (maintainers). Read 2026-12-01.

Load-bearing facts:
- Layout (part 1): 16-byte view. Strings of 12 bytes or less: 4-byte length + 12 inline bytes. Longer: 4-byte length, 4-byte prefix, 4-byte buffer index, 4-byte offset.
- Part 1: ClickBench string-intensive queries improved "20% - 200%" (AMD Ryzen 7600x). Q20 (URL LIKE '%google%') 24% end to end (about 1.15 s to 0.87 s per run, three runs listed).
- Part 1: a naive implementation slowed almost every query. Causes: UTF-8 validation per string instead of one call over a contiguous buffer (fixed by validating runs and only splitting at strings over 128 bytes); implicit copies through a blanket AsRef<[u8]>; short-view construction calling a non-inlined memcpy because the length was not known at compile time.
- Part 2: ClickBench Q22 FilterExec time 7.17 s to 4.86 s (32%), 17% end to end. Comparisons usually need only the inline prefix (one memory access instead of two); article cites that over 60% of real strings are under 12 bytes.
- Part 2 costs: each view is 16 bytes even for a 1-byte string (more memory than offsets+bytes for tiny strings); many repeated short strings are better as a dictionary; zero-copy filtering leaves sparse buffers that must be garbage-collected (compacted) at the right moment, too early wastes copies, too late holds memory; thousands of small buffers slow bookkeeping; over-inlining regressed comparison kernels.

Critique:
- Maintainer blog, one machine, ClickBench only. Gains depended on reworking each kernel; the view alone did not deliver them.
