https://docs.kernel.org/arch/arm64/memory.html

- The page documents the AArch64 Linux memory layout for 4 KB pages and for 64 KB pages (section headings "AArch64 Linux memory layout with 4KB pages" and "with 64KB pages").
- A 16 KB layout is not shown on this page. 16 KB arm64 kernels in use are evidenced by android-2026-page-sizes.md (Android 15 and later), not by this page.
- Consequence used in the matrix: a Linux arm64 process may run with 4 KB, 16 KB or 64 KB pages; the value must come from sysconf(_SC_PAGESIZE) at run time.
