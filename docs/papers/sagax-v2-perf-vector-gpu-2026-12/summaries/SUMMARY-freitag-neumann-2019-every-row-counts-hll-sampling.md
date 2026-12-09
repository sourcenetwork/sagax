# Summary: Every Row Counts (Freitag & Neumann, CIDR 2019)

- **Main takeaway:** Full-column Counting HyperLogLog sketches (`4-16 KiB`) give exact single-column NDVs (`D_A`), while a uniform reservoir sample gives the correlation correction for multi-column `GROUP BY A, B` (`HLL marginals + sample frequency profile f'_k`).
- **Fit to SAGAX:** Reuses the 64-bit hashes already produced by `hash_key_columns` (zero extra hash CPU on `GroupTable`/`JoinTable`/`CountDistinct` paths) and sizes `GroupTable`, `DirMode::Dense`, `SpillTable` partitions, and Bloom filters accurately.
