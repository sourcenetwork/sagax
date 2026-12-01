https://lkml.indiana.edu/hypermail/linux/kernel/1905.2/01595.html

- EXECMEM: mmap/mprotect PROT_EXEC an anonymous mapping (with or without PROT_WRITE), or a private file mapping that is also PROT_WRITE.
- EXECMOD: mprotect PROT_EXEC a private file mapping that has been previously modified.
- FILE__WRITE: mmap/mprotect PROT_WRITE a shared file mapping.
- FILE__EXECUTE: mmap/mprotect PROT_EXEC a file mapping.
