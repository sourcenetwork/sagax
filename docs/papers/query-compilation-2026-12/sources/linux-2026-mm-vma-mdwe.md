https://github.com/torvalds/linux/blob/master/mm/vma.h (map_deny_write_exec), mm/vma.c, mm/mprotect.c

- map_deny_write_exec(old, new): returns false if the new VMA is not executable; true if new is writable; true if old was not executable (mm/vma.h).
- mmap path calls map_deny_write_exec(&vma_flags, &vma_flags), i.e. old == new, so only W+X is refused for a new mapping (mm/vma.c line ~3185).
- mprotect path calls map_deny_write_exec(&vma->flags, &new_vma_flags), refusing any gain of exec (mm/mprotect.c line ~976).
