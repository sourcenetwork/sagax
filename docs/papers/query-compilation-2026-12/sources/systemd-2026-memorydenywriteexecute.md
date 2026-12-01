https://www.freedesktop.org/software/systemd/man/latest/systemd.exec.html

- MemoryDenyWriteExecute= rejects mmap with both PROT_EXEC and PROT_WRITE, mprotect/pkey_mprotect with PROT_EXEC, shmat with SHM_EXEC; preferably via prctl (MemoryDenyWriteExecute=).
- 'incompatible with programs and libraries that generate program code dynamically at runtime, including JIT execution engines' (MemoryDenyWriteExecute=).
- 'the protection can be circumvented, if the service can write to a filesystem, which is not mounted with noexec ... or it can use memfd_create()' (MemoryDenyWriteExecute=).
