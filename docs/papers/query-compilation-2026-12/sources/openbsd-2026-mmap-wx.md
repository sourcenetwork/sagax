https://man.openbsd.org/mmap.2 and https://man.openbsd.org/mount.8

- ENOTSUP: 'PROT_WRITE | PROT_EXEC mappings are not permitted unless the filesystem is mounted wxallowed and the process is link-time tagged with wxneeded.' (mmap ERRORS).
- EPERM for addresses marked immutable (mmap ERRORS).
- wxallowed mount option: processes 'that ask for memory to be made writeable plus executable' are permitted (mount.8).
