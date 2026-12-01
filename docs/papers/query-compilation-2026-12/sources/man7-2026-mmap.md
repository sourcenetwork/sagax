https://man7.org/linux/man-pages/man2/mmap.2.html

- PROT_EXEC: 'Pages may be executed.' (DESCRIPTION).
- EPERM: 'The prot argument asks for PROT_EXEC but the mapped area belongs to a file on a filesystem that was mounted no-exec.' (ERRORS).
- EACCES: fd not open for reading; MAP_SHARED with PROT_WRITE requires an fd open read/write (ERRORS).
- ENOMEM: 'The process's maximum number of mappings would have been exceeded'; also from munmap splitting a mapping (ERRORS).
- After mmap returns 'the file descriptor, fd, can be closed immediately without invalidating the mapping' (DESCRIPTION).
- MAP_FIXED_NOREPLACE (Linux 4.17) 'never clobbers a preexisting mapped range', fails with EEXIST (DESCRIPTION).
