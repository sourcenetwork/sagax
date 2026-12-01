https://man.freebsd.org/cgi/man.cgi?query=security&sektion=7 and https://github.com/freebsd/freebsd-src/blob/main/sys/kern/imgact_elf.c

- kern.elf64.allow_wx: 'Enables mapping of simultaneously writable and executable pages for 64-bit processes.' (security(7)).
- Default: static bool allow_wx = true; when false and the binary lacks NT_FREEBSD_FCTL_WXNEEDED, the process gets MAP_WXORX (imgact_elf.c ~225, ~1347).
- mmap(2) documents PROT_MAX (FreeBSD 13) for the maximum protection a mapping may get (mmap.2).
