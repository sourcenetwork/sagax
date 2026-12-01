https://man.netbsd.org/security.7 and https://man.netbsd.org/mremap.2

- PaX MPROTECT 'implements memory protection restrictions'; enabled per program with paxctl(8) or globally; 'Processes that utilize code generation (such as the JVM) might need to have MPROTECT disabled.' (security.7).
- Protections for later mprotect must be declared up front with PROT_MPROTECT(...); mremap MAP_REMAPDUP gives a second mapping of the same pages so one is RW and one RX (mremap.2 EXAMPLES).
