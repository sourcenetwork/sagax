# SUMMARY-linux-2026-mm-vma-mdwe

Claim: Under Linux MDWE a fresh PROT_READ|PROT_EXEC mapping of a file is allowed; mprotect to add exec is refused.

Method: Read kernel source on master, 2026-12-01.

Result: From-file mapping and a fresh RX mapping of a memfd survive MDWE; RW -> RX mprotect does not.

Evidence tier: 1

Performance: Not applicable.

Correctness: Source is definitive for master.

Relevance: On a host hardened with MDWE (systemd MemoryDenyWriteExecute=yes uses it), the from-file mode or a memfd-based copied mode works and the Wasmtime-style copied mode fails. The probe must try the exact syscall sequence it will use.
