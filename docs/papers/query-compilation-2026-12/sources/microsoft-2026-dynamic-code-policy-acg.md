https://learn.microsoft.com/en-us/windows/win32/api/winnt/ns-winnt-process_mitigation_dynamic_code_policy and https://learn.microsoft.com/en-us/defender-endpoint/exploit-protection-reference

- ProhibitDynamicCode: 'Set (0x1) to prevent the process from generating dynamic code or modifying existing executable code'; AllowThreadOptOut lets threads opt out; Windows 8.1+ (PROCESS_MITIGATION_DYNAMIC_CODE_POLICY).
- ACG: attempts to allocate executable memory or to make memory executable through VirtualProtect fail with STATUS_DYNAMIC_CODE_BLOCKED (Arbitrary code guard).
- ACG 'presents a compatibility issue with ... just-in-time (JIT) compilers'; a thread-level opt-out exists (Arbitrary code guard).
