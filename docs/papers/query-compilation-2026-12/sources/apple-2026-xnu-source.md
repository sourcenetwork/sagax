https://github.com/apple-oss-distributions/xnu/blob/main/bsd/kern/kern_mman.c and bsd/kern/kern_cs.c

- MAP_JIT is refused with EINVAL when combined with MAP_FIXED, MAP_SHARED, without MAP_ANON, or with MAP_RESILIENT_CODESIGN/MEDIA or MAP_TPRO (kern_mman.c mmap).
- 'code signing monitor denies JIT mapping' when vm_map_csm_allow_jit fails (kern_mman.c mmap).
- The file-backed branch of mmap has no code-signing check; signing is enforced later, per page (kern_mman.c; cs_invalid_page in kern_cs.c).
- Defaults: with CONFIG_ENFORCE_SIGNED_CODE both system and process enforcement default on; otherwise process enforcement defaults off. Comment: 'On iOS and related, both of these are set by default. On macOS, only cs_system_enforcement_enable' (kern_cs.c).
- cs_invalid_page: CS_KILL kills the process and denies the page; CS_HARD denies the mapping and keeps the process valid; otherwise a CS_VALID process loses CS_VALID and the page is allowed (kern_cs.c).
