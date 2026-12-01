https://learn.microsoft.com/en-us/windows/win32/memory/memory-protection-constants

- 'The default behavior for executable pages allocated is to be marked valid call targets for CFG.' (PAGE_TARGETS_INVALID).
- PAGE_TARGETS_INVALID and PAGE_TARGETS_NO_UPDATE control CFG target state; SetProcessValidCallTargets sets targets (PAGE_TARGETS_* entries).
