https://learn.microsoft.com/en-us/windows/win32/api/memoryapi/nf-memoryapi-mapviewoffile3 and .../nf-memoryapi-virtualalloc2

- Available from Windows 10, version 1803 (Requirements).
- With MEM_REPLACE_PLACEHOLDER the view replaces a placeholder reserved by VirtualAlloc2(MEM_RESERVE_PLACEHOLDER); 'BaseAddress and ViewSize must exactly match those of the placeholder' (AllocationType).
- When replacing a placeholder the offset need only be a multiple of the page size, not the allocation granularity (Offset).
- Placeholders can be split with VirtualFree(MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) (VirtualAlloc2 remarks).
