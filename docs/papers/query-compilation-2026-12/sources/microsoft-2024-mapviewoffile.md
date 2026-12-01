https://learn.microsoft.com/en-us/windows/win32/api/memoryapi/nf-memoryapi-mapviewoffile

- FILE_MAP_EXECUTE: 'An executable view of the file is mapped'; the mapping object must have been created with PAGE_EXECUTE_READ, PAGE_EXECUTE_WRITECOPY or PAGE_EXECUTE_READWRITE (dwDesiredAccess).
- The offset 'must be a multiple of the system's memory allocation granularity' (dwFileOffsetLow / Remarks).
- FILE_MAP_TARGETS_INVALID: sets all locations in the view as invalid CFG targets (dwDesiredAccess).
- Views are not guaranteed coherent with ReadFile/WriteFile access to the same file (Remarks).
- Access to a view can raise EXCEPTION_IN_PAGE_ERROR on I/O failure; use structured exception handling (Remarks).
