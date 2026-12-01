https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-createfilemappinga

- PAGE_EXECUTE_READ: 'The file handle that the hFile parameter specifies must be created with the GENERIC_READ and GENERIC_EXECUTE access rights.' (flProtect).
- Mapped views hold a reference to the mapping object; it is not closed until all views are unmapped and all handles closed (Remarks).
