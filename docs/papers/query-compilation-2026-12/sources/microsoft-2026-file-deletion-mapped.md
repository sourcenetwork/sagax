https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-deletefilea and https://learn.microsoft.com/en-us/windows-hardware/drivers/ddi/ntddk/ns-ntddk-_file_disposition_information_ex

- DeleteFile 'fails if an application attempts to delete a file that has other handles open for normal I/O or as a memory-mapped file (FILE_SHARE_DELETE must have been specified when other handles were opened)'; it 'marks a file for deletion on close' (DeleteFile remarks).
- FILE_DISPOSITION_POSIX_SEMANTICS removes the name while open handles keep working; STATUS_CANNOT_DELETE 'indicates that either the file is read-only, or there is an existing mapped view to the file' (FILE_DISPOSITION_INFORMATION_EX).
