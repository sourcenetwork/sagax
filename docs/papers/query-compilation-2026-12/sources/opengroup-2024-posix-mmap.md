https://pubs.opengroup.org/onlinepubs/9799919799/functions/mmap.html

- mmap adds an extra reference to the file 'which is not removed by a subsequent close()'; 'This reference shall be removed when there are no more mappings to the file.' (DESCRIPTION).
- 'If an implementation cannot support the combination of access types specified by prot, the call to mmap() shall fail.' (DESCRIPTION); rationale notes some implementations cannot do write and execute at once (RATIONALE).
- References to whole pages past the end of the object deliver SIGBUS (DESCRIPTION).
