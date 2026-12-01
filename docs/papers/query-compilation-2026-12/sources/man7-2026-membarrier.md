https://man7.org/linux/man-pages/man2/membarrier.2.html

- MEMBARRIER_CMD_PRIVATE_EXPEDITED_SYNC_CORE (since 4.16): on return 'all its running thread siblings have executed a core serializing instruction', same process only, registration required (DESCRIPTION).
- EINVAL when the command is not implemented by the architecture (ERRORS).
