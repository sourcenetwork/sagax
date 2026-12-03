#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <unistd.h>

typedef ssize_t (*write_fn)(int, const void *, size_t);
typedef ssize_t (*pwrite_fn)(int, const void *, size_t, off_t);
typedef int (*fsync_fn)(int);
typedef int (*posix_fallocate_fn)(int, off_t, off_t);

static write_fn real_write = NULL;
static pwrite_fn real_pwrite = NULL;
static pwrite_fn real_pwrite64 = NULL;
static fsync_fn real_fsync = NULL;
static fsync_fn real_fdatasync = NULL;
static posix_fallocate_fn real_posix_fallocate = NULL;

static atomic_uint_fast64_t g_hits = 0;

static void init_syms(void) {
    if (!real_write) real_write = (write_fn)dlsym(RTLD_NEXT, "write");
    if (!real_pwrite) real_pwrite = (pwrite_fn)dlsym(RTLD_NEXT, "pwrite");
    if (!real_pwrite64) real_pwrite64 = (pwrite_fn)dlsym(RTLD_NEXT, "pwrite64");
    if (!real_fsync) real_fsync = (fsync_fn)dlsym(RTLD_NEXT, "fsync");
    if (!real_fdatasync) real_fdatasync = (fsync_fn)dlsym(RTLD_NEXT, "fdatasync");
    if (!real_posix_fallocate) {
        real_posix_fallocate = (posix_fallocate_fn)dlsym(RTLD_NEXT, "posix_fallocate");
    }
}

static int is_armed(void) {
    const char *arm = getenv("SAGAX_ARM_FILE");
    if (!arm || arm[0] == '\0') return 1;
    return access(arm, F_OK) == 0;
}

static uint64_t get_env_u64(const char *name, uint64_t def) {
    const char *v = getenv(name);
    if (!v || v[0] == '\0') return def;
    char *end = NULL;
    unsigned long long parsed = strtoull(v, &end, 10);
    if (end == v) return def;
    return (uint64_t)parsed;
}

static int is_target_sgax_fd(int fd) {
    const char *dir = getenv("SAGAX_FAULT_DIR");
    if (!dir || dir[0] == '\0' || fd < 0) return 0;

    char fd_path[64];
    char resolved[PATH_MAX];
    snprintf(fd_path, sizeof(fd_path), "/proc/self/fd/%d", fd);
    ssize_t n = readlink(fd_path, resolved, sizeof(resolved) - 1);
    if (n <= 0) return 0;
    resolved[n] = '\0';

    size_t dlen = strlen(dir);
    if ((size_t)n <= dlen) return 0;
    if (strncmp(resolved, dir, dlen) != 0) return 0;
    if (resolved[dlen] != '/' && dir[dlen - 1] != '/') return 0;

    const char *ext = ".sgax";
    size_t elen = 5;
    if ((size_t)n < elen) return 0;
    return strcmp(resolved + n - elen, ext) == 0;
}

static ssize_t write_prefix_and_die(int fd, const void *buf, size_t count, off_t off, int is_pwrite) {
    size_t torn = (size_t)get_env_u64("SAGAX_TORN_BYTES", 17);
    if (torn > count) torn = count;
    if (torn > 0) {
        if (is_pwrite && real_pwrite) {
            (void)real_pwrite(fd, buf, torn, off);
        } else if (real_write) {
            (void)real_write(fd, buf, torn);
        }
    }
    _exit(137);
}

ssize_t write(int fd, const void *buf, size_t count) {
    init_syms();
    const char *mode = getenv("SAGAX_FAULT_MODE");
    if (mode && is_armed() && is_target_sgax_fd(fd)) {
        if (strcmp(mode, "torn_write") == 0) {
            uint64_t nth = get_env_u64("SAGAX_FAULT_NTH", 1);
            if (atomic_fetch_add(&g_hits, 1) + 1 == nth) {
                return write_prefix_and_die(fd, buf, count, 0, 0);
            }
        } else if (strcmp(mode, "corrupt_unsynced_code") == 0) {
            uint64_t nth = get_env_u64("SAGAX_FAULT_NTH", 1);
            if (atomic_fetch_add(&g_hits, 1) + 1 == nth && count > 0) {
                uint8_t *tmp = (uint8_t *)malloc(count);
                if (tmp) {
                    memcpy(tmp, buf, count);
                    for (size_t i = 0; i < count; i++) {
                        tmp[i] ^= 0xA5;
                    }
                    (void)real_write(fd, tmp, count);
                    free(tmp);
                }
                _exit(137);
            }
        }
    }
    return real_write(fd, buf, count);
}

ssize_t pwrite(int fd, const void *buf, size_t count, off_t offset) {
    init_syms();
    const char *mode = getenv("SAGAX_FAULT_MODE");
    if (mode && is_armed() && is_target_sgax_fd(fd) && strcmp(mode, "torn_write") == 0) {
        uint64_t nth = get_env_u64("SAGAX_FAULT_NTH", 1);
        if (atomic_fetch_add(&g_hits, 1) + 1 == nth) {
            return write_prefix_and_die(fd, buf, count, offset, 1);
        }
    }
    return real_pwrite(fd, buf, count, offset);
}

ssize_t pwrite64(int fd, const void *buf, size_t count, off_t offset) {
    init_syms();
    const char *mode = getenv("SAGAX_FAULT_MODE");
    if (mode && is_armed() && is_target_sgax_fd(fd) && strcmp(mode, "torn_write") == 0) {
        uint64_t nth = get_env_u64("SAGAX_FAULT_NTH", 1);
        if (atomic_fetch_add(&g_hits, 1) + 1 == nth) {
            return write_prefix_and_die(fd, buf, count, offset, 1);
        }
    }
    if (real_pwrite64) return real_pwrite64(fd, buf, count, offset);
    return real_pwrite(fd, buf, count, offset);
}

int fsync(int fd) {
    init_syms();
    const char *mode = getenv("SAGAX_FAULT_MODE");
    if (mode && is_armed() && is_target_sgax_fd(fd)) {
        if (strcmp(mode, "cut_before_fdatasync") == 0) {
            uint64_t nth = get_env_u64("SAGAX_FAULT_NTH", 1);
            if (atomic_fetch_add(&g_hits, 1) + 1 == nth) {
                off_t end = lseek(fd, 0, SEEK_END);
                size_t wipe = (size_t)get_env_u64("SAGAX_TORN_BYTES", 128);
                if (end > 0 && wipe > 0) {
                    off_t pos = end > (off_t)wipe ? end - (off_t)wipe : 0;
                    uint8_t zeros[256];
                    memset(zeros, 0xCC, sizeof(zeros));
                    size_t wlen = (size_t)(end - pos);
                    if (wlen > sizeof(zeros)) wlen = sizeof(zeros);
                    (void)real_pwrite(fd, zeros, wlen, pos);
                }
                _exit(137);
            }
        } else if (strcmp(mode, "cut_after_fdatasync") == 0) {
            uint64_t nth = get_env_u64("SAGAX_FAULT_NTH", 1);
            if (atomic_fetch_add(&g_hits, 1) + 1 == nth) {
                int rc = real_fsync(fd);
                (void)rc;
                _exit(137);
            }
        }
    }
    return real_fsync(fd);
}

int fdatasync(int fd) {
    init_syms();
    const char *mode = getenv("SAGAX_FAULT_MODE");
    if (mode && is_armed() && is_target_sgax_fd(fd)) {
        if (strcmp(mode, "cut_before_fdatasync") == 0) {
            uint64_t nth = get_env_u64("SAGAX_FAULT_NTH", 1);
            if (atomic_fetch_add(&g_hits, 1) + 1 == nth) {
                off_t end = lseek(fd, 0, SEEK_END);
                size_t wipe = (size_t)get_env_u64("SAGAX_TORN_BYTES", 128);
                if (end > 0 && wipe > 0) {
                    off_t pos = end > (off_t)wipe ? end - (off_t)wipe : 0;
                    uint8_t zeros[256];
                    memset(zeros, 0xCC, sizeof(zeros));
                    size_t wlen = (size_t)(end - pos);
                    if (wlen > sizeof(zeros)) wlen = sizeof(zeros);
                    (void)real_pwrite(fd, zeros, wlen, pos);
                }
                _exit(137);
            }
        } else if (strcmp(mode, "cut_after_fdatasync") == 0) {
            uint64_t nth = get_env_u64("SAGAX_FAULT_NTH", 1);
            if (atomic_fetch_add(&g_hits, 1) + 1 == nth) {
                int rc = real_fdatasync(fd);
                (void)rc;
                _exit(137);
            }
        }
    }
    return real_fdatasync(fd);
}

int posix_fallocate(int fd, off_t offset, off_t len) {
    init_syms();
    const char *mode = getenv("SAGAX_FAULT_MODE");
    if (mode && is_armed() && is_target_sgax_fd(fd) &&
        strcmp(mode, "cut_mid_segment_create") == 0) {
        uint64_t nth = get_env_u64("SAGAX_FAULT_NTH", 1);
        if (atomic_fetch_add(&g_hits, 1) + 1 == nth) {
            uint8_t partial[512];
            memset(partial, 0x5A, sizeof(partial));
            (void)real_write(fd, partial, sizeof(partial));
            _exit(137);
        }
    }
    return real_posix_fallocate(fd, offset, len);
}
