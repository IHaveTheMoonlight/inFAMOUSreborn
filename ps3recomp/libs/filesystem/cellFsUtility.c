/*
 * ps3recomp - cellFsUtility HLE implementation
 *
 * Implemented using standard C file I/O. Path translation is
 * assumed to be handled at a higher level (cellFs layer).
 */

#include "cellFsUtility.h"
#include "../../runtime/ppu/ppu_memory.h"   /* GUEST_PTR, vm_write*: guest EA -> host pointer */
#include <errno.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>

#ifdef _WIN32
#include <direct.h>
#include <fcntl.h>
#include <io.h>
#define mkdir_p(path, mode) _mkdir(path)
#define FSU_OPEN _open
#define FSU_CLOSE _close
#define FSU_READ(fd, buf, n) _read((fd), (buf), (unsigned int)(n))
#define FSU_WRITE(fd, buf, n) _write((fd), (buf), (unsigned int)(n))
#define FSU_O_RDONLY _O_RDONLY
#define FSU_O_WRONLY _O_WRONLY
#define FSU_O_CREAT  _O_CREAT
#define FSU_O_TRUNC  _O_TRUNC
#define FSU_O_BINARY _O_BINARY
#define FSU_CREATE_MODE (_S_IREAD | _S_IWRITE)
typedef int fsu_ssize_t;
#else
#include <fcntl.h>
#include <unistd.h>
#define mkdir_p(path, mode) mkdir(path, mode)
#define FSU_OPEN open
#define FSU_CLOSE close
#define FSU_READ read
#define FSU_WRITE write
#define FSU_O_RDONLY O_RDONLY
#define FSU_O_WRONLY O_WRONLY
#define FSU_O_CREAT  O_CREAT
#define FSU_O_TRUNC  O_TRUNC
#define FSU_O_BINARY 0
#define FSU_CREATE_MODE 0666
typedef ssize_t fsu_ssize_t;
#endif

#if defined(__GNUC__) || defined(__clang__)
#define FSU_COLD __attribute__((cold, noinline))
#elif defined(_MSC_VER)
#define FSU_COLD __declspec(noinline)
#else
#define FSU_COLD
#endif

#if defined(__linux__)
#include <sys/sendfile.h>
#include <sys/types.h>
#endif

#define CELL_FS_UTIL_PATH_MAX 1024

/* Cold half of mkdirAll: copy the guest path and create parents one by one.
 * Keeping its 1 KiB buffer and stack canary out of the common fast path makes
 * repeated cellFsUtilMkdirAll calls on an existing directory cheap. */
static FSU_COLD void cellFsUtilMkdirAllSlow(const char* path, size_t len,
                                            u32 mode, int has_backslash)
{
    char tmp[CELL_FS_UTIL_PATH_MAX];
    memcpy(tmp, path, len + 1);

    if (has_backslash) {
        for (size_t i = 1; i < len; i++) {
            if (tmp[i] == '/' || tmp[i] == '\\') {
                if (tmp[i - 1] != '/') {
                    tmp[i] = '\0';
                    mkdir_p(tmp, mode);
                }
                tmp[i] = '/';
            }
        }
    } else {
        /* Common missing-parent case: only slashes can be separators. */
        for (size_t i = 1; i < len; i++) {
            if (tmp[i] == '/' && tmp[i - 1] != '/') {
                tmp[i] = '\0';
                mkdir_p(tmp, mode);
                tmp[i] = '/';
            }
        }
    }
    /* A trailing separator was already created by the scan above. */
    if (len == 0 || tmp[len - 1] != '/')
        mkdir_p(tmp, mode);
}

/* Create directory and all parents */
s32 cellFsUtilMkdirAll(const char* path, u32 mode)
{
    path = GUEST_PTR(path, const char*);
    if (!path) return (s32)CELL_FS_UTIL_ERROR_INVALID_ARGUMENT;

    size_t len = strlen(path);
    if (len >= CELL_FS_UTIL_PATH_MAX) return (s32)CELL_FS_UTIL_ERROR_INVALID_ARGUMENT;

    /* Fast path: a single mkdir either creates the leaf directly or tells us
     * the whole path already exists (the common repeat-call case). Paths with
     * backslashes keep the separator-normalisation path. */
    const int has_backslash = memchr(path, '\\', len) != NULL;
    if (!has_backslash && (mkdir_p(path, mode) == 0 || errno == EEXIST))
        return CELL_OK;

    cellFsUtilMkdirAllSlow(path, len, mode, has_backslash);
    return CELL_OK;
}

s32 cellFsUtilGetFileSize(const char* path, u64* size)
{
    path = GUEST_PTR(path, const char*);
    if (!path || !size) return (s32)CELL_FS_UTIL_ERROR_INVALID_ARGUMENT;

    struct stat st;
    if (stat(path, &st) != 0)
        return (s32)CELL_FS_UTIL_ERROR_NOT_FOUND;

    vm_write64((u32)(uintptr_t)size, (u64)st.st_size);
    return CELL_OK;
}

s32 cellFsUtilReadFile(const char* path, void* buf, u64 bufSize, u64* bytesRead)
{
    buf = GUEST_PTR(buf, void*);
    path = GUEST_PTR(path, const char*);
    if (!path || !buf) return (s32)CELL_FS_UTIL_ERROR_INVALID_ARGUMENT;

    /* Raw descriptors skip stdio's per-call buffer allocation and locking.
     * Loop for partial reads and cap each request at the Linux rw_verify_area
     * limit so huge buffers still make progress without EINVAL. */
    int fd = FSU_OPEN(path, FSU_O_RDONLY | FSU_O_BINARY);
    if (fd < 0) return (s32)CELL_FS_UTIL_ERROR_NOT_FOUND;

    const size_t want = (size_t)bufSize;
    size_t total = 0;
    unsigned char* dst = (unsigned char*)buf;
    while (total < want) {
        size_t chunk = want - total;
        if (chunk > 0x7ffff000u) chunk = 0x7ffff000u;
        fsu_ssize_t r = FSU_READ(fd, dst + total, chunk);
        if (r < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (r == 0) break;
        total += (size_t)r;
    }
    FSU_CLOSE(fd);

    if (bytesRead) vm_write64((u32)(uintptr_t)bytesRead, (u64)total);
    return CELL_OK;
}

s32 cellFsUtilWriteFile(const char* path, const void* buf, u64 size, u64* bytesWritten)
{
    buf = GUEST_PTR(buf, const void*);
    path = GUEST_PTR(path, const char*);
    if (!path || !buf) return (s32)CELL_FS_UTIL_ERROR_INVALID_ARGUMENT;

    int fd = FSU_OPEN(path, FSU_O_WRONLY | FSU_O_CREAT | FSU_O_TRUNC | FSU_O_BINARY,
                      FSU_CREATE_MODE);
    if (fd < 0) return (s32)CELL_FS_UTIL_ERROR_IO;

    const size_t want = (size_t)size;
    size_t total = 0;
    const unsigned char* src = (const unsigned char*)buf;
    while (total < want) {
        size_t chunk = want - total;
        if (chunk > 0x7ffff000u) chunk = 0x7ffff000u;
        fsu_ssize_t r = FSU_WRITE(fd, src + total, chunk);
        if (r < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (r == 0) break;
        total += (size_t)r;
    }
    FSU_CLOSE(fd);

    if (bytesWritten) vm_write64((u32)(uintptr_t)bytesWritten, (u64)total);
    return CELL_OK;
}

/* Portable fallback copy. Outlined and kept out of the hot text section so
 * the Linux regular-file sendfile path does not carry its 64 KiB buffer,
 * stack probe, and canary on every call. */
static FSU_COLD s32 cellFsUtilCopyFileStdio(const char* srcPath, const char* dstPath)
{
    FILE* src = fopen(srcPath, "rb");
    if (!src) return (s32)CELL_FS_UTIL_ERROR_NOT_FOUND;

    FILE* dst = fopen(dstPath, "wb");
    if (!dst) { fclose(src); return (s32)CELL_FS_UTIL_ERROR_IO; }

    char buf[65536];
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), src)) > 0) {
        if (fwrite(buf, 1, n, dst) != n) {
            fclose(src); fclose(dst);
            return (s32)CELL_FS_UTIL_ERROR_IO;
        }
    }

    fclose(src);
    fclose(dst);
    return CELL_OK;
}

s32 cellFsUtilCopyFile(const char* srcPath, const char* dstPath)
{
    dstPath = GUEST_PTR(dstPath, const char*);
    srcPath = GUEST_PTR(srcPath, const char*);
    if (!srcPath || !dstPath) return (s32)CELL_FS_UTIL_ERROR_INVALID_ARGUMENT;

#if defined(__linux__)
    int sfd = open(srcPath, O_RDONLY);
    if (sfd < 0) return (s32)CELL_FS_UTIL_ERROR_NOT_FOUND;

    struct stat st;
    if (fstat(sfd, &st) == 0 && S_ISREG(st.st_mode)) {
        int dfd = open(dstPath, O_WRONLY | O_CREAT | O_TRUNC, 0666);
        if (dfd < 0) { close(sfd); return (s32)CELL_FS_UTIL_ERROR_IO; }

        off_t off = 0;
        int ok = 1, retry_stdio = 0;
        for (;;) {
            /* A single large request lets the kernel splice the whole regular
             * file (up to ~2 GiB per syscall) instead of stopping every 1 MiB. */
            ssize_t n = sendfile(dfd, sfd, &off, (size_t)0x7ffff000u);
            if (n > 0) continue;
            if (n == 0) break;
            if (errno == EINTR) continue;
            if (errno == EINVAL || errno == ENOSYS || errno == EXDEV || errno == EOPNOTSUPP)
                retry_stdio = 1;
            ok = 0;
            break;
        }
        if (close(dfd) != 0) ok = 0;
        close(sfd);
        if (ok) return CELL_OK;
        if (!retry_stdio) return (s32)CELL_FS_UTIL_ERROR_IO;
    } else {
        close(sfd);
    }
#endif

    return cellFsUtilCopyFileStdio(srcPath, dstPath);
}

s32 cellFsUtilExists(const char* path)
{
    path = GUEST_PTR(path, const char*);
    if (!path) return 0;
    struct stat st;
    return (stat(path, &st) == 0) ? 1 : 0;
}
