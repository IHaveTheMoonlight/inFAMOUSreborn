/*
 * ps3recomp - cellSaveData HLE implementation
 *
 * Game save data management with callback-driven flow.
 * Save data is stored under: {root}/gamedata/dev_hdd0/home/00000001/savedata/{dirName}/
 */

#include "cellSaveData.h"
#include "ps3emu/guest_call.h"
#include "../../runtime/ppu/ppu_memory.h"
#include "../../runtime/memory/vm.h"
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <errno.h>
#include <time.h>

/* glibc's <sys/stat.h> exposes st_atime/st_mtime/st_ctime as macros (st_atim.tv_sec
 * etc.) that collide with the identically named members of CellSaveData*Stat; undef
 * them so the struct fields resolve, and read host times via the explicit timespec
 * fields in the POSIX branches below. */
#ifdef st_atime
#  undef st_atime
#endif
#ifdef st_mtime
#  undef st_mtime
#endif
#ifdef st_ctime
#  undef st_ctime
#endif

#ifdef _WIN32
#  include <windows.h>
#  include <io.h>
#  include <direct.h>
#  define HOST_MKDIR(p) _mkdir(p)
#  define HOST_STAT     _stat64
#  define HOST_STAT_T   struct __stat64
#else
#  include <unistd.h>
#  include <dirent.h>
#  include <sys/types.h>
#  define HOST_MKDIR(p) mkdir(p, 0755)
#  define HOST_STAT     stat
#  define HOST_STAT_T   struct stat
#endif

#ifdef _MSC_VER
#  define SD_NOINLINE __declspec(noinline)
#  define SD_INLINE __forceinline
#  define SD_COLD
#  define SD_LIKELY(x)   (x)
#  define SD_UNLIKELY(x) (x)
#else
#  define SD_NOINLINE __attribute__((noinline))
#  define SD_INLINE inline __attribute__((always_inline))
#  define SD_COLD __attribute__((cold))
#  define SD_LIKELY(x)   __builtin_expect(!!(x), 1)
#  define SD_UNLIKELY(x) __builtin_expect(!!(x), 0)
#endif

/* ---------------------------------------------------------------------------
 * Internal helpers
 * -----------------------------------------------------------------------*/

static char s_save_root[1024] = "./gamedata/dev_hdd0/home/00000001/savedata";
static volatile int s_save_root_ready = 0;

/* Optional game-specific hook invoked after a successful ListLoad2. */
void (*volatile g_savedata_post_load_fn)(void) = NULL;

#ifdef _WIN32
/* Optional in-game overlay hooks (implemented in libs/video/rsx_ui_overlay.c). */
extern int  uiov_dialog_available(void);
extern int  uiov_savedata_pick(int is_save, const char* const* titles,
                               const char* const* subtitles,
                               const char* const* dates,
                               int count, int default_idx);
extern void uiov_toast(const char* msg, int duration_ms);

static SD_NOINLINE SD_COLD int savedata_overlay_enabled_init(void)
{
    const char* e = getenv("MSGDIALOG_NATIVE");
    return (!e || !e[0] || e[0] == '0') ? 0 : 1;
}
static inline int savedata_overlay_enabled(void)
{
    static volatile int s_mode = -1;
    int m = s_mode;
    if (SD_UNLIKELY(m < 0)) {
        m = savedata_overlay_enabled_init();
        s_mode = m;
    }
    return m != 0;
}
#endif

static SD_NOINLINE SD_COLD void savedata_log_save_root(const char* root)
{
    printf("[cellSaveData] v219 SAVEDATA_ROOT -> %s\n", root);
}

/* v219 SAVEDATA_ROOT=<dir>: use another savedata folder (the unattended CITY bench keeps its own save there, so the
 * player's saves are never read or written by a bench run). */
static SD_NOINLINE void save_root_init_slow(void)
{
    const char* e = getenv("SAVEDATA_ROOT");
    if (e && *e) {
        snprintf(s_save_root, sizeof s_save_root, "%s", e);
        savedata_log_save_root(s_save_root);
    }
    s_save_root_ready = 1;
}
static inline void save_root_init(void)
{
    if (SD_UNLIKELY(!s_save_root_ready)) save_root_init_slow();
}

/* Ensure directory (and parents) exist */
static void ensure_dirs(const char* path)
{
    HOST_STAT_T st;
    if (HOST_STAT(path, &st) == 0) {
#ifdef _WIN32
        if (st.st_mode & _S_IFDIR) return;
#else
        if (S_ISDIR(st.st_mode)) return;
#endif
    }

    char tmp[1024];
    size_t len = strnlen(path, sizeof(tmp) - 1);
    memcpy(tmp, path, len);
    tmp[len] = '\0';

    for (char* p = tmp + 1; *p; p++) {
        if (*p == '/' || *p == '\\') {
            char saved = *p;
            *p = '\0';
            HOST_MKDIR(tmp);
            *p = saved;
        }
    }
    HOST_MKDIR(tmp);
}

static size_t sd_join_path(char* dst, size_t cap,
                           const char* a, size_t alen,
                           const char* b, size_t blen)
{
    if (!cap) return 0;
    size_t pos = 0;
    size_t rem = cap - 1;
    if (alen > rem) alen = rem;
    if (alen) { memcpy(dst, a, alen); pos = alen; rem -= alen; }
    if (rem) {
#ifdef _WIN32
        dst[pos++] = '\\';
#else
        dst[pos++] = '/';
#endif
        rem--;
    }
    if (blen > rem) blen = rem;
    if (blen) { memcpy(dst + pos, b, blen); pos += blen; }
    dst[pos] = '\0';
#ifdef _WIN32
    for (size_t i = 0; i < alen; i++) {
        if (dst[i] == '/') dst[i] = '\\';
    }
#endif
    return pos;
}

static size_t build_save_path(char* buf, size_t buf_size, const char* dirName)
{
    save_root_init();
    const size_t root_len = strlen(s_save_root);
    return sd_join_path(buf, buf_size, s_save_root, root_len,
                        dirName, strlen(dirName));
}

/* The generic HLE adapter passes PPC register values raw, so string args
 * arrive as GUEST addresses (< 4GB). Translate to a host pointer once at
 * the entry point; the internal helpers all expect host char*. */
static const char* savedata_host_str(const char* p)
{
    uintptr_t v = (uintptr_t)p;
    if (v && v < 0x100000000ull)
        return (const char*)(vm_base + (uint32_t)v);
    return p;
}

static int savedata_probe_save(const char* path, size_t path_len,
                               HOST_STAT_T* out_dir_st,
                               int* out_has_dir_st, char sfo_path[1024])
{
    if (out_has_dir_st) *out_has_dir_st = 0;
    HOST_STAT_T st;
    if (HOST_STAT(path, &st) != 0)
        return 0;
#ifdef _WIN32
    if (!(st.st_mode & _S_IFDIR)) return 0;
#else
    if (!S_ISDIR(st.st_mode)) return 0;
#endif
    if (out_dir_st && out_has_dir_st) {
        *out_dir_st = st;
        *out_has_dir_st = 1;
    }
    sd_join_path(sfo_path, 1024, path, path_len, "PARAM.SFO", 9);
    HOST_STAT_T sfo_st;
    return HOST_STAT(sfo_path, &sfo_st) == 0;
}

/* ---------------------------------------------------------------------------
 * Guest-callback marshalling
 *
 * The funcStat / funcFile callbacks the game registers are GUEST function
 * pointers (OPD addresses), not host-callable. We have to:
 *   1. Allocate guest memory for the StatGet/StatSet/CBResult structures
 *   2. Write the structs in big-endian format
 *   3. Dispatch the OPD via g_ps3_guest_caller with the guest pointers
 *   4. Read the structures back (game may have updated CBResult.result)
 *
 * Layout (sizes in PS3 ABI, all big-endian, 32-bit pointers):
 *   CellSaveDataCBResult:    4 + 4 + 4 + 4 + 4                = 20 bytes
 *   CellSaveDataStatGet:     4 + 4 + 56 + 1552 + 4*5 + 4      = 1640 bytes
 *   CellSaveDataStatSet:     4 + 4 + 4                        = 12 bytes (pointers + reCreateMode)
 *
 * We use a fixed scratch region at 0x024E0000 (128 KB, just before the
 * cmdbuf region at 0x02500000). Only one savedata operation is in flight
 * at a time, so a bump allocator is sufficient.
 * -----------------------------------------------------------------------*/

#define SAVEDATA_SCRATCH_BASE  0x024E0000u
#define SAVEDATA_SCRATCH_SIZE  0x00020000u  /* 128 KB */

static uint32_t s_scratch_base = SAVEDATA_SCRATCH_BASE;
static uint32_t s_scratch_size = SAVEDATA_SCRATCH_SIZE;
static uint32_t s_scratch_next = SAVEDATA_SCRATCH_BASE;

/* Configure a committed, runtime-owned guest window before guest execution.
 * Ports with modules at the legacy default must supply nonoverlapping space. */
s32 cellSaveData_set_scratch_region(u32 base, u32 size)
{
    if (!base || (base & 15) || size < 0x20000u || (u64)base + size > UINT32_MAX)
        return CELL_SAVEDATA_ERROR_PARAM;
    s_scratch_base = base; s_scratch_size = size; s_scratch_next = base;
    return CELL_OK;
}

static void scratch_reset(void) { s_scratch_next = s_scratch_base; }

static uint32_t scratch_alloc_raw(uint32_t size)
{
    /* 16-byte align */
    size = (size + 0xF) & ~0xFu;
    if ((u64)s_scratch_next + size > (u64)s_scratch_base + s_scratch_size)
        return 0;
    uint32_t addr = s_scratch_next;
    s_scratch_next += size;
    return addr;
}

static uint32_t scratch_alloc(uint32_t size)
{
    uint32_t addr = scratch_alloc_raw(size);
    if (!addr) return 0;
    /* Zero-init */
    memset(vm_base + addr, 0, (size + 0xF) & ~0xFu);
    return addr;
}

static SD_INLINE void sd_put_be32(void* dst, u32 v)
{
    u32 be = ps3_bswap32(v);
    memcpy(dst, &be, sizeof(be));
}

static SD_INLINE void sd_put_be64(void* dst, u64 v)
{
    u64 be = ps3_bswap64(v);
    memcpy(dst, &be, sizeof(be));
}

/* Big-endian struct field writers. Offsets are in PS3 ABI layout.
 *
 * CellSaveDataCBResult (sysutil_savedata.h) is 20 bytes, and invalidMsg is a
 * POINTER, not an inline buffer:
 *   int   result;                +0
 *   unsigned int progressBarInc; +4
 *   int   errNeedSizeKB;         +8
 *   char *invalidMsg;            +12   (32-bit guest pointer, NULL when unused)
 *   void *userdata;              +16   (32-bit guest pointer)
 *
 * userdata is the pointer the title handed to cellSaveData*(..., userdata) and
 * it MUST be echoed back here: a callback typically recovers its own object
 * from it. LBP's funcStat is literally
 *     v = cbResult->userdata; r = (*(v+104))(cbResult, get, set); ...
 * so leaving it zero made it dispatch through guest address 104, read the VM's
 * zero-fill, and report CELL_SAVEDATA_CBRESULT_ERR_NODATA (-4) -- it never
 * reached its own handler at all. */
static SD_INLINE void marshal_cbresult_init(uint32_t addr, s32 result, uint32_t userdata_ea)
{
    /* The callback struct comes from zeroed scratch; only non-zero live fields
     * need explicit stores (OK_NEXT == 0 and the other three stay zero). */
    if (SD_UNLIKELY(result != 0))
        vm_write32(addr + 0, (uint32_t)result);  /* result */
    vm_write32(addr + 16, userdata_ea);          /* userdata (echoed back) */
}

static s32 marshal_cbresult_read_result(uint32_t addr)
{
    return (s32)vm_read32(addr + 0);
}

/* PS3 ABI layout of CellSaveDataStatGet (all big-endian on PPC, 32-bit pointers):
 *   s32 hddFreeSizeKB                     +0
 *   u32 isNewData                         +4
 *   CellSaveDataDirStat dir               +8   (s64*3 + char[32] = 56 bytes)
 *   CellSaveDataSystemFileParam getParam  +64  (128+128+1024+4+4+8+256 = 1552 bytes)
 *   u32 bind                              +1616
 *   s32 sizeKB                            +1620
 *   s32 sysSizeKB                         +1624
 *   u32 fileNum                           +1628
 *   u32 fileListNum                       +1632
 *   ptr fileList                          +1636 (32-bit guest ptr)
 *   reserved[64]                          +1640
 *   total                                 1704 bytes
 */
#define SAVEDATA_STATGET_SIZE   1704u
#define SAVEDATA_STATSET_SIZE   16u    /* setParam ptr + reCreateMode + indicator ptr */
#define SAVEDATA_CBRESULT_SIZE  20u    /* s32 + u32 + s32 + char* + void* */

/* CellSaveDataFileGet is 0x44 (excSize + reserved[64]); CellSaveDataFileSet is
 * 0x30 (fileOperation, reserved, fileType, secureFileId[16], fileName ptr,
 * fileOffset, fileSize, fileBufSize, fileBuf ptr). */
#define SAVEDATA_FILEGET_SIZE   0x44u
#define SAVEDATA_FILESET_SIZE   0x30u

static SD_NOINLINE SD_COLD void savedata_log_scratch_fail(void)
{
    printf("[cellSaveData] scratch alloc failed\n");
}

static SD_NOINLINE SD_COLD void savedata_log_stat_dispatch(uint32_t func_opd, uint32_t cb_ea,
                                                   uint32_t get_ea, uint32_t set_ea,
                                                   int is_new, uint32_t userdata_ea)
{
    printf("[cellSaveData] dispatching funcStat OPD=0x%08X (cb=0x%X get=0x%X set=0x%X, isNew=%d, userdata=0x%08X)\n",
           func_opd, cb_ea, get_ea, set_ea, is_new, userdata_ea);
}

static SD_NOINLINE SD_COLD void savedata_log_stat_result(s32 result)
{
    printf("[cellSaveData] funcStat returned cbResult.result=%d\n", result);
}

static SD_NOINLINE SD_COLD void savedata_log_select_dispatch(const char* who, uint32_t func_opd,
                                                     uint32_t dirCount, uint32_t listed)
{
    printf("[cellSaveData] dispatching %s OPD=0x%08X (dirNum=%u listed=%u)%c",
           who, func_opd, dirCount, listed, 10);
}

static SD_NOINLINE SD_COLD void savedata_log_select_result(const char* who, s32 result,
                                                   uint32_t fixed_n, int has_new,
                                                   const char* selected)
{
    printf("[cellSaveData] %s returned cbResult.result=%d fixed=%u newData=%s -> '%s'%c",
           who, result, fixed_n, has_new ? "yes" : "no", selected, 10);
}

static SD_NOINLINE SD_COLD void savedata_log_exec_begin(int is_save, const char* dirName, int is_new)
{
    printf("[cellSaveData] %s dir='%s' (new=%d)\n",
           is_save ? "SAVE" : "LOAD", dirName, is_new);
}

static SD_NOINLINE SD_COLD void savedata_log_stat_error(s32 result)
{
    printf("[cellSaveData] stat callback returned error %d\n", result);
}

static SD_NOINLINE SD_COLD void savedata_log_file_op(const CellSaveDataFileSet* fileSet, s32 exc)
{
    printf("[cellSaveData] file op=%u type=%u name='%s' off=%u size=%u buf=%u -> %d\n",
           fileSet->fileOperation, fileSet->fileType,
           fileSet->fileName ? fileSet->fileName : "", fileSet->fileOffset,
           fileSet->fileSize, fileSet->fileBufSize, exc);
}

static SD_NOINLINE SD_COLD void savedata_log_exec_complete(int is_save, const char* dirName)
{
    printf("[cellSaveData] %s complete for '%s'\n",
           is_save ? "SAVE" : "LOAD", dirName);
}

static SD_NOINLINE SD_COLD void savedata_log_file_open_fail(const char* what, const char* path)
{
    printf("[cellSaveData] file %s: cannot open '%s'\n", what, path);
}

static SD_NOINLINE SD_COLD void savedata_log_fixed_call(uint32_t funcFixed, u32 listed, u32 count)
{
    printf("[cellSaveData] savedata_fixed: calling funcFixed=0x%08X (%u dirs listed of %u)\n",
           funcFixed, listed, count);
}

static SD_NOINLINE SD_COLD void savedata_log_fixed_result(s32 result)
{
    printf("[cellSaveData] savedata_fixed: funcFixed returned cbresult=%d\n", result);
}

static SD_NOINLINE SD_COLD void savedata_log_fixed_reject(s32 result, u32 listed, u32 count,
                                                  u32 prefix_ea, const char* root)
{
    printf("[cellSaveData] savedata_fixed: cbresult=%d listed=%u/%u prefix='%s' root='%s'\n",
           result, listed, count,
           prefix_ea ? (const char*)(vm_base + prefix_ea) : "", root);
}

static SD_NOINLINE SD_COLD void savedata_log_fixed_proceed(const char* directory, u32 listed)
{
    printf("[cellSaveData] %s: proceeding with dir='%s' (%u listed)\n",
           "savedata_fixed", directory, listed);
}

static SD_NOINLINE SD_COLD void savedata_log_api(const char* fn, u32 version)
{
    printf("[cellSaveData] %s(version=%u)\n", fn, version);
}

static SD_NOINLINE SD_COLD void savedata_log_api_dir(const char* fn, u32 version, const char* dirName)
{
    printf("[cellSaveData] %s(version=%u, dir='%s')\n", fn, version, dirName ? dirName : "<null>");
}

static SD_NOINLINE SD_COLD void savedata_log_delete2(u32 container)
{
    printf("[cellSaveData] Delete2(container=%u)\n", container);
}

static SD_NOINLINE SD_COLD void savedata_log_delete(u32 version, const char* dirName, u32 container)
{
    (void)version;
    printf("[cellSaveData] Delete(dir='%s', container=%u)\n", dirName ? dirName : "<null>", container);
}

static SD_NOINLINE SD_COLD void savedata_log_user_auto(int is_load, u32 userId)
{
    if (is_load)
        printf("[cellSaveData] UserAutoLoad(user=%u) [8-arg path: userdata unavailable]\n", userId);
    else
        printf("[cellSaveData] UserAutoSave(user=%u)\n", userId);
}

static SD_NOINLINE SD_COLD void savedata_log_ctx_user_autoload(u32 userId, u32 userdata)
{
    printf("[cellSaveData] UserAutoLoad(user=%u, userdata=0x%08X)\n", userId, userdata);
}

/* Preserve callback-updated userdata and read the requested operation back
 * before scratch is reused. FileGet reports the previous operation's byte count. */
static SD_NOINLINE s32 dispatch_func_file(uint32_t func_opd, uint32_t* userdata_ea,
                                          u32 exc_size, CellSaveDataFileSet* out)
{
    if (!g_ps3_guest_caller) return CELL_SAVEDATA_CBRESULT_ERR_FAILURE;
    scratch_reset();
    u32 cb_ea = scratch_alloc(SAVEDATA_CBRESULT_SIZE);
    u32 get_ea = scratch_alloc(SAVEDATA_FILEGET_SIZE);
    u32 set_ea = scratch_alloc(SAVEDATA_FILESET_SIZE);
    if (!cb_ea || !get_ea || !set_ea) return CELL_SAVEDATA_CBRESULT_ERR_FAILURE;
    marshal_cbresult_init(cb_ea, CELL_SAVEDATA_CBRESULT_OK_NEXT, *userdata_ea);
    if (exc_size) vm_write32(get_ea, exc_size);   /* scratch is already zeroed */
    g_ps3_guest_caller(func_opd, cb_ea, get_ea, set_ea, 0, 0, 0, 0, 0);
    *userdata_ea = vm_read32(cb_ea + 16);
    out->reserved = NULL;
    out->fileOperation = vm_read32(set_ea);
    out->fileType = vm_read32(set_ea + 8);
    memcpy(out->secureFileId, vm_base + set_ea + 12, 16);
    u32 name = vm_read32(set_ea + 28), buffer = vm_read32(set_ea + 44);
    out->fileName = name ? (char*)vm_base + name : NULL;
    out->fileOffset = vm_read32(set_ea + 32);
    out->fileSize = vm_read32(set_ea + 36);
    out->fileBufSize = vm_read32(set_ea + 40);
    out->fileBuf = buffer ? vm_base + buffer : NULL;
    /* fread/fwrite on fileBuf go through the kernel, which cannot fault in a
     * demand-committed guest page (see sys_fs_read). Commit it first. */
    if (buffer && out->fileBufSize) vm_commit(buffer, out->fileBufSize);
    return marshal_cbresult_read_result(cb_ea);
}

/* Dispatch funcStat callback via the guest-caller hook.
 * Returns the cbResult.result value the callback wrote, or
 * CELL_SAVEDATA_CBRESULT_ERR_FAILURE if no dispatcher is installed. */
static SD_NOINLINE s32 dispatch_func_stat_full(uint32_t func_opd, int is_new, const char* dirName,
                                               uint32_t* userdata_ea, const CellSaveDataStatGet* input,
                                               CellSaveDataStatSet* output)
{
    if (!g_ps3_guest_caller) return CELL_SAVEDATA_CBRESULT_ERR_FAILURE;

    scratch_reset();
    uint32_t cb_ea  = scratch_alloc(SAVEDATA_CBRESULT_SIZE);
    /* get_ea is overwritten below except for the 64-byte reserved tail; the
     * file-list block is fully written, so zeroing them up front is wasted. */
    uint32_t get_ea = scratch_alloc_raw(SAVEDATA_STATGET_SIZE);
    uint32_t set_ea = scratch_alloc(SAVEDATA_STATSET_SIZE);
    if (!cb_ea || !get_ea || !set_ea) {
        savedata_log_scratch_fail();
        return CELL_SAVEDATA_CBRESULT_ERR_FAILURE;
    }
    memset(vm_base + get_ea + 1640, 0,
           ((SAVEDATA_STATGET_SIZE + 0xFu) & ~0xFu) - 1640u);

    marshal_cbresult_init(cb_ea, CELL_SAVEDATA_CBRESULT_OK_NEXT, *userdata_ea);
    /* Pack the StatGet header + dirName (hddFreeSizeKB, isNewData, dir times
     * and the 32-byte name) into one 64-byte guest write. */
    unsigned char head[64];
    sd_put_be32(head + 0,  input ? (u32)input->hddFreeSizeKB : (u32)(1024 * 1024));
    sd_put_be32(head + 4,  is_new ? 1u : 0u);
    sd_put_be64(head + 8,  input ? (u64)input->dir.st_atime : 0);
    sd_put_be64(head + 16, input ? (u64)input->dir.st_mtime : 0);
    sd_put_be64(head + 24, input ? (u64)input->dir.st_ctime : 0);
    memset(head + 32, 0, 32);
    if (dirName) {
        size_t len = strnlen(dirName, CELL_SAVEDATA_DIRNAME_SIZE - 1);
        memcpy(head + 32, dirName, len);
    }
    vm_memcpy_to(get_ea, head, sizeof(head));
    if (input) {
        /* One copy for the 1552-byte SystemFileParam, then byte-swap the
         * attribute field in place. */
        const char* src_param = (const char*)&input->getParam;
        char* dst_param = (char*)vm_base + get_ea + 64;
        memcpy(dst_param, src_param, 1552);
        u32 attr_be = ps3_bswap32(input->getParam.attribute);
        memcpy(dst_param + 1280, &attr_be, 4);
        /* Records overwrite every byte below, so the raw allocation avoids a
         * second zero-fill over the whole file list. */
        u32 files = input->fileListNum ? scratch_alloc_raw(input->fileListNum * 56u) : 0;
        if (input->fileListNum && !files) return CELL_SAVEDATA_CBRESULT_ERR_FAILURE;
        /* Pack the tail (bind .. fileList pointer) in one 24-byte block. */
        unsigned char tail[24];
        sd_put_be32(tail + 0,  input->bind);
        sd_put_be32(tail + 4,  (u32)input->sizeKB);
        sd_put_be32(tail + 8,  (u32)input->sysSizeKB);
        sd_put_be32(tail + 12, input->fileNum);
        sd_put_be32(tail + 16, input->fileListNum);
        sd_put_be32(tail + 20, files);
        vm_memcpy_to(get_ea + 1616, tail, sizeof(tail));
        /* Build contiguous 56-byte big-endian records in a compact stack block
         * and commit each block to guest memory with one vm_memcpy_to. */
        unsigned char recs[8 * 56];
        for (u32 done = 0; done < input->fileListNum; ) {
            u32 n = input->fileListNum - done;
            if (n > 8) n = 8;
            for (u32 k = 0; k < n; k++) {
                const CellSaveDataFileStat* f = input->fileList + done + k;
                unsigned char* rec = recs + (size_t)k * 56u;
                const u64 type_be = (u64)ps3_bswap32(f->fileType);
                memcpy(rec + 0, &type_be, 8);   /* BE32 fileType + zero reserved */
                sd_put_be64(rec + 8, f->st_size);
                sd_put_be64(rec + 16, (u64)f->st_atime);
                sd_put_be64(rec + 24, (u64)f->st_mtime);
                sd_put_be64(rec + 32, (u64)f->st_ctime);
                memcpy(rec + 40, f->fileName, CELL_SAVEDATA_FILENAME_SIZE);
                memset(rec + 53, 0, 3);
            }
            vm_memcpy_to(files + done * 56u, recs, (size_t)n * 56u);
            done += n;
        }
    }
    /* StatSet zero-init by scratch_alloc */

    savedata_log_stat_dispatch(func_opd, cb_ea, get_ea, set_ea, is_new, *userdata_ea);
    g_ps3_guest_caller(func_opd, cb_ea, get_ea, set_ea, 0, 0, 0, 0, 0);

    *userdata_ea = vm_read32(cb_ea + 16);
    if (output) {
        u32 params = vm_read32(set_ea);
        output->setParam = params ? (CellSaveDataSystemFileParam*)(vm_base + params) : NULL;
        output->reCreateMode = vm_read32(set_ea + 4);
        output->indicator = NULL;
    }
    s32 result = marshal_cbresult_read_result(cb_ea);
    savedata_log_stat_result(result);
    return result;
}

/* Dispatch a List/Fixed selection callback.
 *
 * The four List/Fixed entry points used to call the guest OPD as a HOST
 * function pointer with HOST struct pointers -- `funcList(&cbResult, &listGet,
 * &listSet)`. That is an immediate access violation the first time a title
 * actually reaches one, and none did until Virtua Fighter 5 called
 * cellSaveDataFixedLoad: rip == the guest OPD address, 0x00691F30.
 *
 * ponytail: this dispatches through the guest caller with ZEROED guest
 * structures rather than marshalling the directory list. With no save data on
 * the VFS the list is empty anyway, which is the honest answer, and a title
 * sees "nothing to select" and proceeds with defaults. Marshal CellSaveData-
 * ListGet/ListSet properly when a title needs to pick an existing save; the
 * layouts are the only missing piece, and dispatch_func_stat next door is the
 * shape to copy. */
/* List callback. The directory list is marshalled into the title's own
 * CellSaveDataSetBuf (SDK: "dirList uses CellSaveDataSetBuf *buf"), and the
 * directory/slot list the title returns is read back out of the GUEST
 * CellSaveDataListSet.
 *
 * Guest layouts (sysutil_savedata.h, 32-bit pointers):
 *   ListGet  { dirNum +0; dirListNum +4; dirList* +8; reserved[64] }
 *   ListSet  { focusPosition +0; focusDirName* +4; fixedListNum +8;
 *              fixedList* +12; newData* +16; reserved* +20 }
 *   NewData  { iconPosition +0; dirName* +4; icon* +8; reserved* +12 }
 *   DirList  { dirName[32]; listParam[8]; reserved[8] }  (48 bytes)
 *   SetBuf   { dirListMax +0; fileListMax +4; reserved[6]; bufSize +32; buf* +36 }
 */
#define SAVEDATA_PICK_MAX 64

typedef struct SavedataSelectOut {
    char     fixed_dirs[SAVEDATA_PICK_MAX][CELL_SAVEDATA_DIRNAME_SIZE];
    u32      fixed_count;
    char     new_dir[CELL_SAVEDATA_DIRNAME_SIZE];
    char     focus_dir[CELL_SAVEDATA_DIRNAME_SIZE];
    u32      focus_pos;
    char     default_dir[CELL_SAVEDATA_DIRNAME_SIZE];
} SavedataSelectOut;

static void sd_read_guest_str(uint32_t ea, char* out, size_t cap)
{
    if (!cap) return;
    out[0] = '\0';
    if (!ea) return;
    const char* src = (const char*)vm_base + ea;
    size_t len = strnlen(src, cap - 1);
    if (len) memcpy(out, src, len);
    out[len] = '\0';
}

static void marshal_listget_head(uint32_t addr, u32 total, u32 listed, u32 list_ea)
{
    unsigned char head[12];
    sd_put_be32(head + 0, total);
    sd_put_be32(head + 4, listed);
    sd_put_be32(head + 8, list_ea);
    vm_memcpy_to(addr, head, sizeof(head));
}

static s32 dispatch_func_select(uint32_t func_opd, const CellSaveDataDirList* dirList,
                                uint32_t totalDirCount, uint32_t dirCount,
                                uint32_t setBuf_ea, int is_save,
                                uint32_t* userdata_ea, const char* who,
                                SavedataSelectOut* out)
{
    memset(out, 0, sizeof(*out));
    if (!g_ps3_guest_caller) return CELL_SAVEDATA_CBRESULT_ERR_FAILURE;

    scratch_reset();
    uint32_t cb_ea  = scratch_alloc(SAVEDATA_CBRESULT_SIZE);
    /* CellSaveDataListGet is 76 bytes: dirNum, dirListNum, dirList*, reserved[64]. */
    uint32_t get_ea = scratch_alloc(0x4Cu);
    /* CellSaveDataListSet is 24 bytes (focusPosition, focusDirName,
     * fixedListNum, fixedList, newData, reserved). */
    uint32_t set_ea = scratch_alloc(24u);
    if (!cb_ea || !get_ea || !set_ea) return CELL_SAVEDATA_CBRESULT_ERR_FAILURE;
    /* Firmware seeds the list with the list head focused before funcList. */
    vm_write32(set_ea + 0, CELL_SAVEDATA_FOCUSPOS_LISTHEAD);

    uint32_t buf_ea = 0, cap = 0;
    if (setBuf_ea) {
        buf_ea = vm_read32(setBuf_ea + 36);
        cap = vm_read32(setBuf_ea + 32) / 48u;
        uint32_t dir_max = vm_read32(setBuf_ea + 0);
        if (dir_max < cap) cap = dir_max;
    }
    uint32_t listed = buf_ea ? (dirCount < cap ? dirCount : cap) : 0;
    if (listed)
        vm_memcpy_to(buf_ea, dirList, (size_t)listed * 48u);

    marshal_cbresult_init(cb_ea, CELL_SAVEDATA_CBRESULT_OK_NEXT, userdata_ea ? *userdata_ea : 0);
    marshal_listget_head(get_ea, totalDirCount, listed, listed ? buf_ea : 0);

    savedata_log_select_dispatch(who, func_opd, totalDirCount, listed);
    g_ps3_guest_caller(func_opd, cb_ea, get_ea, set_ea, 0, 0, 0, 0, 0);

    if (userdata_ea) *userdata_ea = vm_read32(cb_ea + 16);
    s32 result = marshal_cbresult_read_result(cb_ea);

    const uint32_t focus_pos = vm_read32(set_ea + 0);
    const uint32_t focus_ea  = vm_read32(set_ea + 4);
    const uint32_t fixed_n   = vm_read32(set_ea + 8);
    const uint32_t fixed_ea  = vm_read32(set_ea + 12);
    const uint32_t newd_ea   = vm_read32(set_ea + 16);
    const uint32_t new_name  = newd_ea ? vm_read32(newd_ea + 4) : 0;

    out->focus_pos = focus_pos;
    sd_read_guest_str(focus_ea, out->focus_dir, sizeof(out->focus_dir));
    sd_read_guest_str(new_name, out->new_dir, sizeof(out->new_dir));

    if (fixed_n && fixed_ea) {
        u32 n = fixed_n < SAVEDATA_PICK_MAX ? fixed_n : SAVEDATA_PICK_MAX;
        for (u32 i = 0; i < n; i++) {
            char* dst = out->fixed_dirs[out->fixed_count];
            sd_read_guest_str(fixed_ea + i * 48u, dst, CELL_SAVEDATA_DIRNAME_SIZE);
            if (dst[0]) out->fixed_count++;
        }
    }

    /* Choose headless default honoring focusPosition when possible. */
    if (is_save && focus_pos == CELL_SAVEDATA_FOCUSPOS_NEWDATA && out->new_dir[0]) {
        memcpy(out->default_dir, out->new_dir, sizeof(out->default_dir));
    } else if (focus_pos == CELL_SAVEDATA_FOCUSPOS_DIRNAME && out->focus_dir[0]) {
        memcpy(out->default_dir, out->focus_dir, sizeof(out->default_dir));
    } else if (is_save && out->fixed_count == 0 && out->new_dir[0]) {
        memcpy(out->default_dir, out->new_dir, sizeof(out->default_dir));
    } else if (out->fixed_count > 0) {
        u32 idx = (focus_pos == CELL_SAVEDATA_FOCUSPOS_LISTTAIL) ? (out->fixed_count - 1) : 0;
        memcpy(out->default_dir, out->fixed_dirs[idx], sizeof(out->default_dir));
    } else if (out->focus_dir[0]) {
        memcpy(out->default_dir, out->focus_dir, sizeof(out->default_dir));
    } else if (out->new_dir[0]) {
        memcpy(out->default_dir, out->new_dir, sizeof(out->default_dir));
    }

    savedata_log_select_result(who, result, out->fixed_count, out->new_dir[0] != 0, out->default_dir);
    return result;
}

typedef struct SavedataEnumEntry {
    CellSaveDataDirList item;
    s64                 mtime;
} SavedataEnumEntry;

static u32 s_enum_sort_type  = CELL_SAVEDATA_SORTTYPE_MODIFIEDTIME;
static u32 s_enum_sort_order = CELL_SAVEDATA_SORTORDER_DESCENT;

static int sd_enum_cmp(const void* a, const void* b)
{
    const SavedataEnumEntry* ea = (const SavedataEnumEntry*)a;
    const SavedataEnumEntry* eb = (const SavedataEnumEntry*)b;
    int cmp = 0;
    if (s_enum_sort_type == CELL_SAVEDATA_SORTTYPE_MODIFIEDTIME) {
        if (ea->mtime < eb->mtime) cmp = -1;
        else if (ea->mtime > eb->mtime) cmp = 1;
        else cmp = strcmp(ea->item.dirName, eb->item.dirName);
    } else {
        cmp = strcmp(ea->item.dirName, eb->item.dirName);
    }
    return (s_enum_sort_order == CELL_SAVEDATA_SORTORDER_ASCENT) ? cmp : -cmp;
}

static void read_param_sfo_list_param_path(const char* sfo_path,
                                           char out[CELL_SAVEDATA_SYSP_LPARAM_SIZE]);

/* Probe one candidate directory and, when requested, read its metadata. Keeps
 * the 2 KB path scratch out of enumerate_save_dirs_sorted's loop frame. */
static SD_NOINLINE int savedata_collect_entry(const char* root, size_t root_len,
                                              const char* name, size_t name_len,
                                              SavedataEnumEntry* out)
{
    char full[1024], sfo_path[1024];
    const size_t full_len = sd_join_path(full, sizeof(full), root, root_len, name, name_len);
    HOST_STAT_T hst;
    int has_hst = 0;
    if (!savedata_probe_save(full, full_len, &hst, &has_hst, sfo_path))
        return 0;
    if (out) {
        memset(out, 0, sizeof(*out));
        const size_t nlen = name_len < CELL_SAVEDATA_DIRNAME_SIZE - 1
                          ? name_len : CELL_SAVEDATA_DIRNAME_SIZE - 1;
        memcpy(out->item.dirName, name, nlen);
        read_param_sfo_list_param_path(sfo_path, out->item.listParam);
#if defined(_WIN32)
        out->mtime = has_hst ? (s64)hst.st_mtime : 0;
#elif defined(__APPLE__)
        out->mtime = has_hst ? (s64)hst.st_mtimespec.tv_sec : 0;
#else
        out->mtime = has_hst ? (s64)hst.st_mtim.tv_sec : 0;
#endif
    }
    return 1;
}

/* Enumerate valid save directories (containing PARAM.SFO) matching a prefix,
 * populate listParam, and sort by sortType/sortOrder. */
static u32 enumerate_save_dirs_sorted(const char* prefix, CellSaveDataDirList* dirList, u32 max,
                                      u32 sortType, u32 sortOrder)
{
    u32 count = 0;
    const size_t prefix_len = (prefix && prefix[0]) ? strlen(prefix) : 0;

    save_root_init();
    const size_t root_len = strlen(s_save_root);
    SavedataEnumEntry stack_entries[16];
    SavedataEnumEntry* entries = NULL;
    int entries_heap = 0;
    if (dirList && max > 0) {
        if (max <= 16) {
            entries = stack_entries;
        } else {
            entries = (SavedataEnumEntry*)malloc((size_t)max * sizeof(SavedataEnumEntry));
            if (entries) entries_heap = 1;
            else memset(dirList, 0, (size_t)max * sizeof(CellSaveDataDirList));
        }
    }
    u32 kept = 0;

#ifdef _WIN32
    {
        ensure_dirs(s_save_root);
        char search[1024];
        sd_join_path(search, sizeof(search), s_save_root, root_len, "*", 1);

        WIN32_FIND_DATAA fd;
        HANDLE hFind = FindFirstFileA(search, &fd);
        if (hFind == INVALID_HANDLE_VALUE) {
            if (entries_heap) free(entries);
            return 0;
        }

        do {
            if (!(fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY))
                continue;
            if (fd.cFileName[0] == '.')
                continue;
            if (prefix_len && strncmp(fd.cFileName, prefix, prefix_len) != 0)
                continue;
            SavedataEnumEntry* slot = (entries && kept < max) ? &entries[kept] : NULL;
            if (!savedata_collect_entry(s_save_root, root_len, fd.cFileName,
                                        strlen(fd.cFileName), slot))
                continue;
            if (slot) kept++;
            count++;
        } while (FindNextFileA(hFind, &fd));

        FindClose(hFind);
    }
#else
    {
        DIR* dp = opendir(s_save_root);
        if (!dp && errno == ENOENT) {
            ensure_dirs(s_save_root);
            dp = opendir(s_save_root);
        }
        if (!dp) {
            if (entries_heap) free(entries);
            return 0;
        }

        struct dirent* de;
        while ((de = readdir(dp)) != NULL) {
            if (de->d_name[0] == '.')
                continue;
#if defined(DT_DIR) && defined(DT_LNK) && defined(DT_UNKNOWN)
            /* Skip entries that cannot be directories without a stat; unknown
             * and symlinks still take the full probe path. */
            if (de->d_type != DT_DIR && de->d_type != DT_LNK &&
                de->d_type != DT_UNKNOWN)
                continue;
#endif
            if (prefix_len && strncmp(de->d_name, prefix, prefix_len) != 0)
                continue;
            SavedataEnumEntry* slot = (entries && kept < max) ? &entries[kept] : NULL;
            if (!savedata_collect_entry(s_save_root, root_len, de->d_name,
                                        strlen(de->d_name), slot))
                continue;
            if (slot) kept++;
            count++;
        }
        closedir(dp);
    }
#endif

    if (entries) {
        if (kept > 1) {
            s_enum_sort_type  = sortType;
            s_enum_sort_order = sortOrder;
            qsort(entries, kept, sizeof(SavedataEnumEntry), sd_enum_cmp);
        }
        for (u32 i = 0; i < kept; i++)
            dirList[i] = entries[i].item;
        if (entries_heap) free(entries);
    }
    return count;
}

/* Callers pass fixed-size dirent/WIN32_FIND_DATAA name arrays, so comparing
 * sizeof(literal) (including NUL) is exact and compiles to inline compares. */
#define SD_NAME_IS(name, lit) (memcmp((name), (lit), sizeof(lit)) == 0)

/* System metadata belongs to the service, not the guest file list. */
static int savedata_system_file(const char* name)
{
    if (name[0] != 'P') return 0;
    return SD_NAME_IS(name, "PARAM.SFO") || SD_NAME_IS(name, "PARAM.PFD");
}

static u32 savedata_content_type(const char* name)
{
    switch (name[0]) {
    case 'I':
        if (SD_NAME_IS(name, "ICON0.PNG")) return CELL_SAVEDATA_FILETYPE_CONTENT_ICON0;
        if (SD_NAME_IS(name, "ICON1.PAM")) return CELL_SAVEDATA_FILETYPE_CONTENT_ICON1;
        break;
    case 'P':
        if (SD_NAME_IS(name, "PIC1.PNG")) return CELL_SAVEDATA_FILETYPE_CONTENT_PIC1;
        break;
    case 'S':
        if (SD_NAME_IS(name, "SND0.AT3")) return CELL_SAVEDATA_FILETYPE_CONTENT_SND0;
        break;
    default:
        break;
    }
    /* Secure-file metadata is not persisted by this simplified backend yet. */
    return CELL_SAVEDATA_FILETYPE_NORMALFILE;
}

/* Which files were written as SECUREFILE. A real save records them in
 * PARAM.PFD; ours keeps one name per line there, and the file stays hidden
 * from the guest's list (savedata_system_file). Without it every file came
 * back as NORMALFILE, and a title that looks for its secure payload in the
 * stat list (The Simpsons Arcade Game) called its own fresh save corrupt. */
static void pfd_path(const char* save_path, char* out, size_t n)
{
    sd_join_path(out, n, save_path, strlen(save_path), "PARAM.PFD", 9);
}

/* Cached PARAM.PFD loader for enumerate_save_files(): reads PARAM.PFD at most
 * once per directory scan instead of reopening it for every single file. */
typedef struct SavedataPfdCache {
    int    loaded;
    int    has_entries;
    int    heap;
    char*  data;
    size_t len;
} SavedataPfdCache;

static void pfd_cache_init(SavedataPfdCache* c)
{
    c->loaded = 0;
    c->has_entries = 0;
    c->heap = 0;
    c->data = NULL;
    c->len = 0;
}

static void pfd_cache_destroy(SavedataPfdCache* c)
{
    if (c->heap) free(c->data);
}

/* Cold loader: keeps the 4 KB path/stdio scratch out of the per-file probe
 * frame so pfd_cache_has() stays a leaf scan once loaded. */
static SD_NOINLINE SD_COLD void pfd_cache_load(SavedataPfdCache* c, const char* save_path)
{
    c->loaded = 1;
    char path[1024];
    pfd_path(save_path, path, sizeof(path));
    FILE* fp = fopen(path, "rb");
    if (!fp) return;
    char fbuf[512];
    setvbuf(fp, fbuf, _IOFBF, sizeof(fbuf));
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (sz <= 0 || sz > (1 << 20)) { fclose(fp); return; }
    c->data = (char*)malloc((size_t)sz + 1u);
    if (!c->data) { fclose(fp); return; }
    c->heap = 1;
    size_t got = fread(c->data, 1, (size_t)sz, fp);
    fclose(fp);
    if (got == 0) return;
    c->data[got] = '\0';
    /* Split into NUL-terminated lines in place */
    for (size_t i = 0; i < got; i++) {
        if (c->data[i] == '\r' || c->data[i] == '\n') c->data[i] = '\0';
    }
    c->len = got;
    c->has_entries = 1;
}

static int pfd_cache_has(SavedataPfdCache* c, const char* save_path, const char* name)
{
    if (SD_UNLIKELY(!c->loaded)) pfd_cache_load(c, save_path);
    if (!c->has_entries) return 0;
    const size_t name_len = strlen(name);
    size_t pos = 0;
    while (pos < c->len) {
        while (pos < c->len && c->data[pos] == '\0') pos++;
        if (pos >= c->len) break;
        const char* line = c->data + pos;
        size_t llen = strlen(line);
        if (llen == name_len && memcmp(line, name, llen) == 0) return 1;
        pos += llen + 1;
    }
    return 0;
}

static int pfd_has(const char* save_path, const char* name)
{
    SavedataPfdCache c;
    pfd_cache_init(&c);
    int found = pfd_cache_has(&c, save_path, name);
    pfd_cache_destroy(&c);
    return found;
}

static SD_NOINLINE SD_COLD void pfd_add(const char* save_path, const char* name)
{
    if (pfd_has(save_path, name)) return;
    char path[1024];
    pfd_path(save_path, path, sizeof(path));
    FILE* fp = fopen(path, "ab");
    if (fp) {
        char fbuf[512];
        setvbuf(fp, fbuf, _IOFBF, sizeof(fbuf));
        fprintf(fp, "%s\n", name);
        fclose(fp);
    }
}

/* Enumerate files in a save directory. Returns count, fills fileList up to max. */
static SD_NOINLINE u32 enumerate_save_files(const char* save_path,
                                            CellSaveDataFileStat* fileList, u32 max)
{
    u32 count = 0;
    SavedataPfdCache pfd;
    pfd_cache_init(&pfd);

#ifdef _WIN32
    {
        char search[1024];
        sd_join_path(search, sizeof(search), save_path, strlen(save_path), "*", 1);
        WIN32_FIND_DATAA fd;
        HANDLE hFind = FindFirstFileA(search, &fd);
        if (hFind == INVALID_HANDLE_VALUE) {
            pfd_cache_destroy(&pfd);
            return 0;
        }

        do {
            if ((fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) || savedata_system_file(fd.cFileName))
                continue;
            if (count < max && fileList) {
                memset(&fileList[count], 0, sizeof(CellSaveDataFileStat));
                u32 t = savedata_content_type(fd.cFileName);
                if (t == CELL_SAVEDATA_FILETYPE_NORMALFILE &&
                    pfd_cache_has(&pfd, save_path, fd.cFileName))
                    t = CELL_SAVEDATA_FILETYPE_SECUREFILE;
                fileList[count].fileType = t;
                strncpy(fileList[count].fileName, fd.cFileName,
                        CELL_SAVEDATA_FILENAME_SIZE - 1);
                ULARGE_INTEGER sz;
                sz.HighPart = fd.nFileSizeHigh;
                sz.LowPart  = fd.nFileSizeLow;
                fileList[count].st_size = (u64)sz.QuadPart;
            }
            count++;
        } while (FindNextFileA(hFind, &fd));

        FindClose(hFind);
    }
#else
    {
        DIR* dp = opendir(save_path);
        if (!dp) {
            pfd_cache_destroy(&pfd);
            return 0;
        }

        const size_t base_len = strlen(save_path);
        struct dirent* de;
        while ((de = readdir(dp)) != NULL) {
            if (de->d_name[0] == '.' || savedata_system_file(de->d_name))
                continue;
#ifdef DT_DIR
            if (de->d_type == DT_DIR)
                continue;
            if ((count >= max || !fileList) && de->d_type == DT_REG) {
                count++;
                continue;
            }
#endif
            char full[1024];
            sd_join_path(full, sizeof(full), save_path, base_len,
                         de->d_name, strlen(de->d_name));
            HOST_STAT_T st;
            if (HOST_STAT(full, &st) != 0)
                continue;
            if (S_ISDIR(st.st_mode))
                continue;
            if (count < max && fileList) {
                memset(&fileList[count], 0, sizeof(CellSaveDataFileStat));
                u32 t = savedata_content_type(de->d_name);
                if (t == CELL_SAVEDATA_FILETYPE_NORMALFILE &&
                    pfd_cache_has(&pfd, save_path, de->d_name))
                    t = CELL_SAVEDATA_FILETYPE_SECUREFILE;
                fileList[count].fileType = t;
                strncpy(fileList[count].fileName, de->d_name,
                        CELL_SAVEDATA_FILENAME_SIZE - 1);
                fileList[count].st_size = (u64)st.st_size;
#if defined(__APPLE__)
/* Darwin names the sub-second stat fields st_*timespec, not glibc's st_*tim. */
                fileList[count].st_atime = (s64)st.st_atimespec.tv_sec;
                fileList[count].st_mtime = (s64)st.st_mtimespec.tv_sec;
                fileList[count].st_ctime = (s64)st.st_ctimespec.tv_sec;
#else
                fileList[count].st_atime = (s64)st.st_atim.tv_sec;
                fileList[count].st_mtime = (s64)st.st_mtim.tv_sec;
                fileList[count].st_ctime = (s64)st.st_ctim.tv_sec;
#endif
            }
            count++;
        }
        closedir(dp);
    }
#endif

    pfd_cache_destroy(&pfd);
    return count;
}

/* Execute file callback: read/write/delete files in the save directory */
static SD_NOINLINE s32 process_file_op(const char* save_path, CellSaveDataFileSet* set)
{
    if (!set) return CELL_SAVEDATA_ERROR_PARAM;
    const char* name = set->fileName;
    switch (set->fileType) {
    case CELL_SAVEDATA_FILETYPE_CONTENT_ICON0: name = "ICON0.PNG"; break;
    case CELL_SAVEDATA_FILETYPE_CONTENT_ICON1: name = "ICON1.PAM"; break;
    case CELL_SAVEDATA_FILETYPE_CONTENT_PIC1: name = "PIC1.PNG"; break;
    case CELL_SAVEDATA_FILETYPE_CONTENT_SND0: name = "SND0.AT3"; break;
    case CELL_SAVEDATA_FILETYPE_SECUREFILE:
    case CELL_SAVEDATA_FILETYPE_NORMALFILE: break;
    default: return CELL_SAVEDATA_ERROR_PARAM;
    }
    if (!name) return CELL_SAVEDATA_ERROR_PARAM;
    size_t name_len = 0;
    while (name_len < CELL_SAVEDATA_FILENAME_SIZE && name[name_len]) {
        char c = name[name_len];
        if (c == '/' || c == '\\') return CELL_SAVEDATA_ERROR_PARAM;
        name_len++;
    }
    if (!name_len || name_len == CELL_SAVEDATA_FILENAME_SIZE) return CELL_SAVEDATA_ERROR_PARAM;
    if ((name_len == 1 && name[0] == '.') ||
        (name_len == 2 && name[0] == '.' && name[1] == '.'))
        return CELL_SAVEDATA_ERROR_PARAM;
    if (set->fileOperation != CELL_SAVEDATA_FILEOP_DELETE && !set->fileBuf &&
        (set->fileSize || set->fileBufSize))   /* inFamous writes ICON0 with buf NULL, size 0: an empty
                                               * request, not an error -- failing it aborted every
                                               * autosave before STATE was written (2026-10-06) */
        return CELL_SAVEDATA_ERROR_PARAM;
    char file_path[1024];
    sd_join_path(file_path, sizeof(file_path), save_path, strlen(save_path),
                 name, name_len);

    switch (set->fileOperation) {
    case CELL_SAVEDATA_FILEOP_READ: {
        FILE* fp = fopen(file_path, "rb");
        if (!fp) {
            savedata_log_file_open_fail("read", file_path);
            return CELL_SAVEDATA_ERROR_ACCESS_ERROR;
        }
        /* One direct read/write: avoid stdio's buffer allocation and copy. */
        setvbuf(fp, NULL, _IONBF, 0);
        if (set->fileOffset > 0) {
#ifdef _MSC_VER
            _fseeki64(fp, (long long)set->fileOffset, SEEK_SET);
#else
            fseeko(fp, (off_t)set->fileOffset, SEEK_SET);
#endif
        }
        size_t read_size = (size_t)set->fileSize;
        if (read_size > set->fileBufSize) read_size = set->fileBufSize;
        size_t got = read_size ? fread(set->fileBuf, 1, read_size, fp) : 0;
        int failed = ferror(fp);
        if (fclose(fp) != 0) failed = 1;
        return failed ? CELL_SAVEDATA_ERROR_ACCESS_ERROR : (s32)got;
    }

    case CELL_SAVEDATA_FILEOP_WRITE:
    case CELL_SAVEDATA_FILEOP_WRITE_NOTRUNC: {
        const int truncate_new = (set->fileOperation == CELL_SAVEDATA_FILEOP_WRITE &&
                                  set->fileOffset == 0);
        const char* mode = truncate_new ? "wb" : "r+b";
        FILE* fp = fopen(file_path, mode);
        if (!fp && !truncate_new) {
            fp = fopen(file_path, "wb");
        }
        if (!fp && errno == ENOENT) {
            ensure_dirs(save_path);
            fp = fopen(file_path, mode);
            if (!fp && !truncate_new) fp = fopen(file_path, "wb");
        }
        if (!fp) {
            savedata_log_file_open_fail("write", file_path);
            return CELL_SAVEDATA_ERROR_ACCESS_ERROR;
        }
        setvbuf(fp, NULL, _IONBF, 0);
        if (set->fileOffset > 0) {
#ifdef _MSC_VER
            _fseeki64(fp, (long long)set->fileOffset, SEEK_SET);
#else
            fseeko(fp, (off_t)set->fileOffset, SEEK_SET);
#endif
        }
        size_t write_size = (size_t)set->fileSize;
        if (write_size > set->fileBufSize) write_size = set->fileBufSize;
        size_t wrote = write_size ? fwrite(set->fileBuf, 1, write_size, fp) : 0;
        int failed = wrote != write_size;
        if (fclose(fp) != 0) failed = 1;
        if (!failed && set->fileType == CELL_SAVEDATA_FILETYPE_SECUREFILE)
            pfd_add(save_path, name);
        return failed ? CELL_SAVEDATA_ERROR_ACCESS_ERROR : (s32)wrote;
    }

    case CELL_SAVEDATA_FILEOP_DELETE:
        remove(file_path);
        return 0;

    default:
        return 0;
    }
}

/* Write an escaped single-line string value into simplified PARAM.SFO. */
static void sfo_write_escaped(FILE* fp, const char* key, const char* val, size_t max_len)
{
    fputs(key, fp);
    fputc('=', fp);
    if (val) {
        const char* run = val;
        size_t i = 0;
        for (; i < max_len && val[i]; i++) {
            unsigned char c = (unsigned char)val[i];
            if (c == '\\' || c == '\n' || c == '\r') {
                size_t run_len = (size_t)((val + i) - run);
                if (run_len) fwrite(run, 1, run_len, fp);
                if (c == '\\')      fwrite("\\\\", 1, 2, fp);
                else if (c == '\n') fwrite("\\n", 1, 2, fp);
                else                fwrite("\\r", 1, 2, fp);
                run = val + i + 1;
            }
        }
        size_t run_len = (size_t)((val + i) - run);
        if (run_len) fwrite(run, 1, run_len, fp);
    }
    fputc('\n', fp);
}

static void sfo_read_unescaped(const char* src, size_t src_len, char* dst, size_t dst_cap)
{
    if (!dst_cap) return;
    size_t i = 0, o = 0;
    while (i < src_len && o + 1 < dst_cap) {
        const char* bs = (const char*)memchr(src + i, '\\', src_len - i);
        size_t run_end = bs ? (size_t)(bs - src) : src_len;
        size_t run_len = run_end - i;
        size_t room = dst_cap - 1 - o;
        if (run_len > room) {
            memcpy(dst + o, src + i, room);
            o += room;
            break;
        }
        if (run_len) {
            memcpy(dst + o, src + i, run_len);
            o += run_len;
            i = run_end;
        }
        if (!bs || o + 1 >= dst_cap) break;
        if (i + 1 < src_len) {
            char nx = src[i + 1];
            if (nx == 'n')       { dst[o++] = '\n'; i += 2; continue; }
            else if (nx == 'r')  { dst[o++] = '\r'; i += 2; continue; }
            else if (nx == '\\') { dst[o++] = '\\'; i += 2; continue; }
        }
        dst[o++] = '\\';
        i++;
    }
    dst[o] = '\0';
}

/* Write a simplified PARAM.SFO with the save's title/subtitle/detail */
static void write_param_sfo(const char* save_path, const CellSaveDataSystemFileParam* param)
{
    if (!param) return;

    char sfo_path[1024];
    sd_join_path(sfo_path, sizeof(sfo_path), save_path, strlen(save_path), "PARAM.SFO", 9);

    FILE* fp = fopen(sfo_path, "wb");
    if (!fp) return;
    char fbuf[512];
    setvbuf(fp, fbuf, _IOFBF, sizeof(fbuf));

    /* Write a simplified text-based PARAM.SFO for easy debugging.
       Games don't read this directly - our stat callback fills it from here. */
    sfo_write_escaped(fp, "TITLE", param->title, CELL_SAVEDATA_SYSP_TITLE_SIZE);
    sfo_write_escaped(fp, "SUB_TITLE", param->subTitle, CELL_SAVEDATA_SYSP_SUBTITLE_SIZE);
    sfo_write_escaped(fp, "DETAIL", param->detail, CELL_SAVEDATA_SYSP_DETAIL_SIZE);
    fprintf(fp, "ATTRIBUTE=%u\n", param->attribute);
    sfo_write_escaped(fp, "LIST_PARAM", param->listParam, CELL_SAVEDATA_SYSP_LPARAM_SIZE);
    fclose(fp);
}

/* A valid simplified PARAM.SFO is well under 4 KB even when every field needs
 * escaping, so the common read path is one fread + an in-memory line scan.
 * Larger or unreadable files fall back to the streaming line reader. */
static int sfo_read_small(const char* path, char* buf, size_t cap, size_t* out_len)
{
    FILE* fp = fopen(path, "rb");
    if (!fp) return 0;
    char fbuf[512];
    setvbuf(fp, fbuf, _IOFBF, sizeof(fbuf));
    size_t got = fread(buf, 1, cap - 1, fp);
    int ok = !ferror(fp);
    if (ok && got == cap - 1) {
        int ch = fgetc(fp);
        if (ch != EOF || ferror(fp)) ok = 0;
    }
    fclose(fp);
    if (!ok) return -1;
    *out_len = got;
    return 1;
}

static const char* sfo_next_line(const char* p, const char* end, size_t* out_len)
{
    const char* q = p;
    const char* nul = NULL;
    while (q < end && *q != '\n') {
        if (*q == '\0' && !nul) nul = q;
        q++;
    }
    const char* le = nul ? nul : q;
    size_t len = (size_t)(le - p);
    while (len > 0 && p[len - 1] == '\r') len--;
    *out_len = len;
    return q < end ? q + 1 : end;
}

static void sfo_parse_param_line(const char* line, size_t len,
                                 CellSaveDataSystemFileParam* param)
{
    if (!len) return;
    switch (line[0]) {
    case 'T':
        if (len >= 6 && memcmp(line, "TITLE=", 6) == 0)
            sfo_read_unescaped(line + 6, len - 6, param->title, CELL_SAVEDATA_SYSP_TITLE_SIZE);
        break;
    case 'S':
        if (len >= 10 && memcmp(line, "SUB_TITLE=", 10) == 0)
            sfo_read_unescaped(line + 10, len - 10, param->subTitle, CELL_SAVEDATA_SYSP_SUBTITLE_SIZE);
        break;
    case 'D':
        if (len >= 7 && memcmp(line, "DETAIL=", 7) == 0)
            sfo_read_unescaped(line + 7, len - 7, param->detail, CELL_SAVEDATA_SYSP_DETAIL_SIZE);
        break;
    case 'A':
        if (len >= 10 && memcmp(line, "ATTRIBUTE=", 10) == 0)
            param->attribute = (u32)atoi(line + 10);
        break;
    case 'L':
        if (len >= 11 && memcmp(line, "LIST_PARAM=", 11) == 0) {
            char tmp[CELL_SAVEDATA_SYSP_LPARAM_SIZE + 1] = {0};
            sfo_read_unescaped(line + 11, len - 11, tmp, sizeof(tmp));
            memcpy(param->listParam, tmp, CELL_SAVEDATA_SYSP_LPARAM_SIZE);
        }
        break;
    default:
        break;
    }
}

static void sfo_parse_list_line(const char* line, size_t len,
                                char out[CELL_SAVEDATA_SYSP_LPARAM_SIZE])
{
    if (len < 11 || line[0] != 'L' || memcmp(line, "LIST_PARAM=", 11) != 0) return;
    char tmp[CELL_SAVEDATA_SYSP_LPARAM_SIZE + 1] = {0};
    sfo_read_unescaped(line + 11, len - 11, tmp, sizeof(tmp));
    memcpy(out, tmp, CELL_SAVEDATA_SYSP_LPARAM_SIZE);
}

/* Cold streaming fallback for unusually large/multi-buffer PARAM.SFO files;
 * kept out of line so the common one-fread path pays no 8 KB stack frame. */
static SD_NOINLINE SD_COLD void read_param_sfo_raw_stream(const char* sfo_path,
                                                           CellSaveDataSystemFileParam* param)
{
    FILE* fp = fopen(sfo_path, "rb");
    if (!fp) return;
    char fbuf[512];
    setvbuf(fp, fbuf, _IOFBF, sizeof(fbuf));

    char line[4096];
    while (fgets(line, sizeof(line), fp)) {
        /* Remove trailing newline */
        size_t len = strlen(line);
        while (len > 0 && (line[len-1] == '\n' || line[len-1] == '\r'))
            line[--len] = '\0';
        sfo_parse_param_line(line, len, param);
    }
    fclose(fp);
}

/* Read simplified PARAM.SFO into an already zeroed destination. 3072 bytes
 * covers the worst-case escaped form (max ~2635 bytes) while keeping this hot
 * path below the 4 KB stack-probe threshold. */
static SD_NOINLINE void read_param_sfo_raw_path(const char* sfo_path,
                                                CellSaveDataSystemFileParam* param)
{
    char small[3072];
    size_t slen = 0;
    const int sr = sfo_read_small(sfo_path, small, sizeof(small), &slen);
    if (sr == 0) return;
    if (sr == 1) {
        const char* p = small;
        const char* end = small + slen;
        while (p < end) {
            size_t len = 0;
            const char* next = sfo_next_line(p, end, &len);
            if (len) sfo_parse_param_line(p, len, param);
            p = next;
        }
        return;
    }
    read_param_sfo_raw_stream(sfo_path, param);
}

#ifdef _WIN32
/* Read simplified PARAM.SFO (only the native overlay paths need all fields). */
static void read_param_sfo(const char* save_path, CellSaveDataSystemFileParam* param)
{
    if (!param) return;
    memset(param, 0, sizeof(CellSaveDataSystemFileParam));
    char sfo_path[1024];
    sd_join_path(sfo_path, sizeof(sfo_path), save_path, strlen(save_path), "PARAM.SFO", 9);
    read_param_sfo_raw_path(sfo_path, param);
}
#endif

/* Directory enumeration only needs LIST_PARAM from each PARAM.SFO. */
static SD_NOINLINE SD_COLD void read_param_sfo_list_stream(const char* sfo_path,
                                                            char out[CELL_SAVEDATA_SYSP_LPARAM_SIZE])
{
    FILE* fp = fopen(sfo_path, "rb");
    if (!fp) return;
    char fbuf[512];
    setvbuf(fp, fbuf, _IOFBF, sizeof(fbuf));

    char line[4096];
    while (fgets(line, sizeof(line), fp)) {
        if (line[0] != 'L') continue;
        size_t len = strlen(line);
        while (len > 0 && (line[len-1] == '\n' || line[len-1] == '\r'))
            line[--len] = '\0';
        sfo_parse_list_line(line, len, out);
    }
    fclose(fp);
}

static SD_NOINLINE void read_param_sfo_list_param_path(const char* sfo_path,
                                                       char out[CELL_SAVEDATA_SYSP_LPARAM_SIZE])
{
    memset(out, 0, CELL_SAVEDATA_SYSP_LPARAM_SIZE);

    char small[3072];   /* matches read_param_sfo_raw_path: covers every valid SFO */
    size_t slen = 0;
    const int sr = sfo_read_small(sfo_path, small, sizeof(small), &slen);
    if (sr == 0) return;
    if (sr == 1) {
        const char* p = small;
        const char* end = small + slen;
        while (p < end) {
            size_t len = 0;
            const char* next = sfo_next_line(p, end, &len);
            if (len >= 11 && p[0] == 'L') sfo_parse_list_line(p, len, out);
            p = next;
        }
        return;
    }
    read_param_sfo_list_stream(sfo_path, out);
}

/* Probe save_path and, if it is an existing save, fill getParam from its
 * PARAM.SFO. Keeping the 1 KB sfo path scratch here keeps savedata_execute
 * comfortably under the Windows 4 KB stack-probe threshold. */
static SD_NOINLINE int savedata_probe_save_exec(const char* save_path, size_t save_path_len,
                                                HOST_STAT_T* out_dir_st, int* out_has_dir_st,
                                                CellSaveDataSystemFileParam* out_param)
{
    char sfo_path[1024];
    if (!savedata_probe_save(save_path, save_path_len, out_dir_st, out_has_dir_st, sfo_path))
        return 0;
    if (out_param) read_param_sfo_raw_path(sfo_path, out_param);
    return 1;
}


/* Save and load run headlessly: no host OS prompts. The configured save
 * directory is the only destination, and controller input stays entirely
 * inside the title's own menus. */

/* Core save/load implementation shared by List/Fixed/Auto variants */
static s32 savedata_execute(const char* dirName, int is_save,
                             CellSaveDataSetBuf* setBuf,
                             CellSaveDataStatCallback funcStat,
                             CellSaveDataFileCallback funcFile,
                             void* userdata)
{
    if (!dirName || !funcStat)
        return CELL_SAVEDATA_ERROR_PARAM;

    char save_path[1024];
    const size_t save_path_len = build_save_path(save_path, sizeof(save_path), dirName);

    CellSaveDataStatGet statGet;
    memset(&statGet, 0, sizeof(statGet));
    /* Single stat on save_path reused for both existence and timestamps; the
     * helper also reads PARAM.SFO into the zeroed statGet on an existing save. */
    HOST_STAT_T hst;
    int has_hst = 0;
    int is_new = !savedata_probe_save_exec(save_path, save_path_len, &hst, &has_hst,
                                           &statGet.getParam);

    savedata_log_exec_begin(is_save, dirName, is_new);

    /* If loading and directory doesn't exist, it's not an error -
       the stat callback will see isNewData=1 and can handle it */

    /* Prepare stat get */
    /* setBuf is a GUEST address, not a host pointer. Dereferencing it faulted
     * the moment the title autosaved: cellSaveDataAutoSave2 -> savedata_execute
     * read setBuf->fileListMax off a guest stack address and took an access
     * violation (0xD00DCF84 = r1+0x90). Read it out of guest memory, the way
     * the dirListMax read below already does. fileListMax is at +4. */
    u32 file_list_max = setBuf ? vm_read32((u32)(uintptr_t)setBuf + 4) : 64;
    if (file_list_max > CELL_SAVEDATA_LISTITEM_MAX) return CELL_SAVEDATA_ERROR_PARAM;
    CellSaveDataFileStat* fileList = NULL;
    u32 fileNum = 0;

    if (!is_new && file_list_max > 0) {
        /* Heap-backed so savedata_execute stays under the 4 KB stack-probe
         * threshold on Windows; enumeration already dominates this path. */
        fileList = (CellSaveDataFileStat*)malloc((size_t)file_list_max * sizeof(CellSaveDataFileStat));
        if (!fileList) return CELL_SAVEDATA_ERROR_INTERNAL;
        fileNum = enumerate_save_files(save_path, fileList, file_list_max);
    }

    statGet.hddFreeSizeKB = 1024 * 1024; /* report 1GB free */
    statGet.isNewData = is_new ? 1 : 0;
    strncpy(statGet.dir.dirName, dirName, CELL_SAVEDATA_DIRNAME_SIZE - 1);

    if (!is_new) {
        if (has_hst) {
#ifdef _WIN32
            statGet.dir.st_atime = (s64)hst.st_atime;
            statGet.dir.st_mtime = (s64)hst.st_mtime;
            statGet.dir.st_ctime = (s64)hst.st_ctime;
#elif defined(__APPLE__)
/* Darwin names the sub-second stat fields st_*timespec, not glibc's st_*tim. */
            statGet.dir.st_atime = (s64)hst.st_atimespec.tv_sec;
            statGet.dir.st_mtime = (s64)hst.st_mtimespec.tv_sec;
            statGet.dir.st_ctime = (s64)hst.st_ctimespec.tv_sec;
#else
            statGet.dir.st_atime = (s64)hst.st_atim.tv_sec;
            statGet.dir.st_mtime = (s64)hst.st_mtim.tv_sec;
            statGet.dir.st_ctime = (s64)hst.st_ctim.tv_sec;
#endif
        }
    }

    statGet.fileNum = fileNum;
    statGet.fileListNum = fileNum < file_list_max ? fileNum : file_list_max;
    statGet.fileList = fileList;
    statGet.bind = 0;
    {
        u64 total_bytes = 0;
        for (u32 i = 0; i < statGet.fileListNum; i++)
            total_bytes += fileList[i].st_size;
        statGet.sizeKB = !is_new ? (s32)((total_bytes + 1023u) / 1024u) : 0;
        if (!is_new && statGet.sizeKB == 0 && fileNum > 0) statGet.sizeKB = 1;
        statGet.sysSizeKB = !is_new ? 32 : 0;
    }

    /* Call stat callback */
    CellSaveDataStatSet statSet;   /* filled by dispatch on every non-error return */

    /* Same guest-OPD-as-host-pointer bug as funcFile below: this jumped into
     * guest memory as host code -- ACCESS VIOLATION: execute at host 0x34C250
     * -- the moment Tokyo Jungle autosaved. Route it through the marshalling
     * dispatcher, which builds StatGet/StatSet in guest memory. */
    u32 callback_userdata = (u32)(uintptr_t)userdata;
    s32 cb_result = dispatch_func_stat_full((uint32_t)(uintptr_t)funcStat, is_new,
                         dirName, &callback_userdata, &statGet, &statSet);

    if (cb_result < 0) {
        savedata_log_stat_error(cb_result);
        if (fileList) free(fileList);
        if (cb_result == CELL_SAVEDATA_CBRESULT_ERR_NODATA)
            return CELL_SAVEDATA_ERROR_NODATA;
        return CELL_SAVEDATA_ERROR_CBRESULT;
    }

    /* Write PARAM.SFO when saving: always ensure PARAM.SFO exists for new saves
     * even if funcStat left setParam NULL so future loads recognize the save. */
    if (is_save) {
        /* Reuse the already-dead StatGet param buffer instead of a second
         * 1552-byte stack copy on the save path. */
        if (statSet.setParam) {
            ensure_dirs(save_path);
            memcpy(&statGet.getParam, statSet.setParam, sizeof(statGet.getParam));
            statGet.getParam.attribute = ps3_bswap32(statGet.getParam.attribute);
            write_param_sfo(save_path, &statGet.getParam);
        } else if (is_new) {
            ensure_dirs(save_path);
            memset(&statGet.getParam, 0, sizeof(statGet.getParam));
            strncpy(statGet.getParam.title, dirName, CELL_SAVEDATA_SYSP_TITLE_SIZE - 1);
            write_param_sfo(save_path, &statGet.getParam);
        }
    }

    /* Each NEXT callback requests one operation. LAST ends the sequence;
     * its zero-initialized FileSet is not an implicit read request. */
    if (funcFile && cb_result == CELL_SAVEDATA_CBRESULT_OK_NEXT) {
        u32 exc_size = 0;
        while (1) {
            CellSaveDataFileSet fileSet;
            cb_result = dispatch_func_file((u32)(uintptr_t)funcFile,
                                           &callback_userdata, exc_size, &fileSet);
            if (cb_result != CELL_SAVEDATA_CBRESULT_OK_NEXT) break;
            s32 exc = process_file_op(save_path, &fileSet);
            savedata_log_file_op(&fileSet, exc);
            if (exc < 0) { if (fileList) free(fileList); return exc; }
            exc_size = (u32)exc;
        }
    }

    if (fileList) free(fileList);

    if (cb_result < 0) {
        if (cb_result == CELL_SAVEDATA_CBRESULT_ERR_NODATA)
            return CELL_SAVEDATA_ERROR_NODATA;
        return CELL_SAVEDATA_ERROR_CBRESULT;
    }

    savedata_log_exec_complete(is_save, dirName);
    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * API implementations
 * -----------------------------------------------------------------------*/

#ifdef _WIN32
/* Windows-only native picker staging: kept out of line so the headless
 * ListSave/ListLoad path never reserves ~24 KB of stack buffers. Returns
 * 0 = fall through to default selection, 1 = picked, -1 = cancelled. */
static SD_NOINLINE int savedata_overlay_pick(int is_save, const SavedataSelectOut* sel,
                                             const CellSaveDataDirList* dirList, u32 dirCount,
                                             char out_dir[CELL_SAVEDATA_DIRNAME_SIZE])
{
    if (!savedata_overlay_enabled() || !uiov_dialog_available()) return 0;
    char dirs[SAVEDATA_PICK_MAX + 1][CELL_SAVEDATA_DIRNAME_SIZE];
    char titles_buf[SAVEDATA_PICK_MAX + 1][128];
    char subs_buf[SAVEDATA_PICK_MAX + 1][128];
    char dates_buf[SAVEDATA_PICK_MAX + 1][64];
    const char* titles[SAVEDATA_PICK_MAX + 1];
    const char* subs[SAVEDATA_PICK_MAX + 1];
    const char* dates[SAVEDATA_PICK_MAX + 1];
    int count = 0;
    int default_idx = 0;

    if (is_save && sel->new_dir[0]) {
        strncpy(dirs[count], sel->new_dir, CELL_SAVEDATA_DIRNAME_SIZE - 1);
        dirs[count][CELL_SAVEDATA_DIRNAME_SIZE - 1] = '\0';
        snprintf(titles_buf[count], sizeof(titles_buf[count]), "+ Create New Save");
        snprintf(subs_buf[count], sizeof(subs_buf[count]), "%s", sel->new_dir);
        dates_buf[count][0] = '\0';
        titles[count] = titles_buf[count];
        subs[count]   = subs_buf[count];
        dates[count]  = dates_buf[count];
        count++;
    }

    const u32 n_fixed = sel->fixed_count;
    const u32 n_src = n_fixed > 0 ? n_fixed : (dirCount < SAVEDATA_PICK_MAX ? dirCount : SAVEDATA_PICK_MAX);
    for (u32 i = 0; i < n_src && count < SAVEDATA_PICK_MAX; i++) {
        const char* dn = n_fixed > 0 ? sel->fixed_dirs[i] : dirList[i].dirName;
        if (!dn || !dn[0]) continue;
        /* Skip duplicates (e.g. if new_dir already matches a fixed entry) */
        int dup = 0;
        for (int j = 0; j < count; j++) {
            if (strcmp(dirs[j], dn) == 0) { dup = 1; break; }
        }
        if (dup) continue;
        strncpy(dirs[count], dn, CELL_SAVEDATA_DIRNAME_SIZE - 1);
        dirs[count][CELL_SAVEDATA_DIRNAME_SIZE - 1] = '\0';

        char full[1024];
        build_save_path(full, sizeof(full), dn);
        CellSaveDataSystemFileParam p;
        read_param_sfo(full, &p);
        snprintf(titles_buf[count], sizeof(titles_buf[count]), "%s",
                 p.subTitle[0] ? p.subTitle : (p.title[0] ? p.title : dn));
        snprintf(subs_buf[count], sizeof(subs_buf[count]), "%s",
                 p.title[0] ? p.title : dn);
        HOST_STAT_T st;
        dates_buf[count][0] = '\0';
        if (HOST_STAT(full, &st) == 0) {
            time_t mt = (time_t)st.st_mtime;
            struct tm* tmv = localtime(&mt);
            if (tmv) strftime(dates_buf[count], sizeof(dates_buf[count]), "%Y-%m-%d %H:%M", tmv);
        }
        titles[count] = titles_buf[count];
        subs[count]   = subs_buf[count];
        dates[count]  = dates_buf[count];
        if (sel->default_dir[0] && strcmp(dn, sel->default_dir) == 0)
            default_idx = count;
        count++;
    }

    if (count <= 0) return 0;
    int chosen = uiov_savedata_pick(is_save, titles, subs, dates, count, default_idx);
    if (chosen < 0 || chosen >= count) {
        printf("[cellSaveData] in-game %s picker cancelled\n", is_save ? "save" : "load");
        return -1;
    }
    strncpy(out_dir, dirs[chosen], CELL_SAVEDATA_DIRNAME_SIZE - 1);
    out_dir[CELL_SAVEDATA_DIRNAME_SIZE - 1] = '\0';
    printf("[cellSaveData] in-game %s picker chose '%s'\n", is_save ? "save" : "load", out_dir);
    return 1;
}
#endif

/* Helper: optionally show the controller-friendly in-game slot picker when
 * MSGDIALOG_NATIVE=1 and the D3D12 overlay is presenting frames. Returns 1 if
 * a directory was chosen (copied into out_dir), or 0 if the player cancelled. */
static int savedata_pick_slot(int is_save, const SavedataSelectOut* sel,
                              const CellSaveDataDirList* dirList, u32 dirCount,
                              char out_dir[CELL_SAVEDATA_DIRNAME_SIZE])
{
    out_dir[0] = '\0';
#ifdef _WIN32
    {
        int ov = savedata_overlay_pick(is_save, sel, dirList, dirCount, out_dir);
        if (ov != 0) return ov > 0 ? 1 : 0;
    }
#else
    (void)is_save; (void)dirList; (void)dirCount;
#endif
    if (sel->default_dir[0]) {
        strncpy(out_dir, sel->default_dir, CELL_SAVEDATA_DIRNAME_SIZE - 1);
        out_dir[CELL_SAVEDATA_DIRNAME_SIZE - 1] = '\0';
        return 1;
    }
    if (dirCount > 0 && dirList && dirList[0].dirName[0]) {
        strncpy(out_dir, dirList[0].dirName, CELL_SAVEDATA_DIRNAME_SIZE - 1);
        out_dir[CELL_SAVEDATA_DIRNAME_SIZE - 1] = '\0';
        return 1;
    }
    return 0;
}

#ifdef _WIN32
static SD_NOINLINE void savedata_notify_toast_impl(const char* verb, const char* dirName)
{
    char full[1024];
    build_save_path(full, sizeof(full), dirName);
    CellSaveDataSystemFileParam p;
    read_param_sfo(full, &p);
    char msg[192];
    if (p.subTitle[0])
        snprintf(msg, sizeof(msg), "%s: %s", verb, p.subTitle);
    else if (p.title[0])
        snprintf(msg, sizeof(msg), "%s: %s", verb, p.title);
    else
        snprintf(msg, sizeof(msg), "%s", verb);
    uiov_toast(msg, 3000);
}
#endif

static void savedata_notify_toast(const char* verb, const char* dirName)
{
#ifdef _WIN32
    if (!savedata_overlay_enabled()) return;
    savedata_notify_toast_impl(verb, dirName);
#else
    (void)verb; (void)dirName;
#endif
}

static s32 savedata_list_select_execute(int is_save, u32 version,
                                        CellSaveDataSetList* setList,
                                        CellSaveDataSetBuf* setBuf,
                                        CellSaveDataListCallback funcList,
                                        CellSaveDataStatCallback funcStat,
                                        CellSaveDataFileCallback funcFile,
                                        void* userdata)
{
    savedata_log_api(is_save ? "ListSave2" : "ListLoad2", version);

    if (!setList || !setBuf || !funcList || !funcStat)
        return CELL_SAVEDATA_ERROR_PARAM;

    /* CellSaveDataSetList is { u32 sortType; u32 sortOrder; char* dirNamePrefix; }
     * and CellSaveDataSetBuf starts with u32 dirListMax -- guest layout. */
    u32 dir_max = vm_read32((u32)(uintptr_t)setBuf + 0);
    if (dir_max == 0) dir_max = CELL_SAVEDATA_DIRLIST_MAX;
    CellSaveDataDirList stack_dirs[8];
    CellSaveDataDirList* dirList;
    int dir_list_heap = 0;
    if (dir_max <= 8) {
        dirList = stack_dirs;
    } else {
        dirList = (CellSaveDataDirList*)malloc((size_t)dir_max * sizeof(CellSaveDataDirList));
        if (!dirList) return CELL_SAVEDATA_ERROR_INTERNAL;
        dir_list_heap = 1;
    }

    u32 sortType  = vm_read32((u32)(uintptr_t)setList + 0);
    u32 sortOrder = vm_read32((u32)(uintptr_t)setList + 4);
    const char* prefix = savedata_host_str((const char*)(uintptr_t)vm_read32((u32)(uintptr_t)setList + 8));
    u32 dirCount = enumerate_save_dirs_sorted(prefix ? prefix : "", dirList, dir_max, sortType, sortOrder);
    u32 listedCount = dirCount < dir_max ? dirCount : dir_max;

    u32 cb_userdata = (u32)(uintptr_t)userdata;
    SavedataSelectOut sel;
    s32 cb_res = dispatch_func_select((uint32_t)(uintptr_t)funcList, dirList,
                                      dirCount, listedCount, (uint32_t)(uintptr_t)setBuf, is_save,
                                      &cb_userdata, "funcList", &sel);

    if (cb_res == CELL_SAVEDATA_CBRESULT_OK_LAST ||
        cb_res == CELL_SAVEDATA_CBRESULT_OK_LAST_NOCONFIRM) {
        if (dir_list_heap) free(dirList);
        return CELL_OK;
    }
    if (cb_res < 0) {
        if (dir_list_heap) free(dirList);
        return CELL_SAVEDATA_ERROR_CBRESULT;
    }

    char selectedDir[CELL_SAVEDATA_DIRNAME_SIZE];
    if (!savedata_pick_slot(is_save, &sel, dirList, listedCount, selectedDir)) {
        if (dir_list_heap) free(dirList);
        return CELL_SAVEDATA_RET_CANCEL;
    }

    s32 result = savedata_execute(selectedDir, is_save, setBuf, funcStat, funcFile,
                                  (void*)(uintptr_t)cb_userdata);
    if (dir_list_heap) free(dirList);
    if (!is_save && result == CELL_SAVEDATA_ERROR_NODATA)
        return CELL_SAVEDATA_RET_CANCEL;
    if (result == CELL_OK) {
        if (!is_save && g_savedata_post_load_fn) g_savedata_post_load_fn();
        savedata_notify_toast(is_save ? "Game Saved" : "Game Loaded", selectedDir);
    }
    return result;
}

s32 cellSaveDataListSave2(u32 version, CellSaveDataSetList* setList,
                           CellSaveDataSetBuf* setBuf,
                           CellSaveDataListCallback funcList,
                           CellSaveDataStatCallback funcStat,
                           CellSaveDataFileCallback funcFile,
                           u32 container, void* userdata)
{
    (void)container;
    return savedata_list_select_execute(1, version, setList, setBuf, funcList,
                                        funcStat, funcFile, userdata);
}

s32 cellSaveDataListLoad2(u32 version, CellSaveDataSetList* setList,
                           CellSaveDataSetBuf* setBuf,
                           CellSaveDataListCallback funcList,
                           CellSaveDataStatCallback funcStat,
                           CellSaveDataFileCallback funcFile,
                           u32 container, void* userdata)
{
    (void)container;
    return savedata_list_select_execute(0, version, setList, setBuf, funcList,
                                        funcStat, funcFile, userdata);
}

/* Fixed callbacks have CellSaveDataFixedSet, not CellSaveDataListSet.
 * Marshal the PS3 layouts (32-bit pointers, big endian) and enter the guest
 * through its OPD bridge. Layout reference: RPCS3 cellSaveData.h. */
/* savedata_fixed's early returns were all silent, so a title whose save-data
 * load never completes produced exactly one log line ("FixedLoad2") and no hint
 * which of a dozen validation branches rejected it. Virtua Fighter 5 sits in
 * cellSaveDataFixedLoad2 and repeatedly offers to cancel the load; naming the
 * branch is the difference between that and a day of bisecting. Diagnostic
 * only -- the value returned is unchanged. */
static SD_NOINLINE SD_COLD void savedata_reject_log(const char* fn, const char* why, int rc)
{
    printf("[cellSaveData] %s: %s (rc=0x%08X)\n", fn, why, (unsigned)rc);
}
#define SAVEDATA_REJECT(rc, why) \
    do { savedata_reject_log(__func__, (why), (rc)); return (rc); } while (0)

static s32 savedata_fixed(int is_save, CellSaveDataSetList* setList,
                         CellSaveDataSetBuf* setBuf, CellSaveDataFixedCallback funcFixed,
                         CellSaveDataStatCallback funcStat, CellSaveDataFileCallback funcFile,
                         void* userdata)
{
    if (!setList || !setBuf || !funcFixed)
        SAVEDATA_REJECT(CELL_SAVEDATA_ERROR_PARAM, "setList/setBuf/funcFixed is NULL");
    if (!g_ps3_guest_caller)
        SAVEDATA_REJECT(CELL_SAVEDATA_ERROR_INTERNAL, "no guest caller installed");
    u32 dir_max = vm_read32((u32)(uintptr_t)setBuf);
    if (dir_max > CELL_SAVEDATA_DIRLIST_MAX)
        SAVEDATA_REJECT(CELL_SAVEDATA_ERROR_PARAM, "dirListMax over CELL_SAVEDATA_DIRLIST_MAX");
    CellSaveDataDirList stack_dirs[8];
    CellSaveDataDirList* dirs = NULL;
    int dirs_heap = 0;
    if (dir_max) {
        if (dir_max <= 8) {
            dirs = stack_dirs;
        } else {
            dirs = (CellSaveDataDirList*)malloc((size_t)dir_max * sizeof(*dirs));
            if (!dirs) return CELL_SAVEDATA_ERROR_INTERNAL;
            dirs_heap = 1;
        }
    }
    u32 sortType  = vm_read32((u32)(uintptr_t)setList + 0);
    u32 sortOrder = vm_read32((u32)(uintptr_t)setList + 4);
    u32 prefix = vm_read32((u32)(uintptr_t)setList + 8);
    u32 count = enumerate_save_dirs_sorted(prefix ? (char*)vm_base + prefix : "", dirs, dir_max, sortType, sortOrder);
    u32 listed = count < dir_max ? count : dir_max;
    scratch_reset();
    u32 cb = scratch_alloc(SAVEDATA_CBRESULT_SIZE);
    u32 get = scratch_alloc(0x4C); /* dirNum, dirListNum, dirList, reserved[64] */
    u32 set = scratch_alloc(12);   /* dirName, newIcon, option */
    u32 list = listed ? scratch_alloc(listed * 48) : 0;
    if (!cb || !get || !set || (listed && !list)) {
        if (dirs_heap) free(dirs);
        return CELL_SAVEDATA_ERROR_INTERNAL;
    }
    marshal_cbresult_init(cb, CELL_SAVEDATA_CBRESULT_OK_NEXT, (u32)(uintptr_t)userdata);
    marshal_listget_head(get, count, listed, list);
    if (listed) vm_memcpy_to(list, dirs, (size_t)listed * 48u);
    if (dirs_heap) free(dirs);
    savedata_log_fixed_call((u32)(uintptr_t)funcFixed, listed, count);
    g_ps3_guest_caller((u32)(uintptr_t)funcFixed, cb, get, set, 0, 0, 0, 0, 0);
    s32 result = marshal_cbresult_read_result(cb);
    savedata_log_fixed_result(result);
    if (result == CELL_SAVEDATA_CBRESULT_OK_LAST ||
        result == CELL_SAVEDATA_CBRESULT_OK_LAST_NOCONFIRM) return CELL_OK;
    if (result != CELL_SAVEDATA_CBRESULT_OK_NEXT) {
        /* Name the value: the title chose this, so it says WHY it refused --
         * ERR_NODATA on a load means the dirList we handed it was empty or
         * held nothing it recognised, which is a different bug from a broken
         * save or a marshalling mistake. */
        const char* w = "funcFixed returned an unknown cbresult";
        switch (result) {
        case CELL_SAVEDATA_CBRESULT_ERR_NOSPACE: w = "funcFixed: ERR_NOSPACE"; break;
        case CELL_SAVEDATA_CBRESULT_ERR_FAILURE: w = "funcFixed: ERR_FAILURE"; break;
        case CELL_SAVEDATA_CBRESULT_ERR_BROKEN:  w = "funcFixed: ERR_BROKEN";  break;
        case CELL_SAVEDATA_CBRESULT_ERR_NODATA:  w = "funcFixed: ERR_NODATA -- it found nothing it wanted in our dirList"; break;
        case CELL_SAVEDATA_CBRESULT_ERR_INVALID: w = "funcFixed: ERR_INVALID"; break;
        }
        savedata_log_fixed_reject(result, listed, count, prefix, s_save_root);
        SAVEDATA_REJECT(CELL_SAVEDATA_ERROR_CBRESULT, w);
    }
    if (!funcStat)
        SAVEDATA_REJECT(CELL_SAVEDATA_ERROR_PARAM, "funcStat is NULL");
    u32 selected = vm_read32(set);
    if (!selected || vm_read32(set + 8) > 1)
        SAVEDATA_REJECT(CELL_SAVEDATA_ERROR_PARAM, "funcFixed set no dirName, or an out-of-range option");
    const char* name = (const char*)vm_base + selected;
    size_t len = strnlen(name, CELL_SAVEDATA_DIRNAME_SIZE);
    int bad_name = (!len || len == CELL_SAVEDATA_DIRNAME_SIZE);
    for (size_t i = 0; !bad_name && i < len; i++) {
        if (name[i] == '/' || name[i] == '\\') bad_name = 1;
    }
    if ((len == 1 && name[0] == '.') ||
        (len == 2 && name[0] == '.' && name[1] == '.')) bad_name = 1;
    if (bad_name)
        SAVEDATA_REJECT(CELL_SAVEDATA_ERROR_PARAM, "funcFixed set an unusable dirName");
    /* The selected string may be inside callback scratch, reused by funcStat. */
    char directory[CELL_SAVEDATA_DIRNAME_SIZE];
    memcpy(directory, name, len + 1);
    savedata_log_fixed_proceed(directory, listed);
    return savedata_execute(directory, is_save, setBuf, funcStat, funcFile,
                            (void*)(uintptr_t)vm_read32(cb + 16));
}

s32 cellSaveDataFixedSave2(u32 version, CellSaveDataSetList* setList,
                            CellSaveDataSetBuf* setBuf,
                            CellSaveDataFixedCallback funcFixed,
                            CellSaveDataStatCallback funcStat,
                            CellSaveDataFileCallback funcFile,
                            u32 container, void* userdata)
{
    (void)container;
    savedata_log_api("FixedSave2", version);
    return savedata_fixed(1, setList, setBuf, funcFixed, funcStat, funcFile, userdata);
}

s32 cellSaveDataFixedLoad2(u32 version, CellSaveDataSetList* setList,
                            CellSaveDataSetBuf* setBuf,
                            CellSaveDataFixedCallback funcFixed,
                            CellSaveDataStatCallback funcStat,
                            CellSaveDataFileCallback funcFile,
                            u32 container, void* userdata)
{
    (void)container;
    savedata_log_api("FixedLoad2", version);
    return savedata_fixed(0, setList, setBuf, funcFixed, funcStat, funcFile, userdata);
}

s32 cellSaveDataListAutoLoad(u32 version, u32 errDialog,
                            CellSaveDataSetList* setList, CellSaveDataSetBuf* setBuf,
                            CellSaveDataFixedCallback funcFixed,
                            CellSaveDataStatCallback funcStat,
                            CellSaveDataFileCallback funcFile,
                            u32 container, void* userdata)
{
    (void)container;
    if (errDialog > 2) return CELL_SAVEDATA_ERROR_PARAM;
    savedata_log_api("ListAutoLoad", version);
    return savedata_fixed(0, setList, setBuf, funcFixed, funcStat, funcFile, userdata);
}

s32 cellSaveDataAutoSave2(u32 version, const char* dirName,
                           u32 errDialog,
                           CellSaveDataSetBuf* setBuf,
                           CellSaveDataStatCallback funcStat,
                           CellSaveDataFileCallback funcFile,
                           u32 container, void* userdata)
{
    dirName = savedata_host_str(dirName);
    savedata_log_api_dir("AutoSave2", version, dirName);

    /* Delegate to the non-_2 entry, which marshals. This used to call
     * savedata_execute(), which invokes funcStat as a HOST function pointer
     * with HOST struct addresses -- but funcStat is a guest OPD and the structs
     * must live in guest memory, so the callback wrote nothing the caller could
     * read and the first dereference faulted. The Simpsons Arcade Game crashed
     * exactly here on its first boot, creating its profile right after
     * AutoLoad2 had correctly reported ERR_NODATA. The two entries take
     * identical arguments; _2 is just the newer SDK name.
     *
     * savedata_execute() is still behind the List* and Fixed* entries and
     * carries the same defect for each of them. Fixing those needs list/file
     * marshalling that dispatch_func_stat does not do yet, so they are left
     * alone until a title actually reaches one. */
    return cellSaveDataAutoSave(version, dirName, errDialog, setBuf,
                                funcStat, funcFile, container, userdata);
}

static s32 savedata_autoload_exec(int is_v2, u32 version, const char* dirName, u32 errDialog,
                                  CellSaveDataSetBuf* setBuf,
                                  CellSaveDataStatCallback funcStat,
                                  CellSaveDataFileCallback funcFile,
                                  void* userdata)
{
    dirName = savedata_host_str(dirName);
    (void)errDialog;
    savedata_log_api_dir(is_v2 ? "AutoLoad2" : "AutoLoad", version, dirName);
    if (!dirName || !setBuf || !funcStat)
        return CELL_SAVEDATA_ERROR_PARAM;

    /* funcStat is the GAME's guest-OPD address. Marshal StatGet/Set/CB
     * into guest BE memory and dispatch through g_ps3_guest_caller.
     * Even on first-run-no-data, the game observes funcStat fire with
     * isNewData=1 so its title state machine can advance.
     *
     * Full sequence: funcStat, then the funcFile loop that reads the files.
     * Stopping after funcStat (OK_NEXT) left a title with a save on disk
     * waiting for its data forever -- GH3's second boot sat on "Checking HDD".
     *
     * flОw first-boot: its funcStat returns ERR_NODATA on a new profile
     * (isNewData=1). The callback already ran and told the game "no save",
     * so report AutoLoad as CELL_OK -- an ERROR return leaves the title
     * parked in MODE_AUTO_LOAD (no app loop, no flips).
     * Per the SDK the correct return here is CELL_SAVEDATA_ERROR_NODATA,
     * and a real title handles it; that flОw does not is a bug somewhere in
     * its MODE_AUTO_LOAD state machine we have not tracked down. Keep the
     * compat return until that is understood -- it was dropped once already
     * in the fold merge and cost a boot regression. */
    s32 r = savedata_execute(dirName, 0, setBuf, funcStat, funcFile, userdata);
    return r == CELL_SAVEDATA_ERROR_NODATA ? CELL_OK : r;
}

s32 cellSaveDataAutoLoad2(u32 version, const char* dirName,
                           u32 errDialog,
                           CellSaveDataSetBuf* setBuf,
                           CellSaveDataStatCallback funcStat,
                           CellSaveDataFileCallback funcFile,
                           u32 container, void* userdata)
{
    (void)container;
    return savedata_autoload_exec(1, version, dirName, errDialog, setBuf,
                                  funcStat, funcFile, userdata);
}

s32 cellSaveDataDelete2(u32 container)
{
    savedata_log_delete2(container);

    /* Without a directory name we can't delete anything meaningful.
       This variant typically shows a UI for deletion - just succeed. */
    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * Old / non-_2 variants — same wrapper pattern as the _2 versions, with
 * the same guest-callback caveat.
 *
 * Older PS3 SDK builds (e.g. our flOw NPUA80001 dump) link the original
 * cellSaveDataAutoSave / AutoLoad / Delete instead of the _2 variants
 * RPCS3's flOw build uses. Same semantics, different NID.
 * -----------------------------------------------------------------------*/
/* The pre-3.00 List/Fixed entry points. Identical to their "2" forms except
 * that v2 added a trailing `userdata` the callbacks echo back; RPCS3 forwards
 * v1 with userdata = NULL and so do we. Registering only the "2" forms left a
 * title on the older API getting the unresolved-NID default, so its save-data
 * callbacks never fired and whatever it was loading never completed. Virtua
 * Fighter 5 calls FixedLoad during its boot and stops there.
 *
 * Same shape as cellMsgDialogOpen vs Open2 and cellGameDataCheckCreate vs
 * Create2 -- three of the four v1/v2 pairs in this tree had the same gap. */
s32 cellSaveDataListSave(u32 version, CellSaveDataSetList* setList,
                         CellSaveDataSetBuf* setBuf,
                         CellSaveDataListCallback funcList,
                         CellSaveDataStatCallback funcStat,
                         CellSaveDataFileCallback funcFile, u32 container)
{
    return cellSaveDataListSave2(version, setList, setBuf, funcList, funcStat,
                                 funcFile, container, NULL);
}

s32 cellSaveDataListLoad(u32 version, CellSaveDataSetList* setList,
                         CellSaveDataSetBuf* setBuf,
                         CellSaveDataListCallback funcList,
                         CellSaveDataStatCallback funcStat,
                         CellSaveDataFileCallback funcFile, u32 container)
{
    return cellSaveDataListLoad2(version, setList, setBuf, funcList, funcStat,
                                 funcFile, container, NULL);
}

s32 cellSaveDataFixedSave(u32 version, CellSaveDataSetList* setList,
                          CellSaveDataSetBuf* setBuf,
                          CellSaveDataFixedCallback funcFixed,
                          CellSaveDataStatCallback funcStat,
                          CellSaveDataFileCallback funcFile, u32 container)
{
    return cellSaveDataFixedSave2(version, setList, setBuf, funcFixed, funcStat,
                                  funcFile, container, NULL);
}

s32 cellSaveDataFixedLoad(u32 version, CellSaveDataSetList* setList,
                          CellSaveDataSetBuf* setBuf,
                          CellSaveDataFixedCallback funcFixed,
                          CellSaveDataStatCallback funcStat,
                          CellSaveDataFileCallback funcFile, u32 container)
{
    return cellSaveDataFixedLoad2(version, setList, setBuf, funcFixed, funcStat,
                                  funcFile, container, NULL);
}

s32 cellSaveDataAutoSave(u32 version, const char* dirName,
                          u32 errDialog,
                          CellSaveDataSetBuf* setBuf,
                          CellSaveDataStatCallback funcStat,
                          CellSaveDataFileCallback funcFile,
                          u32 container, void* userdata)
{
    dirName = savedata_host_str(dirName);
    (void)errDialog; (void)funcFile; (void)container;
    savedata_log_api_dir("AutoSave", version, dirName);
    if (!dirName || !setBuf || !funcStat)
        return CELL_SAVEDATA_ERROR_PARAM;

    /* Run the whole sequence: funcStat, then the funcFile loop that writes the
     * files. Stopping after funcStat left the title waiting for file callbacks
     * that never came -- GH3 sat on "Saving..." forever after its first
     * autosave. savedata_execute marshals both callbacks through guest memory
     * (dispatch_func_stat_full / dispatch_func_file). */
    s32 r = savedata_execute(dirName, 1, setBuf, funcStat, funcFile, userdata);
    if (r == CELL_OK) savedata_notify_toast("Autosaved", dirName);
    return r;
}

s32 cellSaveDataAutoLoad(u32 version, const char* dirName,
                          u32 errDialog,
                          CellSaveDataSetBuf* setBuf,
                          CellSaveDataStatCallback funcStat,
                          CellSaveDataFileCallback funcFile,
                          u32 container, void* userdata)
{
    (void)container;
    return savedata_autoload_exec(0, version, dirName, errDialog, setBuf,
                                  funcStat, funcFile, userdata);
}

s32 cellSaveDataDelete(u32 version, const char* dirName,
                        u32 container)
{
    (void)version;
    dirName = savedata_host_str(dirName);
    savedata_log_delete(version, dirName, container);
    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * User variants (cellSaveDataUserAutoSave/Load): same as the non-User forms
 * with a userId inserted after version. The trailing userdata is the guest's
 * NINTH argument (on the guest stack, not in r3-r10) — the generic adapter
 * only passes 8 registers, so declare 8 params and pass NULL through.
 * LittleBigPlanet auto-loads its profile through UserAutoLoad at boot.
 * -----------------------------------------------------------------------*/
s32 cellSaveDataUserAutoSave(u32 version, u32 userId, const char* dirName,
                             u32 errDialog, CellSaveDataSetBuf* setBuf,
                             CellSaveDataStatCallback funcStat,
                             CellSaveDataFileCallback funcFile, u32 container)
{
    (void)userId;
    savedata_log_user_auto(0, userId);
    return cellSaveDataAutoSave(version, dirName, errDialog, setBuf,
                                funcStat, funcFile, container, NULL);
}

/* NOTE: the User* entry points take NINE arguments -- cellSaveDataUserAutoLoad
 * inserts `userId` ahead of dirName, which pushes `userdata` into the ninth
 * slot. The generic HLE adapter only forwards r3..r10 (eight), so the ninth
 * argument is unreachable here and MUST come from the caller's parameter save
 * area. That is what hle_cellSaveDataUserAutoLoad (below) is for; this plain-C
 * entry only sees eight and cannot know userdata. It stays for direct/internal
 * callers, and the ctx handler overrides it on the NID path. */
/* ---------------------------------------------------------------------------
 * Nine-argument entry points
 *
 * cellSaveDataUserAutoLoad/UserAutoSave take nine arguments; the generic HLE
 * adapter forwards only r3..r10, so the ninth (userdata) never arrives and used
 * to be hardcoded to NULL. That is fatal: a funcStat callback typically recovers
 * its own object from cbResult->userdata. LBP's is
 *     v = cbResult->userdata;  r = sub(v + 104, cbResult, get, set);
 * so a NULL made it work off guest address 104, read the VM's zero-fill, and
 * return CELL_SAVEDATA_CBRESULT_ERR_NODATA (-4) -- it never reached its handler.
 *
 * Take the full context and read the ninth argument from the caller's parameter
 * save area. SAVEDATA_ARG9_SP_OFF can be overridden at runtime
 * (PS3_SAVEDATA_ARG9_OFF) and the surrounding window is dumped once, so the
 * offset is confirmed from a real call rather than assumed.
 * -----------------------------------------------------------------------*/
#include "../../runtime/ppu/ppu_context.h"

extern void ps3_hle_register_ctx(uint32_t nid, const char* name, void (*fn)(ppu_context*));

/* PPC64 ELFv1: back chain, CR, LR, 2 reserved, TOC = 48 bytes, then the
 * parameter save area shadowing r3.. one doubleword each -> arg9 at SP+112. */
#define SAVEDATA_ARG9_SP_OFF 112u

static SD_NOINLINE uint32_t savedata_arg9_offset(void)
{
    static int off = -1;
    if (off < 0) {
        const char* e = getenv("PS3_SAVEDATA_ARG9_OFF");
        off = e ? (int)strtol(e, NULL, 0) : (int)SAVEDATA_ARG9_SP_OFF;
    }
    return (uint32_t)off;
}

static SD_NOINLINE void savedata_dump_param_window(uint32_t sp, uint32_t off)
{
    printf("[cellSaveData] caller SP=0x%08X param-save-area window:\n", sp);
    for (uint32_t o = 48; o <= 136; o += 8)
        printf("    SP+%3u = 0x%016llX%s\n", o,
               (unsigned long long)vm_read64(sp + o),
               o == off ? "   <- taking as arg9 (userdata)" : "");
}

static uint32_t savedata_arg9(ppu_context* ctx)
{
    uint32_t sp = (uint32_t)ctx->gpr[1];
    uint32_t off = savedata_arg9_offset();
    static int dumped = 0;
    if (!dumped) {
        dumped = 1;
        savedata_dump_param_window(sp, off);
    }
    return (uint32_t)vm_read64(sp + off);
}

static void hle_cellSaveDataUserAutoLoad(ppu_context* ctx)
{
    u32   version   = (u32)ctx->gpr[3];
    u32   userId    = (u32)ctx->gpr[4];
    const char* dir = (const char*)(uintptr_t)(u32)ctx->gpr[5];
    u32   errDialog = (u32)ctx->gpr[6];
    void* setBuf    = (void*)(uintptr_t)(u32)ctx->gpr[7];
    void* funcStat  = (void*)(uintptr_t)(u32)ctx->gpr[8];
    void* funcFile  = (void*)(uintptr_t)(u32)ctx->gpr[9];
    u32   container = (u32)ctx->gpr[10];
    uint32_t userdata = savedata_arg9(ctx);

    savedata_log_ctx_user_autoload(userId, userdata);
    ctx->gpr[3] = (uint64_t)(int64_t)(s32)
        cellSaveDataAutoLoad2(version, dir, errDialog,
                              (CellSaveDataSetBuf*)setBuf,
                              (CellSaveDataStatCallback)funcStat,
                              (CellSaveDataFileCallback)funcFile,
                              container, (void*)(uintptr_t)userdata);
}

/* ListAutoLoad's ninth argument is in the guest parameter save area. */
void ps3_savedata_list_auto_load(ppu_context* ctx)
{
    ctx->gpr[3] = (uint64_t)(int64_t)cellSaveDataListAutoLoad(
        (u32)ctx->gpr[3], (u32)ctx->gpr[4],
        (CellSaveDataSetList*)(uintptr_t)(u32)ctx->gpr[5],
        (CellSaveDataSetBuf*)(uintptr_t)(u32)ctx->gpr[6],
        (CellSaveDataFixedCallback)(uintptr_t)(u32)ctx->gpr[7],
        (CellSaveDataStatCallback)(uintptr_t)(u32)ctx->gpr[8],
        (CellSaveDataFileCallback)(uintptr_t)(u32)ctx->gpr[9],
        (u32)ctx->gpr[10], (void*)(uintptr_t)savedata_arg9(ctx));
}

void cellSaveData_register_ctx_handlers(void)
{
    /* Overrides the generated 8-arg registration: ctx handlers are dispatched
     * before the generic table. */
    ps3_hle_register_ctx(0xCDC6AEFDu, "cellSaveDataUserAutoLoad",
                         hle_cellSaveDataUserAutoLoad);
}

s32 cellSaveDataUserAutoLoad(u32 version, u32 userId, const char* dirName,
                             u32 errDialog, CellSaveDataSetBuf* setBuf,
                             CellSaveDataStatCallback funcStat,
                             CellSaveDataFileCallback funcFile, u32 container)
{
    (void)userId;
    savedata_log_user_auto(1, userId);
    return cellSaveDataAutoLoad(version, dirName, errDialog, setBuf,
                                funcStat, funcFile, container, NULL);
}
