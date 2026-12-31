/*
 * Minimal self-contained LLVM 23 (Raw Format v11, IR-PGO without value profiling)
 * Windows COFF profile writer for Linux cross-compilation via clang-cl + lld-link
 * when clang_rt.profile-x86_64.lib is not installed in the host toolchain.
 *
 * Compiled WITHOUT -fprofile-generate; links cleanly with objects compiled with
 * -fprofile-generate -mllvm -disable-vp=true.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <windows.h>
#endif

/* Satisfy LLVM's -fprofile-generate external hook reference. */
int __llvm_profile_runtime = 0;

/* COFF alphabetical section grouping sentinels matching LLVM's InstrProfilingPlatformWindows.c:
 * Compiler places records in .lprfd$M, .lprfc$M, .lprfn$M; $A and $Z bracket them. */
#pragma section(".lprfd$A", read, write)
#pragma section(".lprfd$Z", read, write)
#pragma section(".lprfc$A", read, write)
#pragma section(".lprfc$Z", read, write)
#pragma section(".lprfn$A", read)
#pragma section(".lprfn$Z", read)

__declspec(allocate(".lprfd$A")) static char s_data_begin = 0;
__declspec(allocate(".lprfd$Z")) static char s_data_end   = 0;
__declspec(allocate(".lprfc$A")) static char s_cnts_begin = 0;
__declspec(allocate(".lprfc$Z")) static char s_cnts_end   = 0;
__declspec(allocate(".lprfn$A")) static const char s_name_begin = 0;
__declspec(allocate(".lprfn$Z")) static const char s_name_end   = 0;

/* LLVM 23 Raw Format v11 constants (from llvm/ProfileData/InstrProfData.inc) */
#define PGO_RAW_MAGIC_64    0xff6c70726f667281ULL
#define PGO_RAW_VERSION     11ULL
#define PGO_VARIANT_IR_PROF (1ULL << 56)
#define PGO_DATA_ALIGN      8u
#define PGO_DATA_ELEM_SIZE  72u  /* sizeof(__llvm_profile_data) on x86-64 LLVM 23 */
#define PGO_IPVK_LAST       2ULL

typedef struct {
    uint64_t Magic;
    uint64_t Version;
    uint64_t BinaryIdsSize;
    uint64_t NumData;
    uint64_t PaddingBytesBeforeCounters;
    uint64_t NumCounters;
    uint64_t PaddingBytesAfterCounters;
    uint64_t NumBitmapBytes;
    uint64_t PaddingBytesAfterBitmapBytes;
    uint64_t NumUniformCounters;
    uint64_t PaddingBytesAfterUniformCounters;
    uint64_t UniformCountersDelta;
    uint64_t NamesSize;
    uint64_t CountersDelta;
    uint64_t BitmapDelta;
    uint64_t NamesDelta;
    uint64_t NumVTables;
    uint64_t VNamesSize;
    uint64_t ValueKindLast;
} PgoRawHeaderV11;

static inline uintptr_t align_up(uintptr_t v, uintptr_t a) { return (v + a - 1u) & ~(a - 1u); }

static inline uint64_t pad_to_8(uint64_t n) { return (8u - (n & 7u)) & 7u; }

int __llvm_profile_write_file(void)
{
    const char* path = getenv("LLVM_PROFILE_FILE");
    if (!path || !*path) path = "default.profraw";

    /* Advance past the 1-byte $A sentinel to the natural alignment of each $M section. */
    const uintptr_t d_beg = align_up((uintptr_t)(&s_data_begin + 1), PGO_DATA_ALIGN);
    const uintptr_t d_end = (uintptr_t)&s_data_end;
    const uintptr_t c_beg = align_up((uintptr_t)(&s_cnts_begin + 1), 8u);
    const uintptr_t c_end = (uintptr_t)&s_cnts_end;
    const uintptr_t n_beg = (uintptr_t)(&s_name_begin + 1);
    const uintptr_t n_end = (uintptr_t)&s_name_end;

    const uint64_t data_bytes = (d_end > d_beg) ? (uint64_t)(d_end - d_beg) : 0ULL;
    const uint64_t cnts_bytes = (c_end > c_beg) ? (uint64_t)(c_end - c_beg) : 0ULL;
    const uint64_t name_bytes = (n_end > n_beg) ? (uint64_t)(n_end - n_beg) : 0ULL;
    const uint64_t num_data   = data_bytes / PGO_DATA_ELEM_SIZE;
    const uint64_t num_cnts   = cnts_bytes / sizeof(uint64_t);

    if (num_data == 0 || num_cnts == 0) {
        fprintf(stderr, "[PGO-RT] empty profile sections (data=%llu cnts=%llu names=%llu)\n",
                (unsigned long long)data_bytes, (unsigned long long)cnts_bytes,
                (unsigned long long)name_bytes);
        return -1;
    }

    const uint64_t pad_data = pad_to_8(num_data * PGO_DATA_ELEM_SIZE);
    const uint64_t pad_cnts = pad_to_8(num_cnts * sizeof(uint64_t));
    const uint64_t pad_name = pad_to_8(name_bytes);

    PgoRawHeaderV11 hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.Magic                      = PGO_RAW_MAGIC_64;
    hdr.Version                    = PGO_RAW_VERSION | PGO_VARIANT_IR_PROF;
    hdr.BinaryIdsSize              = 0;
    hdr.NumData                    = num_data;
    hdr.PaddingBytesBeforeCounters = pad_data;
    hdr.NumCounters                = num_cnts;
    hdr.PaddingBytesAfterCounters  = pad_cnts;
    hdr.NamesSize                  = name_bytes;
    hdr.CountersDelta              = (uint64_t)(c_beg - d_beg);
    hdr.NamesDelta                 = (uint64_t)n_beg;
    hdr.ValueKindLast              = PGO_IPVK_LAST;

    char tmp[1024];
    snprintf(tmp, sizeof(tmp), "%s.tmp", path);
    FILE* f = fopen(tmp, "wb");
    if (!f) {
        fprintf(stderr, "[PGO-RT] failed to open %s\n", tmp);
        return -1;
    }
    static const uint8_t zeros[8] = {0};
    char iobuf[64 * 1024];
    (void)setvbuf(f, iobuf, _IOFBF, sizeof(iobuf));
    int ok = 1;
    if (fwrite(&hdr, sizeof(hdr), 1, f) != 1) ok = 0;
    /* On COFF x86-64, .lprfc precedes .lprfd so CounterPtr (word 2 of each 72B record)
     * holds a 32-bit negative relative offset zero-extended to 64 bits; sign-extend it
     * so CounterPtr - CountersDelta resolves to the exact counter index in [0, NumCounters). */
    enum { PGO_CHUNK_RECS = 64 };
    uint64_t chunk[PGO_CHUNK_RECS][9];
    const uint8_t* src = (const uint8_t*)d_beg;
    for (uint64_t i = 0; ok && i < num_data; ) {
        uint64_t n = num_data - i;
        if (n > PGO_CHUNK_RECS) n = PGO_CHUNK_RECS;
        const size_t nbytes = (size_t)n * PGO_DATA_ELEM_SIZE;
        memcpy(chunk, src, nbytes);
        src += nbytes;
        uint64_t* rec = &chunk[0][0];
        for (uint64_t j = 0; j < n; j++, rec += 9) {
            /* bits 31..63 == ...001: a zero-extended negative 32-bit relative offset */
            if ((rec[2] >> 31) == 1ULL) rec[2] |= 0xFFFFFFFF00000000ULL;
        }
        if (fwrite(chunk, PGO_DATA_ELEM_SIZE, (size_t)n, f) != (size_t)n) ok = 0;
        i += n;
    }
    if (ok && pad_data && fwrite(zeros, 1, (size_t)pad_data, f) != (size_t)pad_data) ok = 0;
    if (ok && fwrite((const void*)c_beg, sizeof(uint64_t), (size_t)num_cnts, f) != (size_t)num_cnts) ok = 0;
    if (ok && pad_cnts && fwrite(zeros, 1, (size_t)pad_cnts, f) != (size_t)pad_cnts) ok = 0;
    if (ok && name_bytes && fwrite((const void*)n_beg, 1, (size_t)name_bytes, f) != (size_t)name_bytes) ok = 0;
    if (ok && pad_name && fwrite(zeros, 1, (size_t)pad_name, f) != (size_t)pad_name) ok = 0;
    if (fclose(f) != 0) ok = 0;

    if (ok) {
#ifdef _WIN32
        ok = (MoveFileExA(tmp, path, MOVEFILE_REPLACE_EXISTING) != 0);
#else
        ok = (rename(tmp, path) == 0);
#endif
    }
    fprintf(stderr, "[PGO-RT] wrote %s: %llu fns, %llu counters, %llu name bytes (%s)\n",
            path, (unsigned long long)num_data, (unsigned long long)num_cnts,
            (unsigned long long)name_bytes, ok ? "ok" : "FAILED");
    fflush(stderr);
    return ok ? 0 : -1;
}
