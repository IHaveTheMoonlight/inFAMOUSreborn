/*
 * ps3recomp - sceNpTrophy HLE implementation
 *
 * Trophy management with persistent storage.  Unlocked trophies are saved
 * to a JSON file at gamedata/trophies/{commId}.json.
 *
 * JSON format (hand-written, no external dependency):
 * { "trophies": [ { "id": N, "timestamp": T }, ... ] }
 */

#include "sceNpTrophy.h"
#include "../system/cellSysutil.h"
#include "ps3emu/guest_call.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <stdint.h>
#include "../../runtime/ppu/ppu_memory.h"   /* vm_base (guest mem) */
#include "ps3emu/endian.h"                   /* ps3_bswap64 -- guest is big-endian */
#include "../guest_struct.h"   /* GUEST_EA, guest_struct_load/store */
/* HLE args arrive as guest effective addresses; translate before deref. */
#define GUEST_PTR(p, T) ((T)((p) ? (void*)(vm_base + (uint32_t)(uintptr_t)(p)) : (void*)0))

/* Portable SIMD selection for guest copy/zero and flag byte swaps: x86-64
 * SSE2/SSE4.1/AVX2, ARM64 NEON, or the portable word-wise fallback below. */
#if (defined(__aarch64__) || defined(_M_ARM64)) && \
    (defined(__ARM_NEON) || defined(__ARM_NEON__) || defined(_M_ARM64))
#  if defined(_MSC_VER)
#    include <arm64_neon.h>
#  else
#    include <arm_neon.h>
#  endif
#  define TROPHY_HAVE_NEON 1
#elif defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#  include <immintrin.h>
#  if defined(__AVX2__)
#    define TROPHY_HAVE_AVX2 1
#  endif
#  if defined(__AVX2__) || defined(__SSE4_1__) || defined(__SSSE3__)
#    define TROPHY_HAVE_SSSE3 1
#  endif
#  if defined(__SSE2__) || defined(_M_X64) || \
      (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#    define TROPHY_HAVE_SSE2 1
#  endif
#endif

static inline void trophy_zero_bytes(void* dst, size_t n)
{
    uint8_t* p = (uint8_t*)dst;
#if defined(TROPHY_HAVE_AVX2)
    {
        const __m256i z = _mm256_setzero_si256();
        while (n >= 32) {
            _mm256_storeu_si256((__m256i*)(void*)p, z);
            p += 32; n -= 32;
        }
    }
#endif
#if defined(TROPHY_HAVE_SSE2)
    {
        const __m128i z = _mm_setzero_si128();
        while (n >= 16) {
            _mm_storeu_si128((__m128i*)(void*)p, z);
            p += 16; n -= 16;
        }
    }
#elif defined(TROPHY_HAVE_NEON)
    {
        const uint8x16_t z = vdupq_n_u8(0);
        while (n >= 16) {
            vst1q_u8(p, z);
            p += 16; n -= 16;
        }
    }
#else
    while (n >= 8) {
        uint64_t z = 0;
        memcpy(p, &z, sizeof(z));
        p += 8; n -= 8;
    }
#endif
    if (n >= 8) {
        uint64_t z = 0;
        memcpy(p, &z, sizeof(z));
        p += 8; n -= 8;
    }
    if (n >= 4) {
        uint32_t z = 0;
        memcpy(p, &z, sizeof(z));
        p += 4; n -= 4;
    }
    if (n) memset(p, 0, n);
}

static inline void trophy_zero16(void* dst)
{
    uint8_t* p = (uint8_t*)dst;
#if defined(TROPHY_HAVE_SSE2)
    _mm_storeu_si128((__m128i*)(void*)p, _mm_setzero_si128());
#elif defined(TROPHY_HAVE_NEON)
    vst1q_u8(p, vdupq_n_u8(0));
#else
    uint64_t z = 0;
    memcpy(p, &z, sizeof(z));
    memcpy(p + 8, &z, sizeof(z));
#endif
}

/* Store four host-order 32-bit bitmap words as guest big-endian. */
static inline void trophy_store_be16(uint8_t* dst, const uint32_t* bits)
{
#if defined(TROPHY_HAVE_SSSE3)
    const __m128i sh = _mm_setr_epi8(
        3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12);
    __m128i v = _mm_loadu_si128((const __m128i*)(const void*)bits);
    _mm_storeu_si128((__m128i*)(void*)dst, _mm_shuffle_epi8(v, sh));
#elif defined(TROPHY_HAVE_SSE2)
    __m128i v = _mm_loadu_si128((const __m128i*)(const void*)bits);
    v = _mm_or_si128(_mm_slli_epi16(v, 8), _mm_srli_epi16(v, 8));
    v = _mm_shufflelo_epi16(v, _MM_SHUFFLE(2, 3, 0, 1));
    v = _mm_shufflehi_epi16(v, _MM_SHUFFLE(2, 3, 0, 1));
    _mm_storeu_si128((__m128i*)(void*)dst, v);
#elif defined(TROPHY_HAVE_NEON)
    uint8x16_t v = vld1q_u8((const uint8_t*)(const void*)bits);
    vst1q_u8(dst, vrev32q_u8(v));
#else
    for (u32 w = 0; w < 4u; w++) {
        u32 be = ps3_bswap32(bits[w]);
        memcpy(dst + w * 4u, &be, sizeof(be));
    }
#endif
}

#ifdef _WIN32
#include <direct.h>
#include <io.h>
#define mkdir_p(path) _mkdir(path)
#define PATH_SEP '\\'
#else
#include <sys/stat.h>
#include <unistd.h>
#define mkdir_p(path) mkdir(path, 0755)
#define PATH_SEP '/'
#endif

#if defined(__GNUC__) || defined(__clang__)
#  define TROPHY_LIKELY(x)          __builtin_expect(!!(x), 1)
#  define TROPHY_LOAD_RLX32(p)      __atomic_load_n((p), __ATOMIC_RELAXED)
#  define TROPHY_STORE_RLX32(p,v)   __atomic_store_n((p), (v), __ATOMIC_RELAXED)
#else
#  define TROPHY_LIKELY(x)          (x)
#  define TROPHY_LOAD_RLX32(p)      (*(const volatile int*)(p))
#  define TROPHY_STORE_RLX32(p,v)   (*(volatile int*)(p) = (int)(v))
#endif

/* True when the 16-byte flags range or the count word overlaps a reserved
 * SPU coherence line.  One armed-gate load covers both probes instead of
 * reloading the volatile gate per address; non-ELF builds keep the generic
 * per-address probes. */
static inline int trophy_state_reserved(u32 flags_ea, u32 count_ea)
{
#if defined(__ELF__) && (defined(__GNUC__) || defined(__clang__)) && !defined(SPU_COHERENCY_H)
    int armed = __atomic_load_n(&s_coh_armed, __ATOMIC_RELAXED);
    if (PPU_MEM_UNLIKELY(armed <= 0)) {
        if (PPU_MEM_UNLIKELY(armed < 0)) return 1;
        return 0;
    }
    if (PPU_MEM_UNLIKELY(ppu_mem_coh_bit_(flags_ea))) return 1;
    if (((flags_ea & 0x7Fu) + 16u) > 0x80u &&
        PPU_MEM_UNLIKELY(ppu_mem_coh_bit_(flags_ea + 15u))) return 1;
    return PPU_MEM_UNLIKELY(ppu_mem_coh_bit_(count_ea));
#else
    if (ppu_mem_coh_maybe_(flags_ea)) return 1;
    if (((flags_ea & 0x7Fu) + 16u) > 0x80u &&
        ppu_mem_coh_maybe_(flags_ea + 15u)) return 1;
    return ppu_mem_coh_maybe_(count_ea);
#endif
}

/* Cached opt-in trace flag: PS3_VERBOSE truthy enables per-call logs. */
static int s_trophy_trace = -1;
static PPU_MEM_NOINLINE int trophy_trace_init_slow(void)
{
    const char* e = getenv("PS3_VERBOSE");
    int v = (e && e[0] && e[0] != '0') ? 1 : 0;
    TROPHY_STORE_RLX32(&s_trophy_trace, v);
    return v;
}
static inline int trophy_trace_on(void)
{
    int v = TROPHY_LOAD_RLX32(&s_trophy_trace);
    if (PPU_MEM_UNLIKELY(v < 0)) return trophy_trace_init_slow();
    return v;
}

/* Cold trace helpers keep formatting/code size out of the hot frames.  The
 * end-of-call helpers re-check the cached flag and return CELL_OK so hot
 * paths can tail-call them when tracing may be enabled. */
#define TROPHY_TRACE_PENDING() (TROPHY_LOAD_RLX32(&s_trophy_trace) != 0)

static PPU_MEM_NOINLINE void trophy_log_save_failed(const char* filepath)
{
    printf("[sceNpTrophy] WARNING: Could not save trophies to %s\n",
           filepath);
}
static PPU_MEM_NOINLINE void trophy_trace_loaded(const char* filepath)
{
    printf("[sceNpTrophy] Loaded trophy data from %s\n", filepath);
}
static PPU_MEM_NOINLINE void trophy_trace_init(void)
{
    printf("[sceNpTrophy] Init()\n");
}
static PPU_MEM_NOINLINE void trophy_trace_term(void)
{
    printf("[sceNpTrophy] Term()\n");
}
static PPU_MEM_NOINLINE s32 trophy_trace_create_context(const char* commId, s32 ctx)
{
    if (trophy_trace_on())
        printf("[sceNpTrophy] CreateContext(commId=\"%s\") -> ctx=%d\n",
               commId, ctx);
    return CELL_OK;
}
static PPU_MEM_NOINLINE s32 trophy_trace_destroy_context(s32 ctx)
{
    if (trophy_trace_on())
        printf("[sceNpTrophy] DestroyContext(ctx=%d)\n", ctx);
    return CELL_OK;
}
static PPU_MEM_NOINLINE s32 trophy_trace_create_handle(s32 handle)
{
    if (trophy_trace_on())
        printf("[sceNpTrophy] CreateHandle() -> handle=%d\n", handle);
    return CELL_OK;
}
static PPU_MEM_NOINLINE s32 trophy_trace_destroy_handle(s32 handle)
{
    if (trophy_trace_on())
        printf("[sceNpTrophy] DestroyHandle(handle=%d)\n", handle);
    return CELL_OK;
}
static PPU_MEM_NOINLINE void trophy_trace_register_context(s32 ctx, s32 handle,
                                                           u32 statusCb, u32 arg)
{
    printf("[sceNpTrophy] RegisterContext(ctx=%d, handle=%d, statusCb=0x%08X, "
           "arg=0x%08X) -> loaded saved data\n", ctx, handle, statusCb, arg);
}
static PPU_MEM_NOINLINE s32 trophy_trace_required_space(s32 ctx)
{
    if (trophy_trace_on())
        printf("[sceNpTrophy] GetRequiredDiskSpace(ctx=%d) -> 1MB\n", ctx);
    return CELL_OK;
}
static PPU_MEM_NOINLINE s32 trophy_trace_game_info(s32 ctx)
{
    if (trophy_trace_on())
        printf("[sceNpTrophy] GetGameInfo(ctx=%d)\n", ctx);
    return CELL_OK;
}
static PPU_MEM_NOINLINE void trophy_trace_unlocked(s32 trophyId, s32 ctx,
                                                   const char* commId)
{
    printf("************************************************************\n");
    printf("*  TROPHY UNLOCKED!  Trophy #%d                            \n",
           trophyId);
    printf("*  Context: %d  CommId: %s                                 \n",
           ctx, commId);
    printf("************************************************************\n");
}
static PPU_MEM_NOINLINE s32 trophy_trace_progress(s32 ctx, s32 pct)
{
    if (trophy_trace_on())
        printf("[sceNpTrophy] GetGameProgress(ctx=%d) -> %d%%\n", ctx, pct);
    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * Internal state
 * -----------------------------------------------------------------------*/

static int s_trophy_initialized = 0;
static char s_storage_path[512] = "gamedata/trophies";

/* Per-context data: hot bitmap/counters first, timestamps last. */
typedef struct {
    int                      in_use;
    int                      registered;
    u32                      unlocked_count;
    u32                      total_trophies;
    u32                      unlocked_bits[SCE_NP_TROPHY_MAX_NUM_TROPHIES / 32];
    SceNpCommunicationId     commId;
    u64                      unlock_time[SCE_NP_TROPHY_MAX_NUM_TROPHIES];
} TrophyContext;

typedef struct {
    int in_use;
} TrophyHandle;

/* ID zero is the firmware invalid sentinel; retain all four usable slots. */
static TrophyContext s_contexts[SCE_NP_TROPHY_MAX_CONTEXTS + 1];
static TrophyHandle  s_handles[SCE_NP_TROPHY_MAX_HANDLES + 1];

/* Constant default game details: one bulk copy replaces a 1172-byte memset
 * followed by per-field stores and string copies. */
static const SceNpTrophyGameDetails k_default_trophy_game_details = {
    32u, 1u, 2u, 8u, 21u, "PS3 Game", "Trophy set"
};

static inline int trophy_valid_context(s32 context)
{
    return (u32)context - 1u < (u32)SCE_NP_TROPHY_MAX_CONTEXTS &&
           s_contexts[context].in_use;
}

static inline int trophy_valid_handle(s32 handle)
{
    return (u32)handle - 1u < (u32)SCE_NP_TROPHY_MAX_HANDLES &&
           s_handles[handle].in_use;
}

static inline int trophy_is_unlocked(const TrophyContext* ctx, u32 tid)
{
    return (ctx->unlocked_bits[tid >> 5] >> (tid & 31u)) & 1u;
}

/* ---------------------------------------------------------------------------
 * Persistent storage helpers
 * -----------------------------------------------------------------------*/

static void trophy_copy_cstr(char* dst, size_t cap, const char* src)
{
    if (!cap) return;
    size_t n = strnlen(src, cap - 1);
    memcpy(dst, src, n);
    dst[n] = '\0';
}

static char* trophy_put_u64(char* dst, u64 v)
{
    char* p = dst;
    do {
        *p++ = (char)('0' + (v % 10u));
        v /= 10u;
    } while (v != 0u);
    char* end = p - 1;
    while (dst < end) {
        char t = *dst;
        *dst++ = *end;
        *end-- = t;
    }
    return p;
}

static PPU_MEM_NOINLINE void trophy_ensure_dir(void)
{
    char tmp[512];
    char* p;

    trophy_copy_cstr(tmp, sizeof(tmp), s_storage_path);

    /* Create directories recursively */
    for (p = tmp + 1; *p; p++) {
        if (*p == '/' || *p == '\\') {
            *p = '\0';
            mkdir_p(tmp);
            *p = PATH_SEP;
        }
    }
    mkdir_p(tmp);
}

static void trophy_get_filepath(const SceNpCommunicationId* commId,
                                 char* buf, size_t bufsize)
{
    if (!bufsize) return;
    size_t p = 0;
    size_t n0 = strlen(s_storage_path);
    if (n0 > bufsize - 1) n0 = bufsize - 1;
    memcpy(buf + p, s_storage_path, n0); p += n0;
    if (p < bufsize - 1) buf[p++] = '/';
    size_t n1 = strnlen(commId->data, sizeof(commId->data));
    if (n1 > bufsize - 1 - p) n1 = bufsize - 1 - p;
    memcpy(buf + p, commId->data, n1); p += n1;
    size_t n2 = 5;
    if (n2 > bufsize - 1 - p) n2 = bufsize - 1 - p;
    memcpy(buf + p, ".json", n2); p += n2;
    buf[p] = '\0';
}

static PPU_MEM_NOINLINE FILE* trophy_open_for_write(const char* filepath)
{
    trophy_ensure_dir();
    return fopen(filepath, "w");
}

static PPU_MEM_NOINLINE void trophy_save(TrophyContext* ctx)
{
    char filepath[1024];
    char outbuf[4096];
    FILE* fp;
    int first = 1;

    trophy_get_filepath(&ctx->commId, filepath, sizeof(filepath));

    fp = fopen(filepath, "w");
    if (PPU_MEM_UNLIKELY(!fp)) {
        fp = trophy_open_for_write(filepath);
        if (PPU_MEM_UNLIKELY(!fp)) {
            trophy_log_save_failed(filepath);
            return;
        }
    }

    size_t pos = 0;
    static const char head[] = "{\n  \"trophies\": [";
    memcpy(outbuf, head, sizeof(head) - 1);
    pos = sizeof(head) - 1;

    for (u32 i = 0; i < ctx->total_trophies; i++) {
        if (trophy_is_unlocked(ctx, i)) {
            if (pos + 64 > sizeof(outbuf)) {
                fwrite(outbuf, 1, pos, fp);
                pos = 0;
            }
            if (!first) outbuf[pos++] = ',';
            static const char k1[] = "\n    { \"id\": ";
            memcpy(outbuf + pos, k1, sizeof(k1) - 1);
            pos += sizeof(k1) - 1;
            char* q = trophy_put_u64(outbuf + pos, i);
            static const char k2[] = ", \"timestamp\": ";
            memcpy(q, k2, sizeof(k2) - 1);
            q += sizeof(k2) - 1;
            q = trophy_put_u64(q, ctx->unlock_time[i]);
            *q++ = ' '; *q++ = '}';
            pos = (size_t)(q - outbuf);
            first = 0;
        }
    }
    static const char tail[] = "\n  ]\n}\n";
    if (pos + sizeof(tail) > sizeof(outbuf)) {
        fwrite(outbuf, 1, pos, fp);
        pos = 0;
    }
    memcpy(outbuf + pos, tail, sizeof(tail) - 1);
    pos += sizeof(tail) - 1;
    fwrite(outbuf, 1, pos, fp);
    fclose(fp);
}

static int trophy_parse_u64_field(const char* p, u64* out, int is_u32)
{
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    if ((unsigned char)(*p - '0') <= 9u) {
        u64 val = 0;
        while ((unsigned char)(*p - '0') <= 9u) {
            val = val * 10u + (u64)(*p - '0');
            p++;
        }
        *out = is_u32 ? (u64)(u32)val : val;
        return 1;
    }
    return 0;
}

static PPU_MEM_NOINLINE void trophy_load(TrophyContext* ctx)
{
    char filepath[1024];
    FILE* fp;
    char line[256];

    trophy_get_filepath(&ctx->commId, filepath, sizeof(filepath));

    fp = fopen(filepath, "r");
    if (!fp)
        return; /* no saved data, all locked */

    while (fgets(line, sizeof(line), fp)) {
        const char* id_pos = strstr(line, "\"id\":");
        if (id_pos) {
            u64 tid64 = 0, ts = 0;
            int ok = trophy_parse_u64_field(id_pos + 5, &tid64, 1);
            if (!ok) {
                u32 tmp = 0;
                ok = (sscanf(id_pos, "\"id\": %u", &tmp) == 1);
                tid64 = tmp;
            }
            if (ok && tid64 < SCE_NP_TROPHY_MAX_NUM_TROPHIES) {
                u32 tid = (u32)tid64;
                const char* ts_pos = strstr(line, "\"timestamp\":");
                if (ts_pos) {
                    if (!trophy_parse_u64_field(ts_pos + 12, &ts, 0))
                        sscanf(ts_pos, "\"timestamp\": %llu",
                               (unsigned long long*)&ts);
                }
                u32 word = tid >> 5;
                u32 bit = 1u << (tid & 31u);
                if (!(ctx->unlocked_bits[word] & bit)) {
                    ctx->unlocked_bits[word] |= bit;
                    ctx->unlocked_count++;
                }
                ctx->unlock_time[tid] = ts;
            }
        }
    }
    fclose(fp);

    if (PPU_MEM_UNLIKELY(trophy_trace_on()))
        trophy_trace_loaded(filepath);
}

static inline u32 trophy_count_unlocked(const TrophyContext* ctx)
{
    return ctx->unlocked_count;
}

/* ---------------------------------------------------------------------------
 * API implementations
 * -----------------------------------------------------------------------*/

void sceNpTrophySetStoragePath(const char* path)
{
    path = GUEST_PTR(path, const char*);
    if (path)
        trophy_copy_cstr(s_storage_path, sizeof(s_storage_path), path);
}

s32 sceNpTrophyInit(void* poolPtr, u32 poolSize, u32 containerId, u64 options)
{
    (void)poolPtr; (void)poolSize; (void)containerId; (void)options;

    if (PPU_MEM_UNLIKELY(trophy_trace_on()))
        trophy_trace_init();

    if (TROPHY_LOAD_RLX32(&s_trophy_initialized))
        return SCE_NP_TROPHY_ERROR_ALREADY_INITIALIZED;

    trophy_zero_bytes(s_contexts, sizeof(s_contexts));
    trophy_zero_bytes(s_handles, sizeof(s_handles));
    TROPHY_STORE_RLX32(&s_trophy_initialized, 1);
    return CELL_OK;
}

s32 sceNpTrophyTerm(void)
{
    if (PPU_MEM_UNLIKELY(trophy_trace_on()))
        trophy_trace_term();

    if (!TROPHY_LOAD_RLX32(&s_trophy_initialized))
        return SCE_NP_TROPHY_ERROR_NOT_INITIALIZED;

    /* Save all registered contexts */
    for (int i = 1; i <= SCE_NP_TROPHY_MAX_CONTEXTS; i++) {
        if (s_contexts[i].in_use && s_contexts[i].registered)
            trophy_save(&s_contexts[i]);
    }

    trophy_zero_bytes(s_contexts, sizeof(s_contexts));
    trophy_zero_bytes(s_handles, sizeof(s_handles));
    TROPHY_STORE_RLX32(&s_trophy_initialized, 0);
    return CELL_OK;
}

static PPU_MEM_NOINLINE s32 trophy_create_context_slow(
    u32 context_ea, const SceNpCommunicationId* commId_h, s32 ctx)
{
    vm_write32(context_ea, (u32)ctx);
    return trophy_trace_create_context(commId_h->data, ctx);
}

s32 sceNpTrophyCreateContext(SceNpTrophyContext* context,
                             const SceNpCommunicationId* commId,
                             const SceNpCommunicationSignature* commSign,
                             u64 options)
{
    (void)commSign; (void)options;

    if (PPU_MEM_UNLIKELY(!TROPHY_LOAD_RLX32(&s_trophy_initialized)))
        return SCE_NP_TROPHY_ERROR_NOT_INITIALIZED;

    if (PPU_MEM_UNLIKELY(!context || !commId))
        return SCE_NP_TROPHY_ERROR_INVALID_ARGUMENT;
    const SceNpCommunicationId* commId_h = GUEST_PTR(commId, const SceNpCommunicationId*);

    for (s32 i = 1; i <= SCE_NP_TROPHY_MAX_CONTEXTS; i++) {
        if (!s_contexts[i].in_use) {
            trophy_zero_bytes(&s_contexts[i], sizeof(TrophyContext));
            s_contexts[i].in_use = 1;
            s_contexts[i].commId = *commId_h;
            s_contexts[i].total_trophies = SCE_NP_TROPHY_MAX_NUM_TROPHIES;
            u32 context_ea = GUEST_EA(context);
            if (PPU_MEM_UNLIKELY((g_ww_hi | (u32)g_resv_store_active) != 0u ||
                                 ppu_mem_coh_maybe_(context_ea) ||
                                 TROPHY_TRACE_PENDING()))
                return trophy_create_context_slow(context_ea, commId_h, i);
            u32 ctx_be = ps3_bswap32((u32)i);
            memcpy(vm_ptr8(context_ea), &ctx_be, sizeof(ctx_be));
            return CELL_OK;
        }
    }

    return SCE_NP_TROPHY_ERROR_OUT_OF_MEMORY;
}

s32 sceNpTrophyDestroyContext(SceNpTrophyContext context)
{
    if (PPU_MEM_UNLIKELY(!TROPHY_LOAD_RLX32(&s_trophy_initialized)))
        return SCE_NP_TROPHY_ERROR_NOT_INITIALIZED;

    if (PPU_MEM_UNLIKELY(!trophy_valid_context(context)))
        return SCE_NP_TROPHY_ERROR_INVALID_CONTEXT;

    if (s_contexts[context].registered)
        trophy_save(&s_contexts[context]);

    s_contexts[context].in_use = 0;
    if (PPU_MEM_UNLIKELY(TROPHY_TRACE_PENDING()))
        return trophy_trace_destroy_context(context);
    return CELL_OK;
}

static PPU_MEM_NOINLINE s32 trophy_create_handle_slow(u32 handle_ea, s32 handle)
{
    vm_write32(handle_ea, (u32)handle);
    return trophy_trace_create_handle(handle);
}

s32 sceNpTrophyCreateHandle(SceNpTrophyHandle* handle)
{
    if (PPU_MEM_UNLIKELY(!TROPHY_LOAD_RLX32(&s_trophy_initialized)))
        return SCE_NP_TROPHY_ERROR_NOT_INITIALIZED;

    if (PPU_MEM_UNLIKELY(!handle))
        return SCE_NP_TROPHY_ERROR_INVALID_ARGUMENT;

    for (s32 i = 1; i <= SCE_NP_TROPHY_MAX_HANDLES; i++) {
        if (!s_handles[i].in_use) {
            s_handles[i].in_use = 1;
            u32 handle_ea = GUEST_EA(handle);
            if (PPU_MEM_UNLIKELY((g_ww_hi | (u32)g_resv_store_active) != 0u ||
                                 ppu_mem_coh_maybe_(handle_ea) ||
                                 TROPHY_TRACE_PENDING()))
                return trophy_create_handle_slow(handle_ea, i);
            u32 handle_be = ps3_bswap32((u32)i);
            memcpy(vm_ptr8(handle_ea), &handle_be, sizeof(handle_be));
            return CELL_OK;
        }
    }

    return SCE_NP_TROPHY_ERROR_OUT_OF_MEMORY;
}

s32 sceNpTrophyDestroyHandle(SceNpTrophyHandle handle)
{
    if (PPU_MEM_UNLIKELY(!TROPHY_LOAD_RLX32(&s_trophy_initialized)))
        return SCE_NP_TROPHY_ERROR_NOT_INITIALIZED;

    if (PPU_MEM_UNLIKELY(!trophy_valid_handle(handle)))
        return SCE_NP_TROPHY_ERROR_INVALID_HANDLE;

    s_handles[handle].in_use = 0;
    if (PPU_MEM_UNLIKELY(TROPHY_TRACE_PENDING()))
        return trophy_trace_destroy_handle(handle);
    return CELL_OK;
}

static PPU_MEM_NOINLINE s32 trophy_queue_completion(u32 statusCb, s32 context,
                                                   u32 arg)
{
    const u64 completion[8] = {(u32)context, SCE_NP_TROPHY_STATUS_PROCESSING_COMPLETE,
                               0, 0, arg, 0, 0, 0};
    return cellSysutilQueueGuestCallbackArgs(statusCb, completion);
}

s32 sceNpTrophyRegisterContext(SceNpTrophyContext context,
                               SceNpTrophyHandle handle,
                               u32 statusCb,
                               u32 arg,
                               u64 options)
{
    (void)options;

    if (PPU_MEM_UNLIKELY(!TROPHY_LOAD_RLX32(&s_trophy_initialized)))
        return SCE_NP_TROPHY_ERROR_NOT_INITIALIZED;

    if (PPU_MEM_UNLIKELY(!trophy_valid_context(context)))
        return SCE_NP_TROPHY_ERROR_INVALID_CONTEXT;

    if (PPU_MEM_UNLIKELY(!trophy_valid_handle(handle)))
        return SCE_NP_TROPHY_ERROR_INVALID_HANDLE;

    if (PPU_MEM_UNLIKELY(s_contexts[context].registered))
        return SCE_NP_TROPHY_ERROR_CONTEXT_ALREADY_REG;

    if (PPU_MEM_UNLIKELY(!statusCb)) return SCE_NP_TROPHY_ERROR_INVALID_ARGUMENT;
    if (PPU_MEM_UNLIKELY(!g_ps3_guest_caller)) return SCE_NP_TROPHY_ERROR_UNKNOWN;

    /* Load any previously saved trophy data */
    trophy_load(&s_contexts[context]);
    s_contexts[context].registered = 1;

    if (PPU_MEM_UNLIKELY(trophy_trace_on()))
        trophy_trace_register_context(context, handle, statusCb, arg);

    /* Use the runner's OPD bridge, not the optional code/TOC scaffold entry
     * point. Registration status is synchronous; its terminal notification is
     * delivered through sysutil polling, after the HLE storage load completes.
     * Intermediate firmware installation progress is not simulated here. */
    g_ps3_guest_caller(statusCb, (u32)context, SCE_NP_TROPHY_STATUS_INSTALLED,
                       0, 0, arg, 0, 0, 0);
    if (PPU_MEM_UNLIKELY(!TROPHY_LOAD_RLX32(&s_trophy_initialized)))
        return SCE_NP_TROPHY_ERROR_NOT_INITIALIZED;
    if (PPU_MEM_UNLIKELY(!s_contexts[context].in_use))
        return SCE_NP_TROPHY_ERROR_INVALID_CONTEXT;
    if (PPU_MEM_UNLIKELY(!s_handles[handle].in_use))
        return SCE_NP_TROPHY_ERROR_INVALID_HANDLE;
    if (trophy_queue_completion(statusCb, context, arg) != CELL_OK) {
        s_contexts[context].registered = 0;
        return SCE_NP_TROPHY_ERROR_OUT_OF_MEMORY;
    }

    return CELL_OK;
}

s32 sceNpTrophyGetRequiredDiskSpace(SceNpTrophyContext context,
                                    SceNpTrophyHandle handle,
                                    u64* reqSpace, u64 options)
{
    (void)handle; (void)options;

    if (PPU_MEM_UNLIKELY(!TROPHY_LOAD_RLX32(&s_trophy_initialized)))
        return SCE_NP_TROPHY_ERROR_NOT_INITIALIZED;

    if (PPU_MEM_UNLIKELY(!trophy_valid_context(context)))
        return SCE_NP_TROPHY_ERROR_INVALID_CONTEXT;

    if (PPU_MEM_UNLIKELY(!reqSpace))
        return SCE_NP_TROPHY_ERROR_INVALID_ARGUMENT;
    reqSpace = GUEST_PTR(reqSpace, u64*);

    /* Typical trophy pack size. The guest is big-endian and reads this u64
     * back in BE order, so the value MUST be byte-swapped on write -- otherwise
     * a host-LE 0x100000 is read as 0x0010000000000000 (2^44). LBP feeds this
     * "required disk space" straight into its save-data free-space accounting
     * (sub_379EC0: errB = budget - usedKB - reqSpaceKB); a garbage 2^44 makes
     * errB underflow negative -> cellGame GameData check returns ERROR-B ->
     * boot bails. (Same LE-write class as the cellUserInfo fix.) */
    *reqSpace = ps3_bswap64((u64)(1024 * 1024)); /* 1 MB, big-endian */
    if (PPU_MEM_UNLIKELY(TROPHY_TRACE_PENDING()))
        return trophy_trace_required_space(context);
    return CELL_OK;
}

s32 sceNpTrophyGetGameInfo(SceNpTrophyContext context,
                           SceNpTrophyHandle handle,
                           SceNpTrophyGameDetails* details,
                           SceNpTrophyGameData* data)
{
    (void)handle;

    if (PPU_MEM_UNLIKELY(!TROPHY_LOAD_RLX32(&s_trophy_initialized)))
        return SCE_NP_TROPHY_ERROR_NOT_INITIALIZED;

    if (PPU_MEM_UNLIKELY(!trophy_valid_context(context)))
        return SCE_NP_TROPHY_ERROR_INVALID_CONTEXT;

    const TrophyContext* ctx = &s_contexts[context];
    if (PPU_MEM_UNLIKELY(!ctx->registered))
        return SCE_NP_TROPHY_ERROR_CONTEXT_NOT_REGISTERED;
    details = GUEST_PTR(details, SceNpTrophyGameDetails*);
    data = GUEST_PTR(data, SceNpTrophyGameData*);

    if (details) {
        memcpy(details, &k_default_trophy_game_details,
               sizeof(SceNpTrophyGameDetails));
    }

    if (data) {
        data->unlockedTrophies = trophy_count_unlocked(ctx);
        /* Count by grade would require per-trophy grade data;
         * return conservative estimates */
        data->unlockedPlatinum = 0;
        data->unlockedGold     = 0;
        data->unlockedSilver   = 0;
        data->unlockedBronze   = data->unlockedTrophies;
    }

    if (PPU_MEM_UNLIKELY(TROPHY_TRACE_PENDING()))
        return trophy_trace_game_info(context);
    return CELL_OK;
}

s32 sceNpTrophyGetTrophyInfo(SceNpTrophyContext context,
                             SceNpTrophyHandle handle,
                             SceNpTrophyId trophyId,
                             SceNpTrophyDetails* details,
                             SceNpTrophyData* data)
{
    (void)handle;

    if (PPU_MEM_UNLIKELY(!TROPHY_LOAD_RLX32(&s_trophy_initialized)))
        return SCE_NP_TROPHY_ERROR_NOT_INITIALIZED;

    if (PPU_MEM_UNLIKELY(!trophy_valid_context(context)))
        return SCE_NP_TROPHY_ERROR_INVALID_CONTEXT;

    const TrophyContext* ctx = &s_contexts[context];
    if (PPU_MEM_UNLIKELY(!ctx->registered))
        return SCE_NP_TROPHY_ERROR_CONTEXT_NOT_REGISTERED;

    if (PPU_MEM_UNLIKELY(trophyId < 0 ||
                         (u32)trophyId >= ctx->total_trophies))
        return SCE_NP_TROPHY_ERROR_INVALID_ARGUMENT;
    details = GUEST_PTR(details, SceNpTrophyDetails*);
    data = GUEST_PTR(data, SceNpTrophyData*);

    if (details) {
        memset(details, 0, sizeof(SceNpTrophyDetails));
        details->trophyId = (u32)trophyId;
        details->trophyGrade = SCE_NP_TROPHY_GRADE_BRONZE;
        memcpy(details->name, "Trophy ", 7);
        *trophy_put_u64(details->name + 7, (u32)trophyId) = '\0';
        memcpy(details->description, "Trophy #", 8);
        char* d = trophy_put_u64(details->description + 8, (u32)trophyId);
        memcpy(d, " description", sizeof(" description"));
        details->hidden = 0;
    }

    if (data) {
        trophy_zero16(data);
        data->trophyId = (u32)trophyId;
        data->unlocked = (u8)trophy_is_unlocked(ctx, (u32)trophyId);
        data->timestamp = ctx->unlock_time[trophyId];
    }

    return CELL_OK;
}

s32 sceNpTrophyUnlockTrophy(SceNpTrophyContext context,
                            SceNpTrophyHandle handle,
                            SceNpTrophyId trophyId,
                            SceNpTrophyId* platinumId)
{
    (void)handle;

    if (PPU_MEM_UNLIKELY(!TROPHY_LOAD_RLX32(&s_trophy_initialized)))
        return SCE_NP_TROPHY_ERROR_NOT_INITIALIZED;

    if (PPU_MEM_UNLIKELY(!trophy_valid_context(context)))
        return SCE_NP_TROPHY_ERROR_INVALID_CONTEXT;

    if (PPU_MEM_UNLIKELY(!s_contexts[context].registered))
        return SCE_NP_TROPHY_ERROR_CONTEXT_NOT_REGISTERED;

    if (PPU_MEM_UNLIKELY(trophyId < 0 ||
                         (u32)trophyId >= s_contexts[context].total_trophies))
        return SCE_NP_TROPHY_ERROR_INVALID_ARGUMENT;

    TrophyContext* ctx = &s_contexts[context];
    u32 tid = (u32)trophyId;
    u32 word = tid >> 5;
    u32 bit = 1u << (tid & 31u);
    if (PPU_MEM_UNLIKELY(ctx->unlocked_bits[word] & bit))
        return SCE_NP_TROPHY_ERROR_ALREADY_UNLOCKED;

    /* Unlock the trophy */
    ctx->unlocked_bits[word] |= bit;
    ctx->unlocked_count++;
    ctx->unlock_time[trophyId] = (u64)time(NULL);

    if (PPU_MEM_UNLIKELY(trophy_trace_on()))
        trophy_trace_unlocked(trophyId, context, ctx->commId.data);

    /* Save immediately */
    trophy_save(ctx);

    /* Check if all non-platinum trophies are unlocked -> platinum */
    if (platinumId) {
        vm_write32((u32)(uintptr_t)platinumId, (u32)SCE_NP_TROPHY_INVALID_TROPHY_ID);
        /* Simplified: don't auto-award platinum without grade info */
    }

    return CELL_OK;
}

static PPU_MEM_NOINLINE s32 trophy_write_unlock_state_slow(
    const TrophyContext* ctx, u32 flags_ea, u32 count_ea)
{
    const u32* bits = ctx->unlocked_bits;
    for (u32 w = 0; w < (SCE_NP_TROPHY_MAX_NUM_TROPHIES / 32); w++)
        vm_write32(flags_ea + w * 4u, bits[w]);
    vm_write32(count_ea, ctx->total_trophies);
    return CELL_OK;
}

s32 sceNpTrophyGetTrophyUnlockState(SceNpTrophyContext context,
                                    SceNpTrophyHandle handle,
                                    SceNpTrophyFlagArray* flags,
                                    u32* count)
{
    (void)handle;

    if (PPU_MEM_UNLIKELY(!TROPHY_LOAD_RLX32(&s_trophy_initialized)))
        return SCE_NP_TROPHY_ERROR_NOT_INITIALIZED;

    if (PPU_MEM_UNLIKELY(!trophy_valid_context(context)))
        return SCE_NP_TROPHY_ERROR_INVALID_CONTEXT;

    if (PPU_MEM_UNLIKELY(!s_contexts[context].registered))
        return SCE_NP_TROPHY_ERROR_CONTEXT_NOT_REGISTERED;

    if (PPU_MEM_UNLIKELY(!flags || !count))
        return SCE_NP_TROPHY_ERROR_INVALID_ARGUMENT;

    const TrophyContext* ctx = &s_contexts[context];
    u32 flags_ea = (u32)(uintptr_t)flags;
    u32 count_ea = (u32)(uintptr_t)count;
    if (TROPHY_LIKELY((g_ww_hi | (u32)g_resv_store_active) == 0u &&
                      !trophy_state_reserved(flags_ea, count_ea))) {
        const u32* bits = ctx->unlocked_bits;
        u8* dst = vm_ptr8(flags_ea);
        if (TROPHY_LIKELY((bits[0] | bits[1] | bits[2] | bits[3]) == 0u))
            trophy_zero16(dst);
        else
            trophy_store_be16(dst, bits);
        u32 total_be = ps3_bswap32(ctx->total_trophies);
        memcpy(vm_ptr8(count_ea), &total_be, sizeof(total_be));
        return CELL_OK;
    }
    return trophy_write_unlock_state_slow(ctx, flags_ea, count_ea);
}

static PPU_MEM_NOINLINE s32 trophy_progress_slow(s32 context, s32 pct, u32 pct_ea)
{
    vm_write32(pct_ea, (u32)pct);
    return trophy_trace_progress(context, pct);
}

s32 sceNpTrophyGetGameProgress(SceNpTrophyContext context,
                               SceNpTrophyHandle handle,
                               s32* percentage)
{
    (void)handle;

    if (PPU_MEM_UNLIKELY(!TROPHY_LOAD_RLX32(&s_trophy_initialized)))
        return SCE_NP_TROPHY_ERROR_NOT_INITIALIZED;

    if (PPU_MEM_UNLIKELY(!trophy_valid_context(context)))
        return SCE_NP_TROPHY_ERROR_INVALID_CONTEXT;

    if (PPU_MEM_UNLIKELY(!s_contexts[context].registered))
        return SCE_NP_TROPHY_ERROR_CONTEXT_NOT_REGISTERED;

    if (PPU_MEM_UNLIKELY(!percentage))
        return SCE_NP_TROPHY_ERROR_INVALID_ARGUMENT;

    u32 total = s_contexts[context].total_trophies;
    u32 unlocked = trophy_count_unlocked(&s_contexts[context]);

    s32 pct = 0;
    if (total > 0) {
        if (TROPHY_LIKELY(total == SCE_NP_TROPHY_MAX_NUM_TROPHIES))
            pct = (s32)((unlocked * 25u) >> 5);
        else
            pct = (s32)((unlocked * 100u) / total);
    }
    u32 pct_ea = GUEST_EA(percentage);
    if (PPU_MEM_UNLIKELY((g_ww_hi | (u32)g_resv_store_active) != 0u ||
                         ppu_mem_coh_maybe_(pct_ea) ||
                         TROPHY_TRACE_PENDING()))
        return trophy_progress_slow(context, pct, pct_ea);
    u32 pct_be = ps3_bswap32((u32)pct);
    memcpy(vm_ptr8(pct_ea), &pct_be, sizeof(pct_be));
    return CELL_OK;
}
