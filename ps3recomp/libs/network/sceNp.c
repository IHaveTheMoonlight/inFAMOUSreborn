/*
 * ps3recomp - sceNp HLE implementation
 *
 * Provides fake PSN identity so games can proceed through NP checks.
 * The username defaults to "PS3Player" but is configurable.
 */

#include "sceNp.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "../../runtime/ppu/ppu_memory.h"   /* vm_write*: guest EA -> host, byte-swapped */

/* Portable SIMD selection for fixed profile copies and teardown zeroing:
 * x86-64 SSE2/SSE4.1/AVX2, ARM64 NEON, or the portable word-wise fallback. */
#if (defined(__aarch64__) || defined(_M_ARM64)) && \
    (defined(__ARM_NEON) || defined(__ARM_NEON__) || defined(_M_ARM64))
#  if defined(_MSC_VER)
#    include <arm64_neon.h>
#  else
#    include <arm_neon.h>
#  endif
#  define NP_HAVE_NEON 1
#elif defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#  include <immintrin.h>
#  if defined(__AVX2__)
#    define NP_HAVE_AVX2 1
#  endif
#  if defined(__SSE2__) || defined(_M_X64) || \
      (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#    define NP_HAVE_SSE2 1
#  endif
#endif

#if defined(_MSC_VER)
#  define NP_NOINLINE __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
#  define NP_NOINLINE __attribute__((noinline))
#else
#  define NP_NOINLINE
#endif

static NP_NOINLINE void np_zero_bytes(void* dst, size_t n)
{
    uint8_t* p = (uint8_t*)dst;
#if defined(NP_HAVE_AVX2)
    {
        const __m256i z = _mm256_setzero_si256();
        while (n >= 32) {
            _mm256_storeu_si256((__m256i*)(void*)p, z);
            p += 32; n -= 32;
        }
    }
#endif
#if defined(NP_HAVE_SSE2)
    {
        const __m128i z = _mm_setzero_si128();
        while (n >= 16) {
            _mm_storeu_si128((__m128i*)(void*)p, z);
            p += 16; n -= 16;
        }
    }
#elif defined(NP_HAVE_NEON)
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

static NP_NOINLINE void np_copy_bytes(void* dst, const void* src, size_t n)
{
    uint8_t* d = (uint8_t*)dst;
    const uint8_t* s = (const uint8_t*)src;
#if defined(NP_HAVE_AVX2)
    while (n >= 32) {
        _mm256_storeu_si256((__m256i*)(void*)d,
                            _mm256_loadu_si256((const __m256i*)(const void*)s));
        d += 32; s += 32; n -= 32;
    }
#endif
#if defined(NP_HAVE_SSE2)
    while (n >= 16) {
        _mm_storeu_si128((__m128i*)(void*)d,
                         _mm_loadu_si128((const __m128i*)(const void*)s));
        d += 16; s += 16; n -= 16;
    }
#elif defined(NP_HAVE_NEON)
    while (n >= 16) {
        vst1q_u8(d, vld1q_u8(s));
        d += 16; s += 16; n -= 16;
    }
#else
    while (n >= 8) {
        uint64_t t;
        memcpy(&t, s, sizeof(t));
        memcpy(d, &t, sizeof(t));
        d += 8; s += 8; n -= 8;
    }
#endif
    if (n >= 8) {
        uint64_t t;
        memcpy(&t, s, sizeof(t));
        memcpy(d, &t, sizeof(t));
        d += 8; s += 8; n -= 8;
    }
    if (n >= 4) {
        uint32_t t;
        memcpy(&t, s, sizeof(t));
        memcpy(d, &t, sizeof(t));
        d += 4; s += 4; n -= 4;
    }
    if (n) memcpy(d, s, n);
}

#if defined(__GNUC__) || defined(__clang__)
#  define NP_LOAD_RLX32(p)    __atomic_load_n((p), __ATOMIC_RELAXED)
#  define NP_STORE_RLX32(p,v) __atomic_store_n((p), (v), __ATOMIC_RELAXED)
#else
#  define NP_LOAD_RLX32(p)    (*(const volatile int*)(p))
#  define NP_STORE_RLX32(p,v) (*(volatile int*)(p) = (int)(v))
#endif

/* Cached opt-in trace flag: PS3_VERBOSE truthy enables per-call logs. */
static int s_np_trace = -1;
static PPU_MEM_NOINLINE int np_trace_init_slow(void)
{
    const char* e = getenv("PS3_VERBOSE");
    int v = (e && e[0] && e[0] != '0') ? 1 : 0;
    NP_STORE_RLX32(&s_np_trace, v);
    return v;
}
static inline int np_trace_on(void)
{
    int v = NP_LOAD_RLX32(&s_np_trace);
    if (PPU_MEM_UNLIKELY(v < 0)) return np_trace_init_slow();
    return v;
}

/* Cold trace helpers keep formatting/code size out of the hot frames.  Each
 * re-checks the cached flag itself, so a hot path only tests the flag and
 * tail-calls the cold helper when tracing may be enabled. */
#define NP_TRACE_PENDING() (NP_LOAD_RLX32(&s_np_trace) != 0)

static PPU_MEM_NOINLINE void np_trace_init(u32 poolSize, const char* username)
{
    if (np_trace_on())
        printf("[sceNp] Init(poolSize=%u, username=\"%s\")\n",
               poolSize, username);
}
static PPU_MEM_NOINLINE void np_trace_term(void)
{
    if (np_trace_on())
        printf("[sceNp] Term()\n");
}
static PPU_MEM_NOINLINE s32 np_trace_identity(const char* op, s32 userId,
                                              const char* username)
{
    if (np_trace_on())
        printf("[sceNp] %s(user=%d) -> \"%s\"\n", op, userId, username);
    return CELL_OK;
}
static PPU_MEM_NOINLINE s32 np_trace_account_region(s32 userId)
{
    if (np_trace_on())
        printf("[sceNp] GetAccountRegion(user=%d) -> US\n", userId);
    return CELL_OK;
}
static PPU_MEM_NOINLINE s32 np_trace_account_age(s32 userId)
{
    if (np_trace_on())
        printf("[sceNp] GetAccountAge(user=%d) -> 25\n", userId);
    return CELL_OK;
}
static PPU_MEM_NOINLINE s32 np_trace_my_languages(void)
{
    if (np_trace_on())
        printf("[sceNp] GetMyLanguages() -> English\n");
    return CELL_OK;
}
static PPU_MEM_NOINLINE s32 np_trace_manager_status(void)
{
    if (np_trace_on())
        printf("[sceNp] ManagerGetStatus() -> OFFLINE\n");
    return CELL_OK;
}
static PPU_MEM_NOINLINE s32 np_trace_manager_register_callback(void)
{
    if (np_trace_on())
        printf("[sceNp] ManagerRegisterCallback()\n");
    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * Internal state
 * -----------------------------------------------------------------------*/

#define NP_DEFAULT_USERNAME "PS3Player"

static int  s_np_initialized = 0;
static int  s_score_initialized = 0;
static char s_fake_username[SCE_NP_ONLINEID_MAX_LENGTH + 1] = NP_DEFAULT_USERNAME;

/* Cached guest-facing templates so the identity getters are one memcpy. */
static SceNpOnlineId s_fake_online_id = { { NP_DEFAULT_USERNAME }, 0, { 0, 0, 0 } };
static SceNpId s_fake_np_id = {
    { { NP_DEFAULT_USERNAME }, 0, { 0, 0, 0 } }, { 0 }, { 0 }
};
static SceNpOnlineName s_fake_online_name = { NP_DEFAULT_USERNAME };
static SceNpUserInfo s_fake_user_info = {
    { { { NP_DEFAULT_USERNAME }, 0, { 0, 0, 0 } }, { 0 }, { 0 } },
    { NP_DEFAULT_USERNAME },
    { { 0 } }
};

/* ---------------------------------------------------------------------------
 * Configuration
 * -----------------------------------------------------------------------*/

void sceNpSetFakeUsername(const char* username)
{
    if (username) {
        const char* src = GUEST_PTR(username, const char*);
        if (src) {
            size_t n = strnlen(src, SCE_NP_ONLINEID_MAX_LENGTH);
            np_zero_bytes(s_fake_username, sizeof(s_fake_username));
            np_copy_bytes(s_fake_username, src, n);

            np_zero_bytes(&s_fake_online_id, sizeof(s_fake_online_id));
            np_copy_bytes(s_fake_online_id.data, s_fake_username, n);
            np_zero_bytes(&s_fake_np_id, sizeof(s_fake_np_id));
            np_copy_bytes(s_fake_np_id.handle.data, s_fake_username, n);
            np_zero_bytes(&s_fake_online_name, sizeof(s_fake_online_name));
            np_copy_bytes(s_fake_online_name.data, s_fake_username, n);
            np_zero_bytes(&s_fake_user_info, sizeof(s_fake_user_info));
            np_copy_bytes(s_fake_user_info.npId.handle.data, s_fake_username, n);
            np_copy_bytes(s_fake_user_info.onlineName.data, s_fake_username, n);
        }
    }
}

/* Build a fake NP ID from the current username */
static inline void np_build_fake_id(SceNpId* npId)
{
    memcpy(npId, &s_fake_np_id, sizeof(*npId));
}

/* ---------------------------------------------------------------------------
 * API implementations
 * -----------------------------------------------------------------------*/

s32 sceNpInit(u32 poolSize, void* poolPtr)
{
    (void)poolSize;
    (void)poolPtr;

    if (PPU_MEM_UNLIKELY(NP_TRACE_PENDING()))
        np_trace_init(poolSize, s_fake_username);

    if (NP_LOAD_RLX32(&s_np_initialized))
        return SCE_NP_ERROR_ALREADY_INITIALIZED;

    NP_STORE_RLX32(&s_np_initialized, 1);
    return CELL_OK;
}

s32 sceNpTerm(void)
{
    if (PPU_MEM_UNLIKELY(NP_TRACE_PENDING()))
        np_trace_term();

    if (!NP_LOAD_RLX32(&s_np_initialized))
        return SCE_NP_ERROR_NOT_INITIALIZED;

    NP_STORE_RLX32(&s_np_initialized, 0);
    return CELL_OK;
}

s32 sceNpGetNpId(s32 userId, SceNpId* npId)
{
    (void)userId;

    if (PPU_MEM_UNLIKELY(!NP_LOAD_RLX32(&s_np_initialized)))
        return SCE_NP_ERROR_NOT_INITIALIZED;

    if (PPU_MEM_UNLIKELY(!npId))
        return SCE_NP_ERROR_INVALID_ARGUMENT;
    npId = GUEST_PTR(npId, SceNpId*);

    np_build_fake_id(npId);
    if (PPU_MEM_UNLIKELY(NP_TRACE_PENDING()))
        return np_trace_identity("GetNpId", userId, s_fake_username);
    return CELL_OK;
}

s32 sceNpGetOnlineId(s32 userId, SceNpOnlineId* onlineId)
{
    (void)userId;

    if (PPU_MEM_UNLIKELY(!NP_LOAD_RLX32(&s_np_initialized)))
        return SCE_NP_ERROR_NOT_INITIALIZED;

    if (PPU_MEM_UNLIKELY(!onlineId))
        return SCE_NP_ERROR_INVALID_ARGUMENT;

    onlineId = GUEST_PTR(onlineId, SceNpOnlineId*);
    memcpy(onlineId, &s_fake_online_id, sizeof(*onlineId));

    if (PPU_MEM_UNLIKELY(NP_TRACE_PENDING()))
        return np_trace_identity("GetOnlineId", userId, s_fake_username);
    return CELL_OK;
}

s32 sceNpGetOnlineName(s32 userId, SceNpOnlineName* onlineName)
{
    (void)userId;

    if (PPU_MEM_UNLIKELY(!NP_LOAD_RLX32(&s_np_initialized)))
        return SCE_NP_ERROR_NOT_INITIALIZED;

    if (PPU_MEM_UNLIKELY(!onlineName))
        return SCE_NP_ERROR_INVALID_ARGUMENT;

    onlineName = GUEST_PTR(onlineName, SceNpOnlineName*);
    memcpy(onlineName, &s_fake_online_name, sizeof(*onlineName));

    if (PPU_MEM_UNLIKELY(NP_TRACE_PENDING()))
        return np_trace_identity("GetOnlineName", userId, s_fake_username);
    return CELL_OK;
}

s32 sceNpGetUserProfile(s32 userId, SceNpUserInfo* userInfo)
{
    (void)userId;

    if (PPU_MEM_UNLIKELY(!NP_LOAD_RLX32(&s_np_initialized)))
        return SCE_NP_ERROR_NOT_INITIALIZED;

    if (PPU_MEM_UNLIKELY(!userInfo))
        return SCE_NP_ERROR_INVALID_ARGUMENT;

    userInfo = GUEST_PTR(userInfo, SceNpUserInfo*);
    /* Cached profile template already carries the empty avatar URL. */
    memcpy(userInfo, &s_fake_user_info, sizeof(*userInfo));

    if (PPU_MEM_UNLIKELY(NP_TRACE_PENDING()))
        return np_trace_identity("GetUserProfile", userId, s_fake_username);
    return CELL_OK;
}

static PPU_MEM_NOINLINE s32 np_account_region_slow(s32 userId, u32 region_ea)
{
    vm_write32(region_ea, (u32)0x5553);
    return np_trace_account_region(userId);
}

static PPU_MEM_NOINLINE s32 np_account_age_slow(s32 userId, u32 age_ea)
{
    vm_write32(age_ea, 25);
    return np_trace_account_age(userId);
}

s32 sceNpGetAccountRegion(s32 userId, u32* region)
{
    (void)userId;

    if (PPU_MEM_UNLIKELY(!NP_LOAD_RLX32(&s_np_initialized)))
        return SCE_NP_ERROR_NOT_INITIALIZED;

    if (PPU_MEM_UNLIKELY(!region))
        return SCE_NP_ERROR_INVALID_ARGUMENT;

    /* Region: US (SCEA) = 0x5553 ('US') */
    u32 region_ea = (u32)(uintptr_t)region;
    if (PPU_MEM_UNLIKELY((g_ww_hi | (u32)g_resv_store_active) != 0u ||
                         ppu_mem_coh_maybe_(region_ea) ||
                         NP_TRACE_PENDING()))
        return np_account_region_slow(userId, region_ea);
    u32 region_be = ps3_bswap32(0x5553u);
    memcpy(vm_ptr8(region_ea), &region_be, sizeof(region_be));
    return CELL_OK;
}

s32 sceNpGetAccountAge(s32 userId, s32* age)
{
    (void)userId;

    if (PPU_MEM_UNLIKELY(!NP_LOAD_RLX32(&s_np_initialized)))
        return SCE_NP_ERROR_NOT_INITIALIZED;

    if (PPU_MEM_UNLIKELY(!age))
        return SCE_NP_ERROR_INVALID_ARGUMENT;

    u32 age_ea = (u32)(uintptr_t)age;
    if (PPU_MEM_UNLIKELY((g_ww_hi | (u32)g_resv_store_active) != 0u ||
                         ppu_mem_coh_maybe_(age_ea) ||
                         NP_TRACE_PENDING()))
        return np_account_age_slow(userId, age_ea);
    u32 age_be = ps3_bswap32(25u); /* default adult age */
    memcpy(vm_ptr8(age_ea), &age_be, sizeof(age_be));
    return CELL_OK;
}

static inline int np_range_reserved(u32 ea, u32 len)
{
#if defined(__ELF__) && (defined(__GNUC__) || defined(__clang__)) && !defined(SPU_COHERENCY_H)
    int armed = __atomic_load_n(&s_coh_armed, __ATOMIC_RELAXED);
    if (PPU_MEM_UNLIKELY(armed <= 0)) {
        if (PPU_MEM_UNLIKELY(armed < 0)) return 1;
        return 0;
    }
    if (PPU_MEM_UNLIKELY(ppu_mem_coh_bit_(ea))) return 1;
    if (((ea & 0x7Fu) + len) > 0x80u &&
        PPU_MEM_UNLIKELY(ppu_mem_coh_bit_(ea + (len - 1u)))) return 1;
    return 0;
#else
    if (ppu_mem_coh_maybe_(ea)) return 1;
    if (((ea & 0x7Fu) + len) > 0x80u)
        return ppu_mem_coh_maybe_(ea + (len - 1u));
    return 0;
#endif
}

static PPU_MEM_NOINLINE s32 np_languages_slow(u32 langs_ea)
{
    vm_write32(langs_ea + 0, SCE_NP_LANG_ENGLISH);
    vm_write32(langs_ea + 4, 0);
    vm_write32(langs_ea + 8, 0);
    return np_trace_my_languages();
}

s32 sceNpGetMyLanguages(SceNpMyLanguages* langs)
{
    if (PPU_MEM_UNLIKELY(!NP_LOAD_RLX32(&s_np_initialized)))
        return SCE_NP_ERROR_NOT_INITIALIZED;

    if (PPU_MEM_UNLIKELY(!langs))
        return SCE_NP_ERROR_INVALID_ARGUMENT;

    u32 langs_ea = (u32)(uintptr_t)langs;
    if (PPU_MEM_UNLIKELY((g_ww_hi | (u32)g_resv_store_active) != 0u ||
                         np_range_reserved(langs_ea, 12u) ||
                         NP_TRACE_PENDING()))
        return np_languages_slow(langs_ea);

    u8* dst = vm_ptr8(langs_ea);
    u32 lang_be = ps3_bswap32(SCE_NP_LANG_ENGLISH);
    memcpy(dst, &lang_be, 4);
    memset(dst + 4, 0, 8);
    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * NP Manager (sign-in state)
 *
 * The toolkit runs with a fake local profile but no live PSN connection. So the
 * manager reports OFFLINE — games gate their online flows on GetStatus and skip
 * them cleanly — while the identity getters still hand back the fake account,
 * matching how NP behaves on a real signed-in-but-disconnected console.
 * Imported by most online-capable titles.
 * -----------------------------------------------------------------------*/

static SceNpManagerCallback s_npmgr_cb = NULL;
static void*                s_npmgr_cb_arg = NULL;

static PPU_MEM_NOINLINE s32 np_manager_status_slow(u32 status_ea)
{
    vm_write32(status_ea, (uint32_t)SCE_NP_MANAGER_STATUS_OFFLINE);
    return np_trace_manager_status();
}

s32 sceNpManagerGetStatus(s32* status)
{
    if (PPU_MEM_UNLIKELY(!NP_LOAD_RLX32(&s_np_initialized)))
        return SCE_NP_ERROR_NOT_INITIALIZED;
    if (PPU_MEM_UNLIKELY(!status))
        return SCE_NP_ERROR_INVALID_ARGUMENT;
    /* `status` is a GUEST address -- the HLE ABI adapter passes pointer
     * parameters straight through as guest values, so dereferencing one
     * writes to whatever host address shares that number. Same trap as
     * cellGcmSys had. Tokyo Jungle calls this during its online init. */
    u32 status_ea = (uint32_t)(uintptr_t)status;
    if (PPU_MEM_UNLIKELY((g_ww_hi | (u32)g_resv_store_active) != 0u ||
                         ppu_mem_coh_maybe_(status_ea) ||
                         NP_TRACE_PENDING()))
        return np_manager_status_slow(status_ea);
    u32 off_be = ps3_bswap32((uint32_t)SCE_NP_MANAGER_STATUS_OFFLINE);
    memcpy(vm_ptr8(status_ea), &off_be, sizeof(off_be));
    return CELL_OK;
}

s32 sceNpManagerRegisterCallback(SceNpManagerCallback callback, void* arg)
{
    if (PPU_MEM_UNLIKELY(!NP_LOAD_RLX32(&s_np_initialized)))
        return SCE_NP_ERROR_NOT_INITIALIZED;
    /* Stored for bookkeeping; we never transition online so never fire it. */
    s_npmgr_cb     = callback;
    s_npmgr_cb_arg = arg;
    if (PPU_MEM_UNLIKELY(NP_TRACE_PENDING()))
        return np_trace_manager_register_callback();
    return CELL_OK;
}

s32 sceNpManagerUnregisterCallback(void)
{
    s_npmgr_cb     = NULL;
    s_npmgr_cb_arg = NULL;
    return CELL_OK;
}

/* Identity getters: reuse the fake-profile implementations (offline-with-account). */
s32 sceNpManagerGetNpId(SceNpId* npId)               { return sceNpGetNpId(0, npId); }
s32 sceNpManagerGetOnlineId(SceNpOnlineId* onlineId) { return sceNpGetOnlineId(0, onlineId); }
s32 sceNpManagerGetOnlineName(SceNpOnlineName* name) { return sceNpGetOnlineName(0, name); }
s32 sceNpManagerGetAccountAge(s32* age)              { return sceNpGetAccountAge(0, age); }

/* Score setup is local even while the NP manager is offline. Games may
 * initialize it before starting the worker that decides whether to use PSN. */
s32 sceNpScoreInit(void)
{
    if (NP_LOAD_RLX32(&s_score_initialized))
        return SCE_NP_COMMUNITY_ERROR_ALREADY_INITIALIZED;
    if (!NP_LOAD_RLX32(&s_np_initialized))
        return SCE_NP_ERROR_NOT_INITIALIZED;
    NP_STORE_RLX32(&s_score_initialized, 1);
    return CELL_OK;
}

s32 sceNpScoreTerm(void)
{
    if (!NP_LOAD_RLX32(&s_score_initialized))
        return SCE_NP_COMMUNITY_ERROR_NOT_INITIALIZED;
    if (!NP_LOAD_RLX32(&s_np_initialized))
        return SCE_NP_ERROR_NOT_INITIALIZED;
    NP_STORE_RLX32(&s_score_initialized, 0);
    return CELL_OK;
}
