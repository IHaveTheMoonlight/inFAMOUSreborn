/*
 * ps3recomp - cached getenv() for the RSX hot paths (2026-10-04).
 *
 * The renderer reads its debug switches with getenv() from per-draw and even
 * per-vertex code. On Windows every getenv() takes the CRT environment lock and
 * scans the whole block; with ~10,000 draws per frame (inFamous) that is tens of
 * thousands of locked scans a frame. Every call site passes a string LITERAL, so
 * the literal's address is a stable key: look each one up once and remember it.
 * The environment is not modified at run time. Include AFTER <stdlib.h>.
 * Calls with a computed (non-literal) name must use (getenv)(name) explicitly.
 */
#ifndef PS3RECOMP_RSX_GETENV_CACHE_H
#define PS3RECOMP_RSX_GETENV_CACHE_H
#include <stdlib.h>
#include <stdint.h>

#if defined(_MSC_VER)
#  include <intrin.h>
#  define RSX_GETENV_INLINE __forceinline
#  define RSX_GETENV_NOINLINE __declspec(noinline)
#  define RSX_GETENV_ALIGN __declspec(align(64))
#  define RSX_GETENV_LIKELY(x)   (x)
#  define RSX_GETENV_UNLIKELY(x) (x)
static RSX_GETENV_INLINE const char* rsx_env_load_key(const char* volatile* p)
{
    return *p;
}
static RSX_GETENV_INLINE void rsx_env_acquire_after_load(void)
{
    _ReadBarrier();
}
static RSX_GETENV_INLINE int rsx_env_cas_key(const char* volatile* p,
                                             const char* expected, const char* desired)
{
    return _InterlockedCompareExchangePointer((void* volatile*)p, (void*)desired,
                                              (void*)expected) == (void*)expected;
}
static RSX_GETENV_INLINE void rsx_env_store_key(const char* volatile* p, const char* v)
{
    _WriteBarrier();
    *p = v;
}
#else
#  define RSX_GETENV_INLINE inline __attribute__((always_inline))
#  define RSX_GETENV_NOINLINE __attribute__((noinline, cold, unused))
#  define RSX_GETENV_ALIGN __attribute__((aligned(64)))
#  if defined(__GNUC__) || defined(__clang__)
#    define RSX_GETENV_LIKELY(x)   __builtin_expect(!!(x), 1)
#    define RSX_GETENV_UNLIKELY(x) __builtin_expect(!!(x), 0)
#  else
#    define RSX_GETENV_LIKELY(x)   (x)
#    define RSX_GETENV_UNLIKELY(x) (x)
#  endif
static RSX_GETENV_INLINE const char* rsx_env_load_key(const char* volatile* p)
{
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
}
static RSX_GETENV_INLINE void rsx_env_acquire_after_load(void) {}
static RSX_GETENV_INLINE int rsx_env_cas_key(const char* volatile* p,
                                             const char* expected, const char* desired)
{
    return __atomic_compare_exchange_n(p, &expected, desired, 0,
                                       __ATOMIC_ACQ_REL, __ATOMIC_RELAXED);
}
static RSX_GETENV_INLINE void rsx_env_store_key(const char* volatile* p, const char* v)
{
    __atomic_store_n(p, v, __ATOMIC_RELEASE);
}
#endif

enum { RSX_GETENV_CACHE_SIZE = 1024 };
struct RsxEnvEntry {
    const char* volatile key;   /* 0 empty, 1 filling, else literal address */
    char* val;
};
typedef struct RsxEnvEntry RsxEnvEntry;
/* Zero-initialised, no lazy-init branch; per-TU static (internal linkage) and
 * cache-line aligned so the first probe never straddles a line. */
static RSX_GETENV_ALIGN RsxEnvEntry rsx_env_entries[RSX_GETENV_CACHE_SIZE];

/* Cold path: collision probing, first fill, or a full table. Kept out of line
 * so the per-call-site inline probe stays tiny; the hash is recomputed here
 * rather than passed from the hot probe. */
static RSX_GETENV_NOINLINE char* rsx_env_lookup_slow(const char* name)
{
    const unsigned mask = RSX_GETENV_CACHE_SIZE - 1u;
    const unsigned start = ((uint32_t)(uintptr_t)name * UINT32_C(2654435761)) >> 22;
    unsigned k = start;
    do {
        struct RsxEnvEntry* const e = &rsx_env_entries[k];
        const char* const kk = rsx_env_load_key(&e->key);
        if (RSX_GETENV_LIKELY(kk == name)) {
            rsx_env_acquire_after_load();
            return e->val;
        }
        if (RSX_GETENV_UNLIKELY(!kk)) {
            char* const v = (getenv)(name);
            if (rsx_env_cas_key(&e->key, (const char*)0, (const char*)1)) {
                e->val = v;
                rsx_env_store_key(&e->key, name);
            }
            return v;
        }
        if (RSX_GETENV_UNLIKELY(kk == (const char*)1))
            return (getenv)(name);   /* slot being filled by another thread */
        k = (k + 1u) & mask;
    } while (k != start);
    return (getenv)(name);
}

static RSX_GETENV_INLINE char* rsx_cached_getenv(const char* name)
{
    /* Multiplicative hash over the pointer, using the high product bits:
     * string literals in a translation unit sit close together, so mixing the
     * address spreads them much better than the low 10 address bits. */
    const uint32_t h = (uint32_t)(uintptr_t)name * UINT32_C(2654435761);
    /* Top 10 product bits scaled to the 16-byte entry stride: one AND off the
     * shifted product addresses the entry with no extra shift/multiply. */
    const unsigned off = (unsigned)((h >> 18) & UINT32_C(0x3FF0));
    struct RsxEnvEntry* const e = (struct RsxEnvEntry*)((char*)rsx_env_entries + off);
    const char* const kk = rsx_env_load_key(&e->key);
    if (RSX_GETENV_LIKELY(kk == name)) {
        rsx_env_acquire_after_load();
        return e->val;
    }
    return rsx_env_lookup_slow(name);
}
#define getenv(n) rsx_cached_getenv(n)

#endif
