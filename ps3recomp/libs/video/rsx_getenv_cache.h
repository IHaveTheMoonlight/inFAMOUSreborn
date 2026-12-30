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
#  define RSX_GETENV_LIKELY(x)   (x)
#  define RSX_GETENV_UNLIKELY(x) (x)
static RSX_GETENV_INLINE const char* rsx_env_load_key(const char* volatile* p)
{
    return *p;
}
static RSX_GETENV_INLINE void rsx_env_acquire_fence(void)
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
#  if defined(__GNUC__) || defined(__clang__)
#    define RSX_GETENV_LIKELY(x)   __builtin_expect(!!(x), 1)
#    define RSX_GETENV_UNLIKELY(x) __builtin_expect(!!(x), 0)
#  else
#    define RSX_GETENV_LIKELY(x)   (x)
#    define RSX_GETENV_UNLIKELY(x) (x)
#  endif
static RSX_GETENV_INLINE const char* rsx_env_load_key(const char* volatile* p)
{
    return __atomic_load_n(p, __ATOMIC_RELAXED);
}
static RSX_GETENV_INLINE void rsx_env_acquire_fence(void)
{
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
}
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

static RSX_GETENV_INLINE char* rsx_cached_getenv(const char* name)
{
    enum { N = 1024 };
    struct RsxEnvEntry {
        const char* volatile key;   /* 0 empty, 1 filling, else literal address */
        char* val;
    };
    static struct RsxEnvEntry s_entries[N];   /* zero-initialised, no lazy-init branch */
    const uintptr_t h = ((uintptr_t)name >> 2) * (uintptr_t)2654435761u;
    unsigned k = (unsigned)h & (N - 1u);
    for (unsigned remaining = N; remaining != 0; remaining--) {
        struct RsxEnvEntry* const e = &s_entries[k];
        const char* const kk = rsx_env_load_key(&e->key);
        if (RSX_GETENV_LIKELY(kk == name)) {
            rsx_env_acquire_fence();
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
        k = (k + 1u) & (N - 1u);
    }
    return (getenv)(name);
}
#define getenv(n) rsx_cached_getenv(n)

#endif
