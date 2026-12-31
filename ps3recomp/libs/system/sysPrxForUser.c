/*
 * ps3recomp - sysPrxForUser HLE implementation
 *
 * Real host-backed implementation: lwmutex uses CRITICAL_SECTION/pthread_mutex,
 * lwcond uses CONDITION_VARIABLE/pthread_cond, threads use CreateThread/pthread.
 * Heap uses standard malloc with tracking.
 */

#include "sysPrxForUser.h"
#include <ps3emu/guest_call.h>
#include "../../runtime/ppu/ppu_memory.h"   /* vm_base, vm_write32: translate + byte-swap */
#include "../../runtime/ps3_log.h"          /* ps3_log_verbose: gate high-volume diagnostics */
#include <stdio.h>
#include <stdarg.h>
#include <string.h>
#include <stdlib.h>
#include <ctype.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <pthread.h>
#include <unistd.h>
#include <sched.h>
#include <errno.h>   /* ETIMEDOUT: its value differs per host, so never inline it */
#endif

#ifdef _MSC_VER
#define HLE_SYS_NOINLINE    __declspec(noinline)
#define HLE_SYS_FORCEINLINE __forceinline
#define HLE_SYS_COLD
#define HLE_SYS_ALIGN64     __declspec(align(64))
#define HLE_SYS_NOSTACKPROTECTOR
#else
#define HLE_SYS_NOINLINE    __attribute__((noinline))
#define HLE_SYS_FORCEINLINE __attribute__((always_inline)) inline
#define HLE_SYS_COLD        __attribute__((cold))
#define HLE_SYS_ALIGN64     __attribute__((aligned(64)))
#ifdef __has_attribute
#if __has_attribute(no_stack_protector)
#define HLE_SYS_NOSTACKPROTECTOR __attribute__((no_stack_protector))
#endif
#endif
#ifndef HLE_SYS_NOSTACKPROTECTOR
#define HLE_SYS_NOSTACKPROTECTOR
#endif
#endif

/* Portable SIMD for the small honoured memcpy/memset kernels. Every target
 * has a plain word-wise fallback, so non-SSE/NEON/MSVC builds stay identical. */
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#  define HLE_SYS_HAVE_NEON 1
#  include <arm_neon.h>
#elif defined(__SSE2__) || defined(_M_X64) || \
      (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#  define HLE_SYS_HAVE_SSE2 1
#  include <emmintrin.h>
#endif

/* Keep ps3_log_verbose's lazy getenv/isatty init out of every hot entry point.
 * The header's function-local cache is still used, but only through this one
 * cold initializer instead of being re-inlined at each call site. */
static int32_t s_hle_verbose = -1;
static HLE_SYS_NOINLINE HLE_SYS_COLD int hle_verbose_init(void)
{
    int v = ps3_log_verbose();
    __atomic_store_n(&s_hle_verbose, v, __ATOMIC_RELAXED);
    return v;
}
static inline int hle_verbose(void)
{
    int32_t v = __atomic_load_n(&s_hle_verbose, __ATOMIC_RELAXED);
    if (__builtin_expect(v < 0, 0)) return hle_verbose_init();
    return v;
}

/* ---------------------------------------------------------------------------
 * Internal: Lightweight mutex table
 * -----------------------------------------------------------------------*/
#define MAX_LWMUTEX 256

typedef struct {
    _Alignas(64) int in_use;
    int recursive;
    char name[8];
#ifdef _WIN32
    CRITICAL_SECTION cs;
#else
    pthread_mutex_t mtx;
#endif
} LwMutexSlot;

static LwMutexSlot s_lwmutex[MAX_LWMUTEX];
static u32 s_lwmutex_next = 0;

/* Guards slot allocation in the create paths now that guest threads are
 * real host threads. Lock/unlock/signal stay lock-free: they only touch
 * the slot the caller already owns. */
#ifdef _WIN32
static HLE_SYS_ALIGN64 SRWLOCK s_slot_lock = SRWLOCK_INIT;
static HLE_SYS_FORCEINLINE void slot_lock(void)   { AcquireSRWLockExclusive(&s_slot_lock); }
static HLE_SYS_FORCEINLINE void slot_unlock(void) { ReleaseSRWLockExclusive(&s_slot_lock); }
#else
static HLE_SYS_ALIGN64 pthread_mutex_t s_slot_lock = PTHREAD_MUTEX_INITIALIZER;
static HLE_SYS_FORCEINLINE void slot_lock(void)   { pthread_mutex_lock(&s_slot_lock); }
static HLE_SYS_FORCEINLINE void slot_unlock(void) { pthread_mutex_unlock(&s_slot_lock); }
#endif

/* Reset all lwmutex/lwcond state — call before CRT redirect to game main */
void sys_lwmutex_reset_all(void)
{
    for (u32 i = 0; i < MAX_LWMUTEX; i++) {
        if (s_lwmutex[i].in_use) {
#ifdef _WIN32
            DeleteCriticalSection(&s_lwmutex[i].cs);
#else
            pthread_mutex_destroy(&s_lwmutex[i].mtx);
#endif
        }
    }
    memset(s_lwmutex, 0, sizeof(s_lwmutex));
    s_lwmutex_next = 0;
}

/* ---------------------------------------------------------------------------
 * Internal: Lightweight cond table
 * -----------------------------------------------------------------------*/
#define MAX_LWCOND 256

typedef struct {
    _Alignas(64) int in_use;
    u32 lwmutex_id; /* index into s_lwmutex */
#ifdef _WIN32
    CONDITION_VARIABLE cv;
#else
    pthread_cond_t cv;
#endif
} LwCondSlot;

static LwCondSlot s_lwcond[MAX_LWCOND];
static u32 s_lwcond_next = 0;

/* ---------------------------------------------------------------------------
 * Internal: Heap table
 * -----------------------------------------------------------------------*/
#define MAX_HEAPS 16

typedef struct {
    int in_use;
    u32 id;
} HeapSlot;

static HeapSlot s_heaps[MAX_HEAPS];
static u32 s_next_heap_id = 1;

/* ---------------------------------------------------------------------------
 * Thread management
 *
 * Thread functions (sys_ppu_thread_create, _exit, _join, _detach, _get_id,
 * _yield) are implemented in runtime/syscalls/sys_ppu_thread.c to avoid
 * duplication. They are declared in sysPrxForUser.h and linked from the
 * syscall implementation.
 * -----------------------------------------------------------------------*/

/* ---------------------------------------------------------------------------
 * Process management
 * -----------------------------------------------------------------------*/

/* The status the guest asked to exit with, published before the host exit()
 * runs. exit() gives its argument to _exit and to nothing else -- an atexit
 * handler cannot read it -- so without this the only place a guest's chosen
 * status is visible is the process's own exit code. That forces a harness to
 * exit with the guest's status rather than with its own verdict about the run,
 * and makes "the guest asked for 0" indistinguishable from "the harness fell
 * through and returned 0". Written before any of the diagnostic detours below,
 * so a parked or held exit still records what was asked for. */
int g_sys_process_exit_called = 0;
s32 g_sys_process_exit_code   = 0;

void sys_process_exit(s32 exitcode)
{
    g_sys_process_exit_code   = exitcode;
    g_sys_process_exit_called = 1;
    printf("[sysPrxForUser] sys_process_exit(code=%d)\n", exitcode);
#ifdef _WIN32
    /* The RSX present thread runs at ~60Hz; a title that finishes in a few ms
     * would tear down before the first frame is ever presented. Hold
     * indefinitely with CELLMARK_HOLD so the last rendered frame is
     * visible / capturable. */
    if (getenv("CELLMARK_HOLD")) { for (;;) Sleep(1000); }
#endif
    /* YDKJ_NOEXIT (diagnostic): the title self-exits after ~2 frames on a
     * teardown assert triggered by incomplete SPU/SPURS state (a timing race).
     * Ignoring the exit on the calling thread lets the render loop keep running
     * so we can see whether sustained execution produces on-screen content. */
    if (getenv("YDKJ_NOEXIT")) {
        printf("[sysPrxForUser] sys_process_exit IGNORED (YDKJ_NOEXIT) -- parking thread\n");
        fflush(stdout);
        for (;;) {
#ifdef _WIN32
            Sleep(1000);
#else
            struct timespec ts = {1,0}; nanosleep(&ts,0);
#endif
        }
    }
    exit(exitcode);
}

s32 sys_process_getpid(void)
{
    return 1001;
}

s32 sys_process_get_number_of_object(u32 object_type, u32* count)
{
    (void)object_type;
    if (count) vm_write32((u32)(uintptr_t)count, 0);
    return CELL_OK;
}

s32 sys_process_is_spu_lock_line_reservation_address(u32 addr, u64 flags)
{
    (void)addr; (void)flags;
    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * String/memory functions
 * -----------------------------------------------------------------------*/

/* libsre and other system PRXs reach these sysPrxForUser CRT shims through
 * ps3_hle_call, which forwards the raw GUEST effective address in the arg
 * registers. Translate guest EA -> host pointer (vm_base + 32-bit EA; guest
 * NULL stays NULL) before touching memory. The title itself inlines its own
 * memcpy/memset/str*, so this path first appears once the real libsre is
 * loaded -- without translation memset(guest_ea, ...) writes to a bare host
 * address and AVs (observed: _sys_memset write fault during SPURS init). */
extern u8* vm_base;
static inline void* yz_g2h(const void* g)
{
    u32 ea = (u32)(uintptr_t)g;
    return ea ? (void*)(vm_base + ea) : (void*)0;
}
/* Translate a guest argument the caller has already checked non-NULL. */
static inline void* yz_g2h_nn(const void* g)
{
    return (void*)(vm_base + (u32)(uintptr_t)g);
}

/* Guest-aware printf core: the varargs reach us as raw 64-bit register values
 * (the generic HLE adapter forwards gpr3..10), so a %s argument is a GUEST
 * effective address -- passing it straight to the host vprintf derefs it as a
 * host pointer and AVs (observed crashing the libspurs assert printer on the
 * "handler.c" filename). Walk the (already host-translated) format and emit each
 * conversion via the host snprintf, but translate %s args through vm_base. */
static int yz_format(char* out, size_t cap, const char* fmt, va_list ap)
{
    extern u8* vm_base;
    size_t p = 0;
    if (!fmt) { if (cap) out[0] = 0; return 0; }
    while (*fmt && p + 1 < cap) {
        if (*fmt != '%') { out[p++] = *fmt++; continue; }
        char spec[40]; int si = 0; spec[si++] = *fmt++;          /* '%' */
        while (*fmt && strchr("-+ #0123456789.*lhLqjzt", *fmt) && si < 38) spec[si++] = *fmt++;
        char c = *fmt ? *fmt++ : 0; spec[si++] = c; spec[si] = 0;
        char tmp[1024]; int n = 0;
        if (c == '%') { out[p++] = '%'; continue; }
        else if (c == 's') {
            u32 g = (u32)va_arg(ap, unsigned long long);
            const char* hs = g ? (const char*)(vm_base + g) : "(null)";
            n = snprintf(tmp, sizeof tmp, spec, hs);
        } else if (c == 'c') {
            int v = (int)va_arg(ap, unsigned long long); n = snprintf(tmp, sizeof tmp, spec, v);
        } else if (c == 'p') {
            u32 v = (u32)va_arg(ap, unsigned long long); n = snprintf(tmp, sizeof tmp, "0x%08X", v);
        } else if (c == 'f' || c == 'F' || c == 'g' || c == 'G' || c == 'e' || c == 'E') {
            union { unsigned long long u; double d; } u; u.u = va_arg(ap, unsigned long long);
            n = snprintf(tmp, sizeof tmp, spec, u.d);
        } else if (c) {
            unsigned long long v = va_arg(ap, unsigned long long);
            if (strstr(spec, "ll") || strstr(spec, "q")) n = snprintf(tmp, sizeof tmp, spec, (long long)v);
            else n = snprintf(tmp, sizeof tmp, spec, (int)v);
        }
        for (int k = 0; k < n && p + 1 < cap; k++) out[p++] = tmp[k];
    }
    out[p] = 0;
    return (int)p;
}

s32 _sys_printf(const char* fmt, ...)
{
    va_list ap; va_start(ap, fmt);
    char buf[2048];
    int ret = yz_format(buf, sizeof buf, (const char*)yz_g2h(fmt), ap);
    va_end(ap);
    printf("[PS3] %s", buf);
    return ret;
}

/* The abort half of the Cell SDK's internal assertion macro. Every one of its
 * 80 call sites in libsre is the same two-instruction pair: _sys_printf with
 * the "PS3 SDK INTERNAL ASSERTION FAILURE" format, then this with a short
 * message -- "Aborted.", or "The SPURS is aborted." when SPURS is the one
 * giving up. One argument, a guest pointer to that message.
 *
 * It is not noreturn. The compiler emits an ordinary return sequence after
 * each call, because on retail hardware with no debugger attached the trap is
 * taken, ignored, and the caller unwinds itself -- which is why a title whose
 * SPURS has aborted goes on to walk its own call chain, print it, and exit the
 * thread rather than stopping here.
 *
 * So printing the message and returning is the faithful behaviour, not a stub
 * standing in for something better. What it changes is that the abort is
 * legible: without it the call is an unresolved NID answering CELL_ENOSYS in a
 * trace, three lines after the assertion text that explains it, with nothing
 * connecting the two. */
s32 _sys_trap_process(const char* msg)
{
    const char* m = (const char*)yz_g2h(msg);
    printf("[PS3] %s", m ? m : "(trap)\n");
    return CELL_OK;
}

s32 _sys_sprintf(char* buf, const char* fmt, ...)
{
    va_list ap; va_start(ap, fmt);
    int ret = yz_format((char*)yz_g2h(buf), 0x10000, (const char*)yz_g2h(fmt), ap);
    va_end(ap);
    return ret;
}

s32 _sys_snprintf(char* buf, u32 size, const char* fmt, ...)
{
    va_list ap; va_start(ap, fmt);
    int ret = yz_format((char*)yz_g2h(buf), size ? size : 1, (const char*)yz_g2h(fmt), ap);
    va_end(ap);
    return ret;
}

s32 _sys_strlen(const char* str)
{
    u32 ea = (u32)(uintptr_t)str;
    if (__builtin_expect(!ea, 0)) return 0;
    return (s32)strlen((const char*)(vm_base + ea));
}

s32 _sys_strncpy(char* dst, const char* src, u32 size)
{
    if (!dst || !src) return CELL_EFAULT;
    char* d = (char*)yz_g2h_nn(dst); const char* s = (const char*)yz_g2h_nn(src);
    strncpy(d, s, size);
    return CELL_OK;
}

s32 _sys_strcat(char* dst, const char* src)
{
    if (!dst || !src) return CELL_EFAULT;
    char* d = (char*)yz_g2h_nn(dst); const char* s = (const char*)yz_g2h_nn(src);
    strcat(d, s);
    return CELL_OK;
}

s32 _sys_strcmp(const char* s1, const char* s2)
{
    if (!s1 || !s2) return -1;
    const char* a = (const char*)yz_g2h_nn(s1); const char* b = (const char*)yz_g2h_nn(s2);
    return strcmp(a, b);
}

/* Returns the destination GUEST pointer (callers such as cellSpurs use the
 * return value), not the host pointer. */
char* _sys_strcpy(char* dst, const char* src)
{
    if (dst && src) {
        char* d = (char*)yz_g2h_nn(dst); const char* s = (const char*)yz_g2h_nn(src);
        strcpy(d, s);
    }
    return dst;
}

char* _sys_strncat(char* dst, const char* src, u32 size)
{
    if (dst && src) {
        char* d = (char*)yz_g2h_nn(dst); const char* s = (const char*)yz_g2h_nn(src);
        strncat(d, s, size);
    }
    return dst;
}

s32 _sys_strncmp(const char* s1, const char* s2, u32 size)
{
    if (!s1 || !s2) return -1;
    const char* a = (const char*)yz_g2h_nn(s1); const char* b = (const char*)yz_g2h_nn(s2);
    return strncmp(a, b, size);
}

/* v31j: HLE memset/memcpy write guest memory like a PPU store: keep VM_WRITE_COH's contract
 * (lock-line lock + reservation-lost notify on reserved lines) and DEP_TRACE them (kind 6).
 * The v31i freeze trace showed a WWS dependency counter rolled BACK UP mid-batch
 * (0x23 -> 0x2B, 0x28 -> 0x2C) by a writer invisible to every other hook. */
extern uint8_t* vm_base;
extern int  spu_coh_is_reserved(uint32_t);
extern void spu_coh_notify_write(uint32_t);
extern void spu_lockline_lock(void);
extern void spu_lockline_unlock(void);
extern int  dep_trace_on(void);
extern void dep_note_span(uint32_t, const uint8_t*, const uint8_t*, uint32_t, uint32_t, uint32_t, uint32_t);
extern volatile int s_coh_armed;
extern unsigned char s_coh_bitmap[];

extern unsigned char g_rsx_watch_pg[];
extern void rsx_watch_on_write(uint32_t, uint32_t);

static int s_hle_dep_on = -1;
static HLE_SYS_NOINLINE HLE_SYS_COLD int hle_dep_trace_init(void)
{
    int v = dep_trace_on();
    __atomic_store_n(&s_hle_dep_on, v, __ATOMIC_RELAXED);
    return v;
}
static inline int hle_dep_trace_on(void)
{
    int v = __atomic_load_n(&s_hle_dep_on, __ATOMIC_RELAXED);
    if (__builtin_expect(v < 0, 0)) return hle_dep_trace_init();
    return v;
}

/* Multi-byte bitmap scans stay out of the copy/memset fast path so the common
 * one-byte (8-line / 1 KiB) case needs no extra callee-saved registers. */
static HLE_SYS_NOINLINE HLE_SYS_COLD int hle_span_reserved_wide(uint32_t b0, uint32_t b1,
                                                               uint32_t l0, uint32_t l1)
{
    if (s_coh_bitmap[b0] & (0xFFu << (l0 & 7u))) return 1;
    uint32_t b = b0 + 1u;
    while (b + 8u <= b1) {
        uint64_t w;
        memcpy(&w, s_coh_bitmap + b, 8);
        if (w) return 1;
        b += 8u;
    }
    for (; b < b1; b++) {
        if (s_coh_bitmap[b]) return 1;
    }
    if (s_coh_bitmap[b1] & ((1u << ((l1 & 7u) + 1u)) - 1u)) return 1;
    return 0;
}

static inline int hle_span_any_reserved(uint32_t ea, uint32_t size)
{
    if (__builtin_expect(!s_coh_armed, 0)) return 0;
    uint32_t l0 = ea >> 7;
    uint64_t end_ea = (uint64_t)ea + size - 1u;
    uint32_t l1 = (end_ea < 0x100000000ULL) ? (uint32_t)(end_ea >> 7) : ((1u << 25) - 1u);
    uint32_t b0 = l0 >> 3, b1 = l1 >> 3;
    if (__builtin_expect(b0 == b1, 1)) {
        uint8_t byte = s_coh_bitmap[b0];
        if (!byte) return 0;
        uint32_t mask = ((1u << (l1 - l0 + 1u)) - 1u) << (l0 & 7u);
        return (byte & mask) != 0;
    }
    return hle_span_reserved_wide(b0, b1, l0, l1);
}

/* Wide (multi-page) scan is cold: small copies usually stay within one 4 KiB
 * page, where the single byte test below is the whole hook. */
static HLE_SYS_NOINLINE HLE_SYS_COLD void hle_rsx_watch_span_wide(uint32_t ea, uint32_t size,
                                                                 uint32_t p0, uint32_t p1_raw)
{
    const u32 p_lim = (1u << 20);
    if (p0 >= p_lim) return;
    const u32 p_hi = (p1_raw < p_lim) ? p1_raw : (p_lim - 1u);
    u32 pg = p0;
    while (pg + 8u <= p_hi + 1u) {
        uint64_t w;
        memcpy(&w, g_rsx_watch_pg + pg, 8);
        const uint64_t x = w ^ 0x0101010101010101ULL;
        if (__builtin_expect(((x - 0x0101010101010101ULL) & ~x & 0x8080808080808080ULL) != 0ULL, 0)) {
            rsx_watch_on_write(ea, size);
            return;
        }
        pg += 8u;
    }
    for (; pg <= p_hi; pg++) {
        if (__builtin_expect(g_rsx_watch_pg[pg] == 1u, 0)) {
            rsx_watch_on_write(ea, size);
            return;
        }
    }
}

/* Strictly post-store RSX page-watch hook with Dekker StoreLoad fence. */
static inline void hle_rsx_watch_span(uint32_t ea, uint32_t size)
{
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    const u32 p0 = ea >> 12;
    const u32 p1_raw = (u32)(((u64)ea + size - 1u) >> 12);
    if (__builtin_expect(p0 == p1_raw, 1)) {
        if (__builtin_expect(g_rsx_watch_pg[p0] == 1u, 0))
            rsx_watch_on_write(ea, size);
        return;
    }
    hle_rsx_watch_span_wide(ea, size, p0, p1_raw);
}

static HLE_SYS_FORCEINLINE void hle_copy16(u8* d, const u8* s)
{
#if defined(HLE_SYS_HAVE_SSE2)
    const __m128i v = _mm_loadu_si128((const __m128i*)(const void*)s);
    _mm_storeu_si128((__m128i*)(void*)d, v);
#elif defined(HLE_SYS_HAVE_NEON)
    vst1q_u8(d, vld1q_u8(s));
#else
    uint64_t v0, v1;
    memcpy(&v0, s, 8); memcpy(&v1, s + 8u, 8);
    memcpy(d, &v0, 8); memcpy(d + 8u, &v1, 8);
#endif
}

/* Two overlapping 16-byte chunks cover 17..32 bytes. Both loads complete
 * before any store so a forwarding/destructive overlap stays memmove-safe. */
static HLE_SYS_FORCEINLINE void hle_copy16x2(u8* d, const u8* s, u32 size)
{
#if defined(HLE_SYS_HAVE_SSE2)
    const __m128i v0 = _mm_loadu_si128((const __m128i*)(const void*)s);
    const __m128i v1 = _mm_loadu_si128((const __m128i*)(const void*)(s + size - 16u));
    _mm_storeu_si128((__m128i*)(void*)d, v0);
    _mm_storeu_si128((__m128i*)(void*)(d + size - 16u), v1);
#elif defined(HLE_SYS_HAVE_NEON)
    const uint8x16_t v0 = vld1q_u8(s);
    const uint8x16_t v1 = vld1q_u8(s + size - 16u);
    vst1q_u8(d, v0);
    vst1q_u8(d + size - 16u, v1);
#else
    uint64_t v0, v1, v2, v3;
    memcpy(&v0, s, 8);           memcpy(&v1, s + 8u, 8);
    memcpy(&v2, s + size - 16u, 8); memcpy(&v3, s + size - 8u, 8);
    memcpy(d, &v0, 8);           memcpy(d + 8u, &v1, 8);
    memcpy(d + size - 16u, &v2, 8); memcpy(d + size - 8u, &v3, 8);
#endif
}

static HLE_SYS_FORCEINLINE void hle_fill16(u8* d, uint64_t v)
{
#if defined(HLE_SYS_HAVE_SSE2)
    const __m128i x = _mm_set_epi64x((long long)v, (long long)v);
    _mm_storeu_si128((__m128i*)(void*)d, x);
#elif defined(HLE_SYS_HAVE_NEON)
    vst1q_u8(d, vreinterpretq_u8_u64(vdupq_n_u64(v)));
#else
    memcpy(d, &v, 8); memcpy(d + 8u, &v, 8);
#endif
}

static HLE_SYS_FORCEINLINE void hle_fill16x2(u8* d, u32 size, uint64_t v)
{
#if defined(HLE_SYS_HAVE_SSE2)
    const __m128i x = _mm_set_epi64x((long long)v, (long long)v);
    _mm_storeu_si128((__m128i*)(void*)d, x);
    _mm_storeu_si128((__m128i*)(void*)(d + size - 16u), x);
#elif defined(HLE_SYS_HAVE_NEON)
    const uint8x16_t x = vreinterpretq_u8_u64(vdupq_n_u64(v));
    vst1q_u8(d, x);
    vst1q_u8(d + size - 16u, x);
#else
    memcpy(d, &v, 8); memcpy(d + 8u, &v, 8);
    memcpy(d + size - 16u, &v, 8); memcpy(d + size - 8u, &v, 8);
#endif
}

/* Overlap-safe inline copy for small sizes (all loads complete before any store). */
static HLE_SYS_FORCEINLINE void hle_copy_bytes_small(u8* d, const u8* s, u32 size)
{
    if (size <= 8u) {
        if (size == 8u) {
            uint64_t v; memcpy(&v, s, 8); memcpy(d, &v, 8);
        } else if (size >= 4u) {
            uint32_t v0, v1;
            memcpy(&v0, s, 4); memcpy(&v1, s + size - 4u, 4);
            memcpy(d, &v0, 4); memcpy(d + size - 4u, &v1, 4);
        } else if (size >= 2u) {
            uint16_t v0; u8 v2 = s[size - 1u];
            memcpy(&v0, s, 2);
            memcpy(d, &v0, 2); d[size - 1u] = v2;
        } else {
            *d = *s;
        }
        return;
    }
    if (size < 16u) {
        uint64_t v0, v1;
        memcpy(&v0, s, 8); memcpy(&v1, s + size - 8u, 8);
        memcpy(d, &v0, 8); memcpy(d + size - 8u, &v1, 8);
        return;
    }
    if (size == 16u) {
        hle_copy16(d, s);
        return;
    }
    hle_copy16x2(d, s, size);
}

static HLE_SYS_FORCEINLINE void hle_fill_bytes_small(u8* d, int fill, u32 size)
{
    const u8 b = (u8)fill;
    if (size <= 8u) {
        if (size == 8u) {
            const uint64_t v = (uint64_t)b * 0x0101010101010101ULL;
            memcpy(d, &v, 8);
        } else if (size >= 4u) {
            const uint32_t v = (uint32_t)b * 0x01010101u;
            memcpy(d, &v, 4); memcpy(d + size - 4u, &v, 4);
        } else if (size >= 2u) {
            const uint16_t v = (uint16_t)b * 0x0101u;
            memcpy(d, &v, 2); d[size - 1u] = b;
        } else {
            *d = b;
        }
        return;
    }
    const uint64_t v = (uint64_t)b * 0x0101010101010101ULL;
    if (size < 16u) {
        memcpy(d, &v, 8); memcpy(d + size - 8u, &v, 8);
        return;
    }
    if (size == 16u) {
        hle_fill16(d, v);
        return;
    }
    hle_fill16x2(d, size, v);
}

static HLE_SYS_FORCEINLINE void hle_copy_raw(u8* d, const u8* s, u32 ea_d, u32 ea_s, u32 size)
{
    if (size <= 32u) {
        hle_copy_bytes_small(d, s, size);
        return;
    }
    const u64 diff = (ea_d > ea_s) ? (u64)(ea_d - ea_s) : (u64)(ea_s - ea_d);
    if (__builtin_expect(diff >= (u64)size, 1))
        memcpy(d, s, size);
    else
        memmove(d, s, size);
}

/* Cold path out-of-line so hot memcpy/memmove/memset never allocate the 4 KB dep_trace
 * scratch buffer (eliminates __chkstk probe on Windows). */
HLE_SYS_NOINLINE static void hle_guest_write_slow(u8* d, const u8* srcbuf, int fill,
                                                  u32 ea, u32 ea_s, u32 size,
                                                  int do_dep, int any)
{
    if (do_dep) {
        if (srcbuf) dep_note_span(ea, d, srcbuf, size, 6, 0, size);
        else { uint8_t tmp[4096]; memset(tmp, fill, size); dep_note_span(ea, d, tmp, size, 6, 0, size); }
    }
    if (any) {
        spu_lockline_lock();
        if (srcbuf) hle_copy_raw(d, srcbuf, ea, ea_s, size);
        else if (size <= 32u) hle_fill_bytes_small(d, fill, size);
        else memset(d, fill, size);
        uint32_t a0 = ea & ~127u;
        uint64_t end_ea = (uint64_t)ea + size - 1u;
        uint32_t a1 = (end_ea < 0x100000000ULL) ? ((uint32_t)end_ea & ~127u) : 0xFFFFFF80u;
        for (uint32_t a = a0; ; a += 128u) {
            if (spu_coh_is_reserved(a)) spu_coh_notify_write(a);
            if (a == a1) break;
        }
        spu_lockline_unlock();
    } else {
        if (srcbuf) hle_copy_raw(d, srcbuf, ea, ea_s, size);
        else if (size <= 32u) hle_fill_bytes_small(d, fill, size);
        else memset(d, fill, size);
    }
    hle_rsx_watch_span(ea, size);
}

static HLE_SYS_NOINLINE void* hle_guest_copy(void* dst, const void* src, u32 size)
{
    const u32 ea_d = (u32)(uintptr_t)dst;
    const u32 ea_s = (u32)(uintptr_t)src;
    if (__builtin_expect(!ea_d || !ea_s || !size || ea_d == ea_s, 0)) return dst;
    u8* const d = vm_base + ea_d;
    const u8* const s = vm_base + ea_s;
    const int any = hle_span_any_reserved(ea_d, size);
    const int do_dep = (size <= 4096u && hle_dep_trace_on());
    if (__builtin_expect(any || do_dep, 0)) {
        hle_guest_write_slow(d, s, 0, ea_d, ea_s, size, do_dep, any);
        return dst;
    }
    hle_copy_raw(d, s, ea_d, ea_s, size);
    hle_rsx_watch_span(ea_d, size);
    return dst;
}

void* _sys_memset(void* dst, s32 val, u32 size)
{
    const u32 ea = (u32)(uintptr_t)dst;
    if (__builtin_expect(!ea || !size, 0)) return dst;
    u8* const d = vm_base + ea;
    const int any = hle_span_any_reserved(ea, size);
    const int do_dep = (size <= 4096u && hle_dep_trace_on());
    if (__builtin_expect(any || do_dep, 0)) {
        hle_guest_write_slow(d, NULL, val, ea, 0, size, do_dep, any);
        return dst;
    }
    if (size <= 32u) hle_fill_bytes_small(d, val, size);
    else memset(d, val, size);
    hle_rsx_watch_span(ea, size);
    return dst;
}

void* _sys_memcpy(void* dst, const void* src, u32 size)
{
    return hle_guest_copy(dst, src, size);
}

void* _sys_memmove(void* dst, const void* src, u32 size)
{
    return hle_guest_copy(dst, src, size);
}

s32 _sys_memcmp(const void* s1, const void* s2, u32 size)
{
    if (!s1 || !s2) return 0;
    return memcmp(yz_g2h_nn(s1), yz_g2h_nn(s2), size);
}

s32 _sys_toupper(s32 c) { return toupper(c); }
s32 _sys_tolower(s32 c) { return tolower(c); }

/* ---------------------------------------------------------------------------
 * Lightweight mutex
 * -----------------------------------------------------------------------*/

extern u8* vm_base;  /* for guest-address diagnostics in the boot log */
#define YZ_GUEST_ADDR(p) ((u32)((u8*)(p) - vm_base))

/* Pointer PARAMETERS arrive as raw 32-bit guest EAs -- translate before any
 * deref. Everything below then works on host pointers, and YZ_GUEST_ADDR
 * round-trips correctly again. NULL is preserved so "attr ? ... : \"???\""
 * still means what it reads like.
 *
 * NOTE runtime/ppu/ppu_sysprx.cpp implements these SAME NIDs as ctx handlers
 * using vm_read32/vm_write32, and lbp/gen/ppu_hle_nids.cpp registers the ones
 * here -- whichever registers last wins. Both are now correct about
 * translation, so the order no longer decides whether it crashes. */
#define YZ_XLAT(p, T) ((p) = (p) ? (T)(void*)(vm_base + (u32)(uintptr_t)(p)) : (T)0)
/* For an argument already checked non-NULL: one check in the caller instead of
 * a second host-pointer null test after translation. */
#define YZ_XLAT_NN(p, T) ((p) = (T)(void*)(vm_base + (u32)(uintptr_t)(p)))

/* Allocation is shared by explicit creation and the guest's static
 * initializer path. The caller holds s_slot_lock across the guest slot write. */
HLE_SYS_NOSTACKPROTECTOR static HLE_SYS_NOINLINE s32 lwmutex_register_locked(sys_lwmutex_t_hle* lwmutex,
                                                    const sys_lwmutex_attribute_t* attr)
{
    u32 idx = s_lwmutex_next;
    for (u32 i = 0; i < MAX_LWMUTEX; i++) {
        u32 slot = (idx + i) % MAX_LWMUTEX;
        if (!s_lwmutex[slot].in_use) {
            LwMutexSlot* m = &s_lwmutex[slot];
            m->in_use = 1;
            m->recursive = (attr && (ps3_bswap32(attr->recursive) & SYS_SYNC_RECURSIVE)) ? 1 : 0;
            if (attr)
                memcpy(m->name, attr->name, 8);

#ifdef _WIN32
            InitializeCriticalSection(&m->cs);
#else
            pthread_mutexattr_t mattr;
            pthread_mutexattr_init(&mattr);
            if (m->recursive)
                pthread_mutexattr_settype(&mattr, PTHREAD_MUTEX_RECURSIVE);
            pthread_mutex_init(&m->mtx, &mattr);
            pthread_mutexattr_destroy(&mattr);
#endif

            memset(lwmutex, 0, sizeof(*lwmutex));
            __atomic_store_n(&lwmutex->sleep_queue, slot + 1, __ATOMIC_RELEASE); /* 1-based ID */
            s_lwmutex_next = (slot + 1) % MAX_LWMUTEX;
            return CELL_OK;
        }
    }
    return CELL_EAGAIN;
}

/* sys_ppu_thread_once(once_ctrl, init)
 *
 * Runs `init` exactly once, the pthread_once of the lv2 user library. It was
 * not implemented at all, so it fell through to the unresolved-NID handler,
 * which returns CELL_OK -- success, without ever running the initialiser. Every
 * subsystem that brings itself up this way was therefore left uninitialised
 * while its caller was told the init had happened, and the failure only shows
 * up later as a state error from the first call that needs it.
 *
 * Tokyo Jungle reaches its SPURS bring-up through one of these; with the
 * initialiser skipped, the very next check returns CELL_ESTAT and the whole
 * bring-up -- including the allocation of the buffer its loader reads into --
 * is abandoned.
 *
 * `once_ctrl` is a guest word, zero before the first call (SYS_PPU_THREAD_ONCE_
 * INIT). `init` is a function DESCRIPTOR, so it goes through the guest caller.
 * ponytail: reuses the slot lock rather than a per-control one -- the call is
 * rare and only ever contended at start-up. */

static HLE_SYS_NOINLINE HLE_SYS_COLD s32 sys_ppu_thread_once_slow(u32 once_ctrl_ea, u32 init_opd)
{
    slot_lock();
    const int first = (vm_read32(once_ctrl_ea) == 0);
    if (first)
        vm_write32(once_ctrl_ea, 1);
    slot_unlock();

    if (first && init_opd && g_ps3_guest_caller) {
        static int n = 0;
        if ((n < 8 && n++ < 8))
            printf("[sysPrxForUser] sys_ppu_thread_once: running init 0x%08X"
                   " (ctrl 0x%08X)\n", init_opd, once_ctrl_ea);
        g_ps3_guest_caller(init_opd, 0, 0, 0, 0, 0, 0, 0, 0);
    }
    return CELL_OK;
}

s32 sys_ppu_thread_once(u32 once_ctrl_ea, u32 init_opd)
{
    if (!once_ctrl_ea)
        return (s32)CELL_EINVAL;

    /* Once already completed, the common repeated call needs no lock. */
    if (__builtin_expect(vm_read32(once_ctrl_ea) != 0, 1))
        return CELL_OK;
    return sys_ppu_thread_once_slow(once_ctrl_ea, init_opd);
}

s32 sys_lwmutex_create(sys_lwmutex_t_hle* lwmutex, const sys_lwmutex_attribute_t* attr)
{
    if (!lwmutex) return CELL_EFAULT;
    YZ_XLAT_NN(lwmutex, sys_lwmutex_t_hle*);
    YZ_XLAT(attr, const sys_lwmutex_attribute_t*);
    slot_lock();
    s32 rc = lwmutex_register_locked(lwmutex, attr);
    slot_unlock();
    return rc;
}

static int32_t s_flow_lockok = -1;
static HLE_SYS_NOINLINE HLE_SYS_COLD s32 lwmutex_lock_invalid(sys_lwmutex_t_hle* lwmutex, u32 slot)
{
#ifdef _WIN32
    printf("[sysPrxForUser] sys_lwmutex_lock FAIL guest=0x%08X "
           "sleep_queue=0x%08X (%s) [host tid %lu] -> ESRCH\n",
           YZ_GUEST_ADDR(lwmutex), lwmutex->sleep_queue,
           slot >= MAX_LWMUTEX ? "bad slot" : "slot not in use",
           GetCurrentThreadId());
#else
    printf("[sysPrxForUser] sys_lwmutex_lock FAIL guest=0x%08X "
           "sleep_queue=0x%08X (%s) -> ESRCH\n",
           YZ_GUEST_ADDR(lwmutex), lwmutex->sleep_queue,
           slot >= MAX_LWMUTEX ? "bad slot" : "slot not in use");
#endif
    int32_t lk = __atomic_load_n(&s_flow_lockok, __ATOMIC_RELAXED);
    if (__builtin_expect(lk < 0, 0)) {
        lk = getenv("FLOW_LOCKOK") ? 1 : 0;
        __atomic_store_n(&s_flow_lockok, lk, __ATOMIC_RELAXED);
    }
    /* diag: treat uninit lwmutex as acquired, see if boot proceeds */
    if (lk) return CELL_OK;
    return CELL_ESRCH;
}

HLE_SYS_NOSTACKPROTECTOR static HLE_SYS_NOINLINE HLE_SYS_COLD s32 lwmutex_ensure_registered_slow(sys_lwmutex_t_hle* lwmutex)
{
    slot_lock();
    s32 rc = CELL_OK;
    if (!lwmutex->sleep_queue) {
        sys_lwmutex_attribute_t attr = {0};
        attr.recursive = lwmutex->attribute;
        rc = lwmutex_register_locked(lwmutex, &attr);
    }
    slot_unlock();
    return rc;
}

/* Match the existing game runtime's static-initializer support. Such a
 * mutex has flags in attribute but has never called the create import.
 * Serialize the first use so competing threads share one host mutex.
 * Returns the validated sleep_queue in *out_queue to avoid a second read. */
static HLE_SYS_FORCEINLINE s32 lwmutex_ensure_registered(sys_lwmutex_t_hle* lwmutex, u32* out_queue)
{
    u32 sq = __atomic_load_n(&lwmutex->sleep_queue, __ATOMIC_ACQUIRE);
    if (__builtin_expect(sq == 0u, 0)) {
        s32 rc = lwmutex_ensure_registered_slow(lwmutex);
        if (rc != CELL_OK) return rc;
        sq = __atomic_load_n(&lwmutex->sleep_queue, __ATOMIC_ACQUIRE);
    }
    *out_queue = sq;
    return CELL_OK;
}

static HLE_SYS_NOINLINE HLE_SYS_COLD void lwmutex_destroy_log_entry(sys_lwmutex_t_hle* lwmutex)
{
#ifdef _WIN32
    printf("[sysPrxForUser] sys_lwmutex_destroy(guest=0x%08X) [host tid %lu]\n",
           lwmutex ? YZ_GUEST_ADDR(lwmutex) : 0, GetCurrentThreadId());
#else
    printf("[sysPrxForUser] sys_lwmutex_destroy(guest=0x%08X)\n",
           lwmutex ? YZ_GUEST_ADDR(lwmutex) : 0);
#endif
}

static HLE_SYS_NOINLINE HLE_SYS_COLD void lwmutex_destroy_log(const char* msg)
{
    printf("[sysPrxForUser] sys_lwmutex_destroy -> %s\n", msg);
}

s32 sys_lwmutex_lock(sys_lwmutex_t_hle* lwmutex, u64 timeout)
{
    (void)timeout;
    if (!lwmutex) return CELL_EFAULT;
    YZ_XLAT_NN(lwmutex, sys_lwmutex_t_hle*);

    u32 queue = 0;
    s32 rc = lwmutex_ensure_registered(lwmutex, &queue);
    if (rc != CELL_OK) return rc;

    u32 slot = queue - 1;
    if (__builtin_expect(slot >= MAX_LWMUTEX || !s_lwmutex[slot].in_use, 0))
        return lwmutex_lock_invalid(lwmutex, slot);
    LwMutexSlot* m = &s_lwmutex[slot];

#ifdef _WIN32
    if (!TryEnterCriticalSection(&m->cs)) {
        if (__builtin_expect(hle_verbose(), 0)) {
            fprintf(stderr, "[LWMTX] tid %lu BLOCKING on lwmutex slot %u (guest 0x%08X)\n",
                    GetCurrentThreadId(), slot, YZ_GUEST_ADDR(lwmutex));
        }
        EnterCriticalSection(&m->cs);
        if (__builtin_expect(hle_verbose(), 0)) {
            fprintf(stderr, "[LWMTX] tid %lu acquired slot %u\n", GetCurrentThreadId(), slot);
        }
    }
#else
    pthread_mutex_lock(&m->mtx);
#endif

    lwmutex->lock_var = 1;
    lwmutex->recursive_count++;
    return CELL_OK;
}

s32 sys_lwmutex_trylock(sys_lwmutex_t_hle* lwmutex)
{
    if (!lwmutex) return CELL_EFAULT;
    YZ_XLAT_NN(lwmutex, sys_lwmutex_t_hle*);

    u32 queue = 0;
    s32 rc = lwmutex_ensure_registered(lwmutex, &queue);
    if (rc != CELL_OK) return rc;

    u32 slot = queue - 1;
    if (__builtin_expect(slot >= MAX_LWMUTEX || !s_lwmutex[slot].in_use, 0))
        return CELL_ESRCH;
    LwMutexSlot* m = &s_lwmutex[slot];

#ifdef _WIN32
    if (!TryEnterCriticalSection(&m->cs))
        return CELL_EBUSY;
#else
    if (pthread_mutex_trylock(&m->mtx) != 0)
        return CELL_EBUSY;
#endif

    lwmutex->lock_var = 1;
    lwmutex->recursive_count++;
    return CELL_OK;
}

s32 sys_lwmutex_unlock(sys_lwmutex_t_hle* lwmutex)
{
    if (!lwmutex) return CELL_EFAULT;
    YZ_XLAT_NN(lwmutex, sys_lwmutex_t_hle*);

    u32 slot = lwmutex->sleep_queue - 1;
    if (__builtin_expect(slot >= MAX_LWMUTEX || !s_lwmutex[slot].in_use, 0))
        return CELL_ESRCH;
    LwMutexSlot* m = &s_lwmutex[slot];

    lwmutex->recursive_count--;
    if (lwmutex->recursive_count == 0)
        lwmutex->lock_var = 0;

#ifdef _WIN32
    LeaveCriticalSection(&m->cs);
#else
    pthread_mutex_unlock(&m->mtx);
#endif
    return CELL_OK;
}

s32 sys_lwmutex_destroy(sys_lwmutex_t_hle* lwmutex)
{
    const int verbose = __builtin_expect(hle_verbose(), 0);
    if (!lwmutex) {
        if (verbose) lwmutex_destroy_log_entry(NULL);
        return CELL_EFAULT;
    }
    YZ_XLAT_NN(lwmutex, sys_lwmutex_t_hle*);
    if (verbose) lwmutex_destroy_log_entry(lwmutex);

    u32 slot = lwmutex->sleep_queue - 1;
    if (slot >= MAX_LWMUTEX || !s_lwmutex[slot].in_use) {
        if (verbose) lwmutex_destroy_log("ESRCH");
        return CELL_ESRCH;   /* already destroyed / never created */
    }

    /* lv2 refuses to destroy a held lwmutex (CELL_EBUSY) - games rely on
     * this when tearing down a heap another thread is still allocating
     * from: the EBUSY keeps the lock (and the heap) alive. */
#ifdef _WIN32
    if (!TryEnterCriticalSection(&s_lwmutex[slot].cs)) {
        if (verbose) lwmutex_destroy_log("EBUSY");
        return CELL_EBUSY;
    }
    LeaveCriticalSection(&s_lwmutex[slot].cs);
    DeleteCriticalSection(&s_lwmutex[slot].cs);
#else
    if (pthread_mutex_trylock(&s_lwmutex[slot].mtx) != 0)
        return CELL_EBUSY;
    pthread_mutex_unlock(&s_lwmutex[slot].mtx);
    pthread_mutex_destroy(&s_lwmutex[slot].mtx);
#endif
    s_lwmutex[slot].in_use = 0;

    memset(lwmutex, 0, sizeof(*lwmutex));
    if (verbose) lwmutex_destroy_log("OK");
    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * Lightweight condition variable
 * -----------------------------------------------------------------------*/

static HLE_SYS_NOINLINE HLE_SYS_COLD void lwcond_create_log(const char* name)
{
    printf("[sysPrxForUser] sys_lwcond_create(name='%.8s')\n",
           name ? name : "???");
}

static HLE_SYS_NOINLINE HLE_SYS_COLD void lwcond_wait_log(u64 timeout)
{
    fprintf(stderr, "[WAIT] lwcond_wait(timeout=%llu)\n", (unsigned long long)timeout);
}

static HLE_SYS_NOINLINE HLE_SYS_COLD void lwcond_destroy_log(void)
{
    printf("[sysPrxForUser] sys_lwcond_destroy()\n");
}

s32 sys_lwcond_create(sys_lwcond_t_hle* lwcond, sys_lwmutex_t_hle* lwmutex,
                      const sys_lwcond_attribute_t* attr)
{
    YZ_XLAT(lwcond, sys_lwcond_t_hle*);
    YZ_XLAT(lwmutex, sys_lwmutex_t_hle*);
    YZ_XLAT(attr, const sys_lwcond_attribute_t*);
    if (__builtin_expect(hle_verbose(), 0))
        lwcond_create_log(attr ? attr->name : "???");

    if (!lwcond || !lwmutex)
        return CELL_EFAULT;

    slot_lock();
    u32 idx = s_lwcond_next;
    for (u32 i = 0; i < MAX_LWCOND; i++) {
        u32 slot = (idx + i) % MAX_LWCOND;
        if (!s_lwcond[slot].in_use) {
            LwCondSlot* c = &s_lwcond[slot];
            c->in_use = 1;
            c->lwmutex_id = lwmutex->sleep_queue - 1;

#ifdef _WIN32
            InitializeConditionVariable(&c->cv);
#else
            pthread_cond_init(&c->cv, NULL);
#endif

            lwcond->lwcond_queue = slot + 1;
            s_lwcond_next = (slot + 1) % MAX_LWCOND;
            slot_unlock();
            return CELL_OK;
        }
    }
    slot_unlock();
    return CELL_EAGAIN;
}

s32 sys_lwcond_signal(sys_lwcond_t_hle* lwcond)
{
    if (!lwcond) return CELL_EFAULT;
    YZ_XLAT_NN(lwcond, sys_lwcond_t_hle*);

    u32 slot = lwcond->lwcond_queue - 1;
    if (slot >= MAX_LWCOND || !s_lwcond[slot].in_use)
        return CELL_ESRCH;

#ifdef _WIN32
    WakeConditionVariable(&s_lwcond[slot].cv);
#else
    pthread_cond_signal(&s_lwcond[slot].cv);
#endif
    return CELL_OK;
}

s32 sys_lwcond_signal_all(sys_lwcond_t_hle* lwcond)
{
    if (!lwcond) return CELL_EFAULT;
    YZ_XLAT_NN(lwcond, sys_lwcond_t_hle*);

    u32 slot = lwcond->lwcond_queue - 1;
    if (slot >= MAX_LWCOND || !s_lwcond[slot].in_use)
        return CELL_ESRCH;

#ifdef _WIN32
    WakeAllConditionVariable(&s_lwcond[slot].cv);
#else
    pthread_cond_broadcast(&s_lwcond[slot].cv);
#endif
    return CELL_OK;
}

HLE_SYS_NOSTACKPROTECTOR s32 sys_lwcond_wait(sys_lwcond_t_hle* lwcond, u64 timeout)
{
    if (__builtin_expect(hle_verbose(), 0))
        lwcond_wait_log(timeout);
    if (!lwcond) return CELL_EFAULT;
    YZ_XLAT_NN(lwcond, sys_lwcond_t_hle*);

    u32 cslot = lwcond->lwcond_queue - 1;
    if (__builtin_expect(cslot >= MAX_LWCOND || !s_lwcond[cslot].in_use, 0))
        return CELL_ESRCH;
    LwCondSlot* c = &s_lwcond[cslot];

    u32 mslot = c->lwmutex_id;
    if (__builtin_expect(mslot >= MAX_LWMUTEX || !s_lwmutex[mslot].in_use, 0))
        return CELL_ESRCH;
    LwMutexSlot* m = &s_lwmutex[mslot];

#ifdef _WIN32
    DWORD ms = (timeout == 0) ? INFINITE : (DWORD)(timeout / 1000);
    if (!SleepConditionVariableCS(&c->cv, &m->cs, ms))
    {
        if (GetLastError() == ERROR_TIMEOUT)
            return CELL_ETIMEDOUT;
        return CELL_EFAULT;
    }
#else
    if (timeout == 0) {
        pthread_cond_wait(&c->cv, &m->mtx);
    } else {
        struct timespec ts;
        clock_gettime(CLOCK_REALTIME, &ts);
        u64 add_sec = timeout / 1000000ULL;
        long add_nsec = (long)((timeout - add_sec * 1000000ULL) * 1000ULL);
        ts.tv_sec += (time_t)add_sec;
        ts.tv_nsec += add_nsec;
        if (ts.tv_nsec >= 1000000000L) {
            ts.tv_sec++;
            ts.tv_nsec -= 1000000000L;
        }
        int rc = pthread_cond_timedwait(&c->cv, &m->mtx, &ts);
        /* ETIMEDOUT, not the 110 that was written here: 110 is Linux's value
         * and Darwin's is 60, so on macOS a real timeout fell through and the
         * guest was told CELL_OK -- that its condition had been signalled. A
         * lwcond poll loop then proceeds on state nobody produced. */
        if (rc == ETIMEDOUT)
            return CELL_ETIMEDOUT;
    }
#endif

    return CELL_OK;
}

s32 sys_lwcond_destroy(sys_lwcond_t_hle* lwcond)
{
    if (__builtin_expect(hle_verbose(), 0))
        lwcond_destroy_log();
    if (!lwcond) return CELL_EFAULT;
    YZ_XLAT_NN(lwcond, sys_lwcond_t_hle*);

    u32 slot = lwcond->lwcond_queue - 1;
    if (slot < MAX_LWCOND && s_lwcond[slot].in_use) {
#ifndef _WIN32
        pthread_cond_destroy(&s_lwcond[slot].cv);
#endif
        s_lwcond[slot].in_use = 0;
    }

    memset(lwcond, 0, sizeof(*lwcond));
    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * Heap management (wraps malloc)
 * -----------------------------------------------------------------------*/

static HLE_SYS_NOINLINE HLE_SYS_COLD void heap_create_log(u32 size)
{
    if (hle_verbose())
        printf("[sysPrxForUser] sys_heap_create_heap(size=%u)\n", size);
}

s32 sys_heap_create_heap(sys_heap_t* heap, u32 start_addr, u32 size,
                          u32 flags, void* alloc_func, void* free_func)
{
    (void)start_addr; (void)size; (void)flags;
    (void)alloc_func; (void)free_func;

    heap_create_log(size);

    if (!heap) return CELL_EFAULT;

    for (int i = 0; i < MAX_HEAPS; i++) {
        if (!s_heaps[i].in_use) {
            s_heaps[i].in_use = 1;
            s_heaps[i].id = s_next_heap_id++;
            vm_write32((u32)(uintptr_t)heap, s_heaps[i].id);
            return CELL_OK;
        }
    }
    return CELL_ENOMEM;
}

static HLE_SYS_NOINLINE HLE_SYS_COLD void heap_destroy_log(u32 heap)
{
    if (hle_verbose())
        printf("[sysPrxForUser] sys_heap_destroy_heap(id=%u)\n", heap);
}

s32 sys_heap_destroy_heap(sys_heap_t heap)
{
    heap_destroy_log(heap);

    for (int i = 0; i < MAX_HEAPS; i++) {
        if (s_heaps[i].in_use && s_heaps[i].id == heap) {
            s_heaps[i].in_use = 0;
            return CELL_OK;
        }
    }
    return CELL_ESRCH;
}

/* Guest-address allocator for the _sys_heap_* API. These return a GUEST
 * effective address (the caller writes to it through the VM), so a host malloc
 * pointer is wrong -- the guest would treat it as a 32-bit EA and fault. Hand
 * out addresses from a dedicated guest window above the sys_memory window.
 *
 * This was a pure bump allocator with a no-op free, which is fine for a title
 * that allocates a few blocks at startup and fine for getting past an
 * out-of-memory path -- and not fine for a title whose middleware allocates and
 * frees working buffers continuously. Virtua Fighter 5's CRI ADXM threads do
 * exactly that and walked the window until they were reading each other's
 * blocks.
 *
 * ponytail: size-binned free lists, not a general heap. The traffic here is a
 * small number of repeated sizes, so returning a freed block to a bin keyed by
 * its rounded size reuses memory perfectly for that pattern and costs one
 * array. No coalescing: a title that allocates thousands of DISTINCT sizes will
 * still exhaust the window, and the fix then is a real first-fit heap, not a
 * bigger window.
 *
 * Block layout, all relative to the address handed to the guest:
 *   user-8   packed header: magic(27) | bin(5) | offset back to raw block start
 *   raw      free-list link (dead space while the block is allocated; raw is
 *            <= user-16, so it never overlaps the header. The old magic check
 *            at user-12 and bin/offset fields are folded into this one word.) */
#define YZ_HEAP_BASE 0x50000000u
#define YZ_HEAP_END  0x58000000u
/* Packed 64-bit header at user-8: [tag:27 | bin:5] in the high word and the
 * byte offset back to the raw block start in the low word. One big-endian
 * guest store/load replaces the old three-word magic/bin/offset header. */
#define YZ_HEAP_MAGIC 0x595A485u          /* 27-bit 'YZH' tag */
#define YZ_BINS 32
/* Keep the allocator head/bins on their own cache lines away from the slot
 * lock and the (mostly cold) heap debug flag. */
static HLE_SYS_ALIGN64 u32 s_heap_bump = 0;
static HLE_SYS_ALIGN64 u32 s_heap_bin[YZ_BINS];          /* guest EA of each free list head */

static int32_t s_heap_dbg = -1;
static HLE_SYS_NOINLINE HLE_SYS_COLD int heap_dbg_init(void)
{
    int v = getenv("SYS_HEAP_DBG") ? 1 : 0;
    __atomic_store_n(&s_heap_dbg, v, __ATOMIC_RELAXED);
    return v;
}
static inline int heap_dbg_enabled(void)
{
    int32_t v = __atomic_load_n(&s_heap_dbg, __ATOMIC_RELAXED);
    if (__builtin_expect(v < 0, 0)) v = heap_dbg_init();
    return v;
}
static HLE_SYS_NOINLINE HLE_SYS_COLD void heap_dbg_alloc_log(u32 size, u32 align,
                                                u32 user, u32 raw, u32 b)
{
    static int n = 0;
    if (n < 400 && n++ < 400)
        fprintf(stderr, "[heap] alloc size=%u align=%u -> 0x%08X (raw 0x%08X, bin %u)%c",
                size, align, user, raw, b, 10);
}
static HLE_SYS_NOINLINE HLE_SYS_COLD void heap_dbg_free_log(u32 user, u32 b)
{
    static int n = 0;
    if (n < 400 && n++ < 400)
        fprintf(stderr, "[heap] free  0x%08X (bin %u)%c", user, b, 10);
}

static inline u32 yz_bin_for(u32 need)
{
    if (need <= 16u) return 4u;
#if defined(__GNUC__) || defined(__clang__)
    u32 b = 32u - (u32)__builtin_clz(need - 1u);
    return b < YZ_BINS ? b : (YZ_BINS - 1u);
#else
    u32 b = 4;                            /* 16 bytes minimum */
    while (b < YZ_BINS - 1 && (1u << b) < need) b++;
    return b;
#endif
}

static HLE_SYS_FORCEINLINE u64 yz_heap_pack(u32 b, u32 off)
{
    return ((u64)((YZ_HEAP_MAGIC << 5) | b) << 32) | (u64)off;
}

/* Validate the packed header and decode bin + raw-block offset in one guest
 * word load. Returns 0 for foreign/corrupt pointers. */
static HLE_SYS_FORCEINLINE int yz_heap_decode_header(u32 user, u32* out_b, u32* out_off)
{
    const u64 h = vm_read64(user - 8);
    const u32 hi = (u32)(h >> 32);
    if ((hi >> 5) != YZ_HEAP_MAGIC) return 0;
    const u32 b = hi & 31u;
    const u32 off = (u32)h;
    if (b < 4u || b >= YZ_BINS || off < 16u || off > (1u << b)) return 0;
    *out_b = b;
    *out_off = off;
    return 1;
}

/* Returning the guest EA as void* lets every public allocator forwarder
 * sibling-tail-call this function (single jmp, no wrapper frame). */
static void* yz_heap_alloc(u32 size, u32 align)
{
    if (align < 16) align = 16;
    u32 need = size + align + 16;         /* header + worst-case alignment pad */
    u32 b = yz_bin_for(need);
    u32 raw;

    slot_lock();
    if (s_heap_bin[b]) {
        raw = s_heap_bin[b];
        s_heap_bin[b] = vm_read32(raw);
    } else {
        if (s_heap_bump == 0) s_heap_bump = YZ_HEAP_BASE;
        raw = s_heap_bump;
        s_heap_bump += (1u << b);
        if (s_heap_bump > YZ_HEAP_END) { slot_unlock(); return NULL; }
    }
    slot_unlock();

    u32 user = (raw + 16 + align - 1) & ~(align - 1);
    const u32 off = user - raw;
    if (__builtin_expect(heap_dbg_enabled(), 0))
        heap_dbg_alloc_log(size, align, user, raw, b);
    vm_write64(user - 8, yz_heap_pack(b, off));
    return (void*)(uintptr_t)user;        /* guest EA; the flat VM is already backed */
}

/* Push an already-validated block back onto its size bin. */
static HLE_SYS_FORCEINLINE void yz_heap_free_body(u32 user, u32 b, u32 off)
{
    const u32 raw = user - off;
    if (__builtin_expect(heap_dbg_enabled(), 0))
        heap_dbg_free_log(user, b);
    vm_write64(user - 8, 0);                             /* poison: catch double free */
    slot_lock();
    vm_write32(raw, s_heap_bin[b]);
    s_heap_bin[b] = raw;
    slot_unlock();
}

/* Validated free used by realloc after it has decoded the header. */
static HLE_SYS_NOINLINE s32 yz_heap_free_ready(u32 user, u32 b, u32 off)
{
    yz_heap_free_body(user, b, off);
    return CELL_OK;
}

/* Out-of-line so the public free entry points sibling-tail-call it, and so
 * the header decode is shared instead of duplicated in every wrapper. */
static HLE_SYS_NOINLINE s32 yz_heap_free(u32 user)
{
    if (!user || user < YZ_HEAP_BASE || user >= YZ_HEAP_END) return CELL_OK;
    u32 b, off;
    if (!yz_heap_decode_header(user, &b, &off)) return CELL_OK;   /* not ours / corrupt */
    yz_heap_free_body(user, b, off);
    return CELL_OK;
}

void* sys_heap_malloc(sys_heap_t heap, u32 size)
{
    (void)heap;
    return yz_heap_alloc(size, 16);
}

s32 sys_heap_free(sys_heap_t heap, void* ptr)
{
    (void)heap;
    return yz_heap_free((u32)(uintptr_t)ptr);
}

void* sys_heap_memalign(sys_heap_t heap, u32 align, u32 size)
{
    (void)heap;
    return yz_heap_alloc(size, align);
}

/* _sys_heap_create_heap (libdbgfont / dinkum ABI): RETURNS a non-zero heap id
 * in r3 (args name/type/blocksize/flags in r3..r6). Distinct from the out-param
 * sys_heap_create_heap above; _sys_heap_malloc bump-allocs regardless of id. */
u32 sys_heap_create_heap_ret(u32 name, u32 type, u32 blocksize, u32 flags)
{
    (void)name; (void)type; (void)blocksize; (void)flags;
    static u32 s_hid = 0x100;
#ifdef _MSC_VER
    return (u32)_InterlockedIncrement((volatile long*)&s_hid) - 1u;
#else
    return __atomic_fetch_add(&s_hid, 1u, __ATOMIC_RELAXED);
#endif
}

/* The names titles actually import. Every one of these existed above under a
 * name without the leading underscore, so gen_hle_nids.py hashed a NID nothing
 * imports and the whole family fell through to the unresolved-NID default --
 * create_heap handed back 0, every allocation off it returned 0, and the title
 * took its out-of-memory path. Virtua Fighter 5's boot ends in exactly that:
 * _sys_heap_create_heap unresolved, then _sys_heap_memalign unresolved, then
 * cellMsgDialogOpen and a permanent wait.
 *
 * ponytail: forwarders, not a second implementation. The allocator stays the
 * one bump allocator above. */
u32 _sys_heap_create_heap(u32 name, u32 type, u32 blocksize, u32 flags)
{
    return sys_heap_create_heap_ret(name, type, blocksize, flags);
}

s32 _sys_heap_delete_heap(sys_heap_t heap)
{
    return sys_heap_destroy_heap(heap);
}

/* The plain libc allocator sysPrxForUser exports, as opposed to the sys_heap_*
 * family above. It was missing entirely, so every caller got the generic
 * unresolved-NID stub: CELL_OK with r3 left holding whatever was there, i.e. a
 * garbage pointer that the caller then wrote through. ps1_netemu hits it in
 * cellUsbdInit (which fails), and RPCS3's NID table names it _sys_malloc.
 *
 * Same one bump allocator as everything else here -- forwarders, not a second
 * implementation. */
void* _sys_malloc(u32 size)
{
    return yz_heap_alloc(size, 16);
}

void* _sys_memalign(u32 align, u32 size)
{
    return yz_heap_alloc(size, align);
}

s32 _sys_free(void* ptr)
{
    return yz_heap_free((u32)(uintptr_t)ptr);
}

static HLE_SYS_NOINLINE HLE_SYS_COLD void* yz_heap_realloc_move(u32 old, u32 size,
                                                                 u32 b_old, u32 off_old)
{
    void* freshp = yz_heap_alloc(size, 16);
    if (!freshp) return NULL;
    const u32 fresh = (u32)(uintptr_t)freshp;
    u32 copy = size;
    if (b_old && (1u << b_old) < copy) copy = (1u << b_old);
    u32 ncopy = copy & ~3u;   /* preserve the original dword-granular copy length */
    if (ncopy) vm_memcpy_to(fresh, vm_base + old, ncopy);
    if (b_old) {
        /* Caller already validated the header and decoded bin/offset. */
        (void)yz_heap_free_ready(old, b_old, off_old);
    } else {
        (void)yz_heap_free(old);
    }
    return freshp;
}

void* _sys_realloc(void* ptr, u32 size)
{
    /* Bump-allocated blocks carry their bin in the header, so an in-place grow is
     * safe within the same power-of-two bin: keep the pointer and skip the copy
     * entirely. Anything larger moves, and the old block goes back on its free
     * list. The copy length is the SMALLER of the two sizes -- reading the full
     * new size off a short block would walk past it. */
    if (!ptr) return yz_heap_alloc(size, 16);
    u32 old = (u32)(uintptr_t)ptr;
    if (!size) { (void)yz_heap_free(old); return NULL; }
    u32 b_old = 0, off_old = 0;
    if (__builtin_expect(old >= YZ_HEAP_BASE && old < YZ_HEAP_END, 1) &&
        yz_heap_decode_header(old, &b_old, &off_old)) {
        u32 need = size + 32u;   /* 16-byte alignment + block header */
        if (need >= size && yz_bin_for(need) <= b_old)
            return ptr;
    } else {
        b_old = 0;
    }
    return yz_heap_realloc_move(old, size, b_old, off_old);
}

void* _sys_heap_malloc(sys_heap_t heap, u32 size)
{
    return sys_heap_malloc(heap, size);
}

void* _sys_heap_memalign(sys_heap_t heap, u32 align, u32 size)
{
    return sys_heap_memalign(heap, align, size);
}

s32 _sys_heap_free(sys_heap_t heap, void* ptr)
{
    return sys_heap_free(heap, ptr);
}

/* ---------------------------------------------------------------------------
 * PRX utilities
 * -----------------------------------------------------------------------*/

s32 sys_prx_exitspawn_with_level(void)
{
    printf("[sysPrxForUser] sys_prx_exitspawn_with_level() - no-op\n");
    return CELL_OK;
}

static HLE_SYS_NOINLINE HLE_SYS_COLD void sys_prx_module_lookup_log(const char* name)
{
    printf("[sysPrxForUser] sys_prx_get_module_id_by_name('%s')\n",
           name ? name : "(null)");
}

s32 sys_prx_get_module_id_by_name(const char* name, u64 flags, u32* id)
{
    (void)flags;
    /* name/id arrive as raw GUEST effective addresses (the generic HLE adapter
     * forwards gpr3.. untranslated). Translate before touching memory -- else
     * printf("%s", name) derefs a bare host address and AVs. This path first
     * appears once real libsre is loaded (its name string lives in the libsre
     * image at 0x3000xxxx). Same bug class as the _sys_memset fix above. */
    const char* hname = (const char*)yz_g2h(name);
    u32* hid = (u32*)yz_g2h(id);
    sys_prx_module_lookup_log(hname);

    /* A null id is not an error. The caller that only wants to know whether a
     * module is present passes one -- libsre's tuner probe does exactly that,
     * with r5 = 0 -- and answering CELL_EFAULT tells it the question was
     * malformed rather than that the module is absent. Report the lookup
     * result either way and write the id only if there is somewhere to put it.
     *
     * No module is loaded by name here, so the honest answer is that the name
     * is not known: CELL_PRX_ERROR_UNKNOWN_MODULE. This used to write a module
     * id of 0 and report CELL_OK, which is worse than it looks -- a caller asks
     * this question precisely to find out whether some optional module is
     * present, and success hands it an id that indexes nothing.
     *
     * libsre is the caller that shows the cost. _cellSpursIsLaunchedFromTuner
     * asks whether the SPURS profiler is loaded; told yes, it asserts on the
     * id, reports the title as launched from the tuner, and runs tuner and
     * trace setup that then fails with CELL_SPURS_CORE_ERROR_STAT -- and the
     * SPURS task workload never attaches, so a title waiting on its first
     * workload waits forever. The failure is four layers from the lie and says
     * nothing about it; runtime/ppu/ppu_hle.cpp has carried an env-gated
     * override returning exactly this code, with a comment spelling out that
     * chain, since long before the reason was traced back to here.
     *
     * A runtime that grows real load-by-name has a module table to answer
     * from, and this becomes a lookup miss rather than a constant. */
    if (hid) *hid = 0;
    return (s32)0x8001112E;   /* CELL_PRX_ERROR_UNKNOWN_MODULE */
}

/* ---------------------------------------------------------------------------
 * Random number generation
 *
 * Used by many games for seeding RNG, crypto operations, UUID generation.
 * We use the host OS PRNG for quality random data.
 * -----------------------------------------------------------------------*/

s32 sys_get_random_number(void* buf, u64 size)
{
    if (!buf || size == 0) return CELL_EFAULT;
    buf = yz_g2h_nn(buf);   /* guest EA -> host pointer before the OS fills it */

#ifdef _WIN32
    /* Use BCryptGenRandom on Windows */
    #include <bcrypt.h>
    NTSTATUS status = BCryptGenRandom(NULL, (PUCHAR)buf, (ULONG)size,
                                       BCRYPT_USE_SYSTEM_PREFERRED_RNG);
    if (status != 0) {
        /* Fallback: fill with simple pseudo-random */
        u8* p = (u8*)buf;
        for (u64 i = 0; i < size; i++)
            p[i] = (u8)(rand() & 0xFF);
    }
#else
    /* Use /dev/urandom on Unix */
    FILE* f = fopen("/dev/urandom", "rb");
    if (f) {
        size_t got = fread(buf, 1, (size_t)size, f);
        (void)got;
        fclose(f);
    } else {
        u8* p = (u8*)buf;
        for (u64 i = 0; i < size; i++)
            p[i] = (u8)(rand() & 0xFF);
    }
#endif

    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * Console I/O (debug)
 * -----------------------------------------------------------------------*/

s32 console_putc(s32 ch)
{
    fputc(ch, stderr);
    return CELL_OK;
}

s32 console_getc(void)
{
    return -1; /* no input */
}

s32 console_write(const void* buf, u32 len)
{
    if (buf && len > 0)
        fwrite(buf, 1, len, stderr);
    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * Process info
 * -----------------------------------------------------------------------*/

s32 sys_process_get_paramsfo(void* buf)
{
    /* PARAM.SFO data — return a minimal valid SFO with title ID */
    if (!buf) return CELL_EFAULT;
    memset(yz_g2h_nn(buf), 0, 256);
    return CELL_OK;
}
