/*
 * ps3recomp - cellRtc HLE implementation
 *
 * Real-time clock using host system time.
 * PS3 epoch: Jan 1, 0001 00:00:00.000000 UTC
 * Tick unit: microseconds
 */

#include "cellRtc.h"
#include "ps3emu/blood_hybrid.h"
#include "../../runtime/ppu/ppu_memory.h"   /* vm_base, vm_read/write (guest mem) */
#include <stdio.h>
#include <string.h>
#include <stdlib.h>   /* abs */
#include <time.h>

#ifdef _WIN32
#  include <windows.h>
#  include <sys/timeb.h>
#else
#  include <sys/time.h>
#endif

#if defined(_MSC_VER)
#  include <intrin.h>
#  define RTC_LIKELY(x)   (x)
#  define RTC_UNLIKELY(x) (x)
#  define RTC_NOINLINE    __declspec(noinline)
#  define RTC_COLD
#  define RTC_FORCEINLINE __forceinline
#  define RTC_NOSTACKPROTECTOR
#  if defined(_M_X64) || defined(_M_ARM64)
#    define RTC_ALIGN64 __declspec(align(64))
#  else
#    define RTC_ALIGN64
#  endif
static __forceinline uint64_t rtc_load_rlx64(const volatile uint64_t* p) { return *p; }
static __forceinline void rtc_store_rlx64(volatile uint64_t* p, uint64_t v) { *p = v; }
#else
#  define RTC_LIKELY(x)   __builtin_expect(!!(x), 1)
#  define RTC_UNLIKELY(x) __builtin_expect(!!(x), 0)
#  define RTC_NOINLINE    __attribute__((noinline))
#  define RTC_COLD        __attribute__((cold))
#  define RTC_FORCEINLINE __attribute__((always_inline)) inline
#  define RTC_ALIGN64      __attribute__((aligned(64)))
#  define rtc_load_rlx64(p)    __atomic_load_n((p), __ATOMIC_RELAXED)
#  define rtc_store_rlx64(p,v) __atomic_store_n((p), (v), __ATOMIC_RELAXED)
#  if defined(__has_attribute)
#    if __has_attribute(no_stack_protector)
#      define RTC_NOSTACKPROTECTOR __attribute__((no_stack_protector))
#    endif
#  endif
#  ifndef RTC_NOSTACKPROTECTOR
#    define RTC_NOSTACKPROTECTOR
#  endif
#endif

/* Seconds between PS3 epoch (0001-01-01) and Unix epoch (1970-01-01) */
#define PS3_UNIX_EPOCH_DIFF  62135596800ULL

/* Windows FILETIME epoch (1601-01-01) to Unix epoch (1970-01-01) in microseconds */
#define WIN_UNIX_EPOCH_DIFF_USEC  11644473600000000ULL

/* Microseconds per second */
#define USEC_PER_SEC  1000000ULL

/* ---------------------------------------------------------------------------
 * Internal helpers
 * -----------------------------------------------------------------------*/

/* Get current Unix time split into whole seconds + microseconds. Clock
 * converters need both parts, so returning them directly avoids the
 * multiply-by-1e6-then-divide-by-1e6 round trip. */
static inline void get_host_unix_sec_usec(u64* out_sec, u32* out_usec)
{
#ifdef _WIN32
    FILETIME ft;
#  if !defined(_WIN32_WINNT) || _WIN32_WINNT >= 0x0602
    GetSystemTimePreciseAsFileTime(&ft);
#  else
    GetSystemTimeAsFileTime(&ft);
#  endif
    ULARGE_INTEGER ui;
    ui.LowPart  = ft.dwLowDateTime;
    ui.HighPart = ft.dwHighDateTime;
    const u64 us = (u64)(ui.QuadPart / 10ULL) - WIN_UNIX_EPOCH_DIFF_USEC;
    *out_sec  = us / USEC_PER_SEC;
    *out_usec = (u32)(us - *out_sec * USEC_PER_SEC);
#elif defined(CLOCK_REALTIME_COARSE)
    /* 1 ms resolution on Linux (matches Windows _ftime_s), pure vDSO (~5 ns vs ~1218 ns HPET). */
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME_COARSE, &ts);
    *out_sec  = (u64)ts.tv_sec;
    *out_usec = (u32)ts.tv_nsec / 1000u;   /* tv_nsec is 0..999999999 */
#elif defined(CLOCK_REALTIME)
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    *out_sec  = (u64)ts.tv_sec;
    *out_usec = (u32)ts.tv_nsec / 1000u;
#else
    struct timeval tv;
    gettimeofday(&tv, NULL);
    *out_sec  = (u64)tv.tv_sec;
    *out_usec = (u32)tv.tv_usec;
#endif
}

/* Fast coarse wall-clock second (Linux vDSO ~4 ns, zero HPET/syscall). */
static s64 get_host_time_sec_coarse(void)
{
#ifdef CLOCK_REALTIME_COARSE
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME_COARSE, &ts);
    return (s64)ts.tv_sec;
#elif defined(CLOCK_REALTIME)
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return (s64)ts.tv_sec;
#else
    return (s64)time(NULL);
#endif
}

/* Two-digit decimal lookup table for lock-free RFC formatting */
static const char s_digits2[201] =
    "0001020304050607080910111213141516171819"
    "2021222324252627282930313233343536373839"
    "4041424344454647484950515253545556575859"
    "6061626364656667686970717273747576777879"
    "8081828384858687888990919293949596979899";

static inline void rtc_put2(char* p, u32 v)
{
    memcpy(p, s_digits2 + (size_t)v * 2u, 2);
}

static inline void rtc_put4(char* p, u32 v)
{
    u32 hi = v / 100u;
    u32 lo = v - hi * 100u;
    rtc_put2(p, hi);
    rtc_put2(p + 2, lo);
}

/* Convert Unix time_t to PS3 tick */
static u64 time_t_to_tick(s64 t)
{
    u64 bt = 0;
    if (blood_hybrid_rtc_unix_to_tick(t, &bt)) return bt;
    return ((u64)t + PS3_UNIX_EPOCH_DIFF) * USEC_PER_SEC;
}

/* Convert PS3 tick to Unix time_t, reusing an already-computed tick/1e6. */
static s64 tick_to_time_t_with_secs(u64 tick, u64 secs)
{
    s64 bu = 0;
    if (blood_hybrid_rtc_tick_to_unix(tick, &bu)) return bu;
    return (s64)secs - (s64)PS3_UNIX_EPOCH_DIFF;
}

/* Convert PS3 tick to Unix time_t */
static s64 tick_to_time_t(u64 tick)
{
    return tick_to_time_t_with_secs(tick, tick / USEC_PER_SEC);
}

/* Fill CellRtcDateTime from struct tm + microseconds */
static void tm_to_datetime(const struct tm* t, u32 usec, CellRtcDateTime* dt)
{
    dt->year        = (u16)(t->tm_year + 1900);
    dt->month       = (u16)(t->tm_mon + 1);
    dt->day         = (u16)t->tm_mday;
    dt->hour        = (u16)t->tm_hour;
    dt->minute      = (u16)t->tm_min;
    dt->second      = (u16)t->tm_sec;
    dt->microsecond = usec;
}

/* Convert CellRtcDateTime to struct tm */
static struct tm datetime_to_tm(const CellRtcDateTime* dt)
{
    struct tm t;
    memset(&t, 0, sizeof(t));
    t.tm_year  = dt->year - 1900;
    t.tm_mon   = dt->month - 1;
    t.tm_mday  = dt->day;
    t.tm_hour  = dt->hour;
    t.tm_min   = dt->minute;
    t.tm_sec   = dt->second;
    t.tm_isdst = -1;
    return t;
}

static int is_leap_year(int y)
{
    int bl = 0;
    if (blood_hybrid_rtc_is_leap_year(y, &bl)) return bl;
    return (y % 4 == 0 && y % 100 != 0) || (y % 400 == 0);
}

static const int s_days_in_month[12] = {
    31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31
};

/* Lock-free proleptic Gregorian UTC conversion (Howard Hinnant's civil_from_days).
 * Replaces gmtime_r/gmtime_s on hot paths: zero locks, zero TZ lookups. */
static void rtc_civil_from_unix_utc(s64 unix_sec, u32 usec,
                                    CellRtcDateTime* dt, int* out_wday)
{
    s64 days = unix_sec / 86400;
    s64 rem  = unix_sec - days * 86400;
    if (RTC_UNLIKELY(rem < 0)) { rem += 86400; days--; }

    u32 tod = (u32)rem;
    u32 h   = tod / 3600u;
    tod    -= h * 3600u;
    u32 m   = tod / 60u;
    u32 s   = tod - m * 60u;

    if (out_wday) {
        s64 wd = (days + 4) % 7;
        if (RTC_UNLIKELY(wd < 0)) wd += 7;
        *out_wday = (int)wd;
    }

    s64 z = days + 719468;
    s64 era;
    if (RTC_LIKELY(z >= 0)) era = (s64)((u64)z / 146097u);
    else                    era = (z - 146096) / 146097;
    u32 doe = (u32)(z - era * 146097);
    u32 yoe = (doe - doe / 1460u + doe / 36524u - doe / 146096u) / 365u;
    s64 y   = (s64)yoe + era * 400;
    u32 doy = doe - (365u * yoe + yoe / 4u - yoe / 100u);
    u32 mp  = (5u * doy + 2u) / 153u;
    u32 d   = doy - (153u * mp + 2u) / 5u + 1u;
    u32 mo  = mp < 10u ? mp + 3u : mp - 9u;
    y += (mo <= 2u);

    dt->year        = (u16)y;
    dt->month       = (u16)mo;
    dt->day         = (u16)d;
    dt->hour        = (u16)h;
    dt->minute      = (u16)m;
    dt->second      = (u16)s;
    dt->microsecond = usec;
}

static RTC_NOINLINE RTC_COLD RTC_NOSTACKPROTECTOR s64 rtc_unix_from_civil_utc_slow(const CellRtcDateTime* dt)
{
    struct tm t = datetime_to_tm(dt);
#ifdef _WIN32
    return (s64)_mkgmtime(&t);
#else
    return (s64)timegm(&t);
#endif
}

/* Lock-free proleptic Gregorian UTC inverse (Howard Hinnant's days_from_civil).
 * Out-of-range / unnormalized dates fall back to timegm/_mkgmtime for exact CRT parity. */
static s64 rtc_unix_from_civil_utc(const CellRtcDateTime* dt)
{
    s64 y  = (s64)dt->year;
    u32 mo = (u32)dt->month;
    u32 d  = (u32)dt->day;
    if (RTC_LIKELY(mo >= 1u && mo <= 12u && d >= 1u &&
                   dt->hour <= 23u && dt->minute <= 59u && dt->second <= 60u)) {
        u32 max_d = (u32)s_days_in_month[mo - 1u];
        if (RTC_UNLIKELY(mo == 2u && ((y % 4 == 0 && y % 100 != 0) || (y % 400 == 0))))
            max_d = 29u;
        if (RTC_LIKELY(d <= max_d)) {
            y -= (mo <= 2u);
            s64 era;
            if (RTC_LIKELY(y >= 0)) era = (s64)((u64)y / 400u);
            else                    era = (y - 399) / 400;
            u32 yoe  = (u32)(y - era * 400);
            u32 doy  = (153u * (mo > 2u ? mo - 3u : mo + 9u) + 2u) / 5u + d - 1u;
            u32 doe  = yoe * 365u + yoe / 4u - yoe / 100u + doy;
            s64 days = era * 146097 + (s64)doe - 719468;
            return days * 86400 + (s64)dt->hour * 3600 + (s64)dt->minute * 60 + (s64)dt->second;
        }
    }
    return rtc_unix_from_civil_utc_slow(dt);
}

/* Compute local-minus-UTC offset in seconds for Unix timestamp `now_sec`.
 * Cached per minute bucket in a single relaxed-atomic 64-bit word (DST transitions
 * align on minute boundaries; eliminates 2x mktime + gmtime_r + localtime_r). */
static RTC_ALIGN64 uint64_t s_tz_offset_cache = 0;

static RTC_NOINLINE RTC_COLD RTC_NOSTACKPROTECTOR s64 rtc_local_utc_offset_slow(s64 now_sec, uint64_t key)
{
    time_t now = (time_t)now_sec;
    struct tm local_tm;
#ifdef _WIN32
    localtime_s(&local_tm, &now);
#else
    localtime_r(&now, &local_tm);
#endif
    CellRtcDateTime local_dt;
    tm_to_datetime(&local_tm, 0, &local_dt);
    s64 offset_sec = rtc_unix_from_civil_utc(&local_dt) - now_sec;

    if (RTC_LIKELY(offset_sec > -0x40000LL && offset_sec < 0x40000LL &&
                   key > 0 && key < (1ULL << 45))) {
        uint64_t new_packed = (key << 19) | (uint64_t)(offset_sec + (s64)0x40000LL);
        rtc_store_rlx64(&s_tz_offset_cache, new_packed);
    }
    return offset_sec;
}

static RTC_FORCEINLINE s64 rtc_local_utc_offset_for(s64 now_sec)
{
    s64 bucket;
    if (RTC_LIKELY(now_sec >= 0)) bucket = (s64)((u64)now_sec / 60u);
    else                          bucket = (now_sec - 59) / 60;
    /* Bias bucket by +2^31 and offset by +0x40000 (19 bits covers +/-262143s > +/-14h). */
    uint64_t key = (uint64_t)(bucket + (s64)0x80000000LL);
    uint64_t packed = rtc_load_rlx64(&s_tz_offset_cache);
    if (RTC_LIKELY(packed != 0 && (packed >> 19) == key))
        return (s64)(packed & 0x7FFFFULL) - (s64)0x40000LL;
    return rtc_local_utc_offset_slow(now_sec, key);
}

/* Day of week names for RFC formatting */
static const char* s_dow_names[] = {
    "Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"
};
static const char* s_month_names[] = {
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"
};

static RTC_NOINLINE RTC_COLD void rtc_format_rfc2822_slow(char* dst, const CellRtcDateTime* dt,
                                                 int wday, s32 tz_minutes,
                                                 s32 tz_h, s32 tz_m)
{
    sprintf(dst, "%s, %02d %s %04d %02d:%02d:%02d %c%02d%02d",
            s_dow_names[wday],
            (int)dt->day,
            s_month_names[dt->month - 1u],
            (int)dt->year,
            (int)dt->hour,
            (int)dt->minute,
            (int)dt->second,
            tz_minutes >= 0 ? '+' : '-',
            tz_h, tz_m);
}

static RTC_NOINLINE RTC_COLD void rtc_format_rfc3339_slow(char* dst, const CellRtcDateTime* dt,
                                                 s32 tz_minutes, s32 tz_h, s32 tz_m)
{
    if (tz_minutes == 0) {
        sprintf(dst, "%04d-%02d-%02dT%02d:%02d:%02dZ",
                (int)dt->year,
                (int)dt->month,
                (int)dt->day,
                (int)dt->hour,
                (int)dt->minute,
                (int)dt->second);
    } else {
        sprintf(dst, "%04d-%02d-%02dT%02d:%02d:%02d%c%02d:%02d",
                (int)dt->year,
                (int)dt->month,
                (int)dt->day,
                (int)dt->hour,
                (int)dt->minute,
                (int)dt->second,
                tz_minutes >= 0 ? '+' : '-',
                tz_h, tz_m);
    }
}

/* ---------------------------------------------------------------------------
 * Guest/host dual-mode accessors.
 *
 * Public entry points receive GUEST addresses (the generic HLE adapter passes
 * PPC registers raw), but internal helpers (TickAdd*) call the same functions
 * with HOST stack locals. Values in guest memory are BIG-ENDIAN, so a plain
 * pointer translation is not enough — each field store must byte-swap.
 * Discriminate by value: guest EAs are < 4GB, host pointers are not.
 * -----------------------------------------------------------------------*/
static inline int rtc_is_guest(const void* p)
{
    return (uintptr_t)p - 1u < 0xFFFFFFFFull;
}
static char* rtc_str(char* p)
{
    return rtc_is_guest(p) ? (char*)(vm_base + (uint32_t)(uintptr_t)p) : p;
}
static u64 rtc_tick_read(const CellRtcTick* p)
{
    return rtc_is_guest(p) ? vm_read64((uint32_t)(uintptr_t)p) : p->tick;
}
static void rtc_tick_write(CellRtcTick* p, u64 t)
{
    if (rtc_is_guest(p)) vm_write64((uint32_t)(uintptr_t)p, t);
    else                 p->tick = t;
}
/* Read one tick from either guest or host storage, add delta, write it back. */
static inline void rtc_tick_add(CellRtcTick* pOut, const CellRtcTick* pIn, u64 delta)
{
    if (RTC_LIKELY(rtc_is_guest(pOut) && rtc_is_guest(pIn))) {
        const u32 ea_out = (u32)(uintptr_t)pOut;
        const u32 ea_in  = (u32)(uintptr_t)pIn;
        vm_write64(ea_out, vm_read64(ea_in) + delta);
        return;
    }
    rtc_tick_write(pOut, rtc_tick_read(pIn) + delta);
}
static RTC_NOINLINE RTC_COLD void rtc_dt_write_split(u32 ea, const CellRtcDateTime* v)
{
    const uint32_t w0 = ((uint32_t)v->year   << 16) | (uint32_t)v->month;
    const uint32_t w1 = ((uint32_t)v->day    << 16) | (uint32_t)v->hour;
    const uint32_t w2 = ((uint32_t)v->minute << 16) | (uint32_t)v->second;
    vm_write32(ea + 0,  w0);
    vm_write32(ea + 4,  w1);
    vm_write32(ea + 8,  w2);
    vm_write32(ea + 12, v->microsecond);
}
static void rtc_dt_write(CellRtcDateTime* p, const CellRtcDateTime* v)
{
    if (rtc_is_guest(p)) {
        uint32_t ea = (uint32_t)(uintptr_t)p;
        /* Pair the 16-bit fields into big-endian guest stores. Both 8-byte
         * stores must stay inside one 128-byte line: ea+8..ea+15 stays in the
         * same line as ea exactly when (ea & 127) <= 112. */
        if (RTC_LIKELY((ea & 127u) <= 112u)) {
            const uint64_t q0 = ((uint64_t)v->year   << 48) | ((uint64_t)v->month << 32) |
                                ((uint64_t)v->day    << 16) | (uint64_t)v->hour;
            const uint64_t q1 = ((uint64_t)v->minute << 48) | ((uint64_t)v->second << 32) |
                                (uint64_t)v->microsecond;
            vm_write64(ea + 0, q0);
            vm_write64(ea + 8, q1);
        } else {
            rtc_dt_write_split(ea, v);
        }
    } else {
        *p = *v;
    }
}
static void rtc_dt_read(const CellRtcDateTime* p, CellRtcDateTime* v)
{
    if (rtc_is_guest(p)) {
        uint32_t ea = (uint32_t)(uintptr_t)p;
        const uint64_t q0 = vm_read64(ea + 0);
        const uint64_t q1 = vm_read64(ea + 8);
        v->year        = (u16)(q0 >> 48);
        v->month       = (u16)(q0 >> 32);
        v->day         = (u16)(q0 >> 16);
        v->hour        = (u16)q0;
        v->minute      = (u16)(q1 >> 48);
        v->second      = (u16)(q1 >> 32);
        v->microsecond = (u32)q1;
    } else {
        *v = *p;
    }
}

/* ---------------------------------------------------------------------------
 * API implementations
 * -----------------------------------------------------------------------*/

RTC_NOSTACKPROTECTOR s32 cellRtcGetCurrentTick(CellRtcTick* pTick)
{
    if (!pTick)
        return CELL_EINVAL;

    u64 unix_sec;
    u32 usec;
    get_host_unix_sec_usec(&unix_sec, &usec);
    rtc_tick_write(pTick, unix_sec * USEC_PER_SEC + usec +
                          PS3_UNIX_EPOCH_DIFF * USEC_PER_SEC);

    return CELL_OK;
}

/* cellRtcGetCurrentClock(CellRtcDateTime* pClock, s32 iTimeZone) — UTC shifted
 * by iTimeZone minutes. LBP's boot path imports this (was missing entirely). */
RTC_NOSTACKPROTECTOR s32 cellRtcGetCurrentClock(CellRtcDateTime* pClock, s32 iTimeZone)
{
    if (!pClock)
        return CELL_EINVAL;

    u64 unix_sec;
    u32 usec;
    get_host_unix_sec_usec(&unix_sec, &usec);
    s64 t = (s64)unix_sec + (s64)iTimeZone * 60;

    CellRtcDateTime dt;
    rtc_civil_from_unix_utc(t, usec, &dt, NULL);
    rtc_dt_write(pClock, &dt);
    return CELL_OK;
}

RTC_NOSTACKPROTECTOR s32 cellRtcGetCurrentClockLocalTime(CellRtcDateTime* pClock)
{
    if (!pClock)
        return CELL_EINVAL;

    u64 unix_sec;
    u32 usec;
    get_host_unix_sec_usec(&unix_sec, &usec);
    s64 t = (s64)unix_sec;
    s64 offset_sec = rtc_local_utc_offset_for(t);

    CellRtcDateTime dt_l;
    rtc_civil_from_unix_utc(t + offset_sec, usec, &dt_l, NULL);
    rtc_dt_write(pClock, &dt_l);
    return CELL_OK;
}

RTC_NOSTACKPROTECTOR s32 cellRtcGetCurrentClockUtc(CellRtcDateTime* pClock)
{
    if (!pClock)
        return CELL_EINVAL;

    u64 unix_sec;
    u32 usec;
    get_host_unix_sec_usec(&unix_sec, &usec);

    CellRtcDateTime dt_u;
    rtc_civil_from_unix_utc((s64)unix_sec, usec, &dt_u, NULL);
    rtc_dt_write(pClock, &dt_u);
    return CELL_OK;
}

RTC_NOSTACKPROTECTOR s32 cellRtcGetTime_t(const CellRtcTick* pTick, s64* pTime)
{
    if (!pTick || !pTime)
        return CELL_EINVAL;

    {
        s64 t = tick_to_time_t(rtc_tick_read(pTick));
        if (rtc_is_guest(pTime)) vm_write64((uint32_t)(uintptr_t)pTime, (u64)t);
        else                     *pTime = t;
    }
    return CELL_OK;
}

RTC_NOSTACKPROTECTOR s32 cellRtcSetTime_t(CellRtcTick* pTick, s64 iTime)
{
    if (!pTick)
        return CELL_EINVAL;

    rtc_tick_write(pTick, time_t_to_tick(iTime));
    return CELL_OK;
}

RTC_NOSTACKPROTECTOR s32 cellRtcTickAddYears(CellRtcTick* pTick0, const CellRtcTick* pTick1, s32 iAdd)
{
    if (!pTick0 || !pTick1)
        return CELL_EINVAL;

    /* Convert tick to datetime, add years, convert back */
    CellRtcDateTime dt;
    cellRtcSetTick(&dt, pTick1);
    dt.year = (u16)((s32)dt.year + iAdd);

    /* Clamp Feb 29 -> Feb 28 if not leap year */
    if (dt.month == 2 && dt.day == 29 && !is_leap_year(dt.year))
        dt.day = 28;

    cellRtcGetTick(&dt, pTick0);
    return CELL_OK;
}

RTC_NOSTACKPROTECTOR s32 cellRtcTickAddMonths(CellRtcTick* pTick0, const CellRtcTick* pTick1, s32 iAdd)
{
    if (!pTick0 || !pTick1)
        return CELL_EINVAL;

    CellRtcDateTime dt;
    cellRtcSetTick(&dt, pTick1);

    s32 total_months = (s32)(dt.year - 1) * 12 + (s32)(dt.month - 1) + iAdd;
    if (total_months < 0) total_months = 0;

    dt.year  = (u16)(total_months / 12 + 1);
    dt.month = (u16)(total_months % 12 + 1);

    /* Clamp day */
    s32 max_day = cellRtcGetDaysInMonth((s32)dt.year, (s32)dt.month);
    if (dt.day > (u16)max_day)
        dt.day = (u16)max_day;

    cellRtcGetTick(&dt, pTick0);
    return CELL_OK;
}

s32 cellRtcTickAddDays(CellRtcTick* pTick0, const CellRtcTick* pTick1, s32 iAdd)
{
    if (!pTick0 || !pTick1)
        return CELL_EINVAL;

    rtc_tick_add(pTick0, pTick1, (u64)((s64)iAdd * 24LL * 3600LL * USEC_PER_SEC));
    return CELL_OK;
}

s32 cellRtcTickAddHours(CellRtcTick* pTick0, const CellRtcTick* pTick1, s32 iAdd)
{
    if (!pTick0 || !pTick1)
        return CELL_EINVAL;

    rtc_tick_add(pTick0, pTick1, (u64)((s64)iAdd * 3600LL * USEC_PER_SEC));
    return CELL_OK;
}

s32 cellRtcTickAddMinutes(CellRtcTick* pTick0, const CellRtcTick* pTick1, s32 iAdd)
{
    if (!pTick0 || !pTick1)
        return CELL_EINVAL;

    rtc_tick_add(pTick0, pTick1, (u64)((s64)iAdd * 60LL * USEC_PER_SEC));
    return CELL_OK;
}

s32 cellRtcTickAddSeconds(CellRtcTick* pTick0, const CellRtcTick* pTick1, s64 iAdd)
{
    if (!pTick0 || !pTick1)
        return CELL_EINVAL;

    rtc_tick_add(pTick0, pTick1, (u64)(iAdd * (s64)USEC_PER_SEC));
    return CELL_OK;
}

s32 cellRtcTickAddMicroseconds(CellRtcTick* pTick0, const CellRtcTick* pTick1, s64 iAdd)
{
    if (!pTick0 || !pTick1)
        return CELL_EINVAL;

    rtc_tick_add(pTick0, pTick1, (u64)iAdd);
    return CELL_OK;
}

RTC_NOSTACKPROTECTOR s32 cellRtcConvertLocalTimeToUtc(const CellRtcTick* pLocalTime, CellRtcTick* pUtc)
{
    if (!pLocalTime || !pUtc)
        return CELL_EINVAL;

    s64 offset_sec = rtc_local_utc_offset_for(get_host_time_sec_coarse());
    rtc_tick_write(pUtc, rtc_tick_read(pLocalTime) - (u64)(offset_sec * (s64)USEC_PER_SEC));
    return CELL_OK;
}

RTC_NOSTACKPROTECTOR s32 cellRtcConvertUtcToLocalTime(const CellRtcTick* pUtc, CellRtcTick* pLocalTime)
{
    if (!pUtc || !pLocalTime)
        return CELL_EINVAL;

    s64 offset_sec = rtc_local_utc_offset_for(get_host_time_sec_coarse());
    rtc_tick_write(pLocalTime, rtc_tick_read(pUtc) + (u64)(offset_sec * (s64)USEC_PER_SEC));
    return CELL_OK;
}

RTC_NOSTACKPROTECTOR s32 cellRtcFormatRfc2822(char* pszDateTime, const CellRtcTick* pTick, s32 iTimeZoneMinutes)
{
    if (!pszDateTime || !pTick)
        return CELL_EINVAL;

    /* Convert tick to time_t, apply timezone offset */
    s64 unix_time = tick_to_time_t(rtc_tick_read(pTick));
    unix_time += (s64)iTimeZoneMinutes * 60;

    CellRtcDateTime dt;
    int wday = 0;
    rtc_civil_from_unix_utc(unix_time, 0, &dt, &wday);

    const u32 tz_abs = (iTimeZoneMinutes < 0)
        ? (0u - (u32)iTimeZoneMinutes) : (u32)iTimeZoneMinutes;
    const s32 tz_h = (s32)(tz_abs / 60u);
    const s32 tz_m = (s32)(tz_abs - (u32)tz_h * 60u);
    char* dst = rtc_str(pszDateTime);

    if (RTC_LIKELY(unix_time >= -(s64)PS3_UNIX_EPOCH_DIFF && dt.year <= 9999u && tz_h <= 99)) {
        /* "Sun, 06 Nov 1994 08:49:37 +0000\0" (32 bytes) */
        memcpy(dst + 0, s_dow_names[wday], 3);
        dst[3] = ',';
        dst[4] = ' ';
        rtc_put2(dst + 5, dt.day);
        dst[7] = ' ';
        memcpy(dst + 8, s_month_names[dt.month - 1u], 3);
        dst[11] = ' ';
        rtc_put4(dst + 12, dt.year);
        dst[16] = ' ';
        rtc_put2(dst + 17, dt.hour);
        dst[19] = ':';
        rtc_put2(dst + 20, dt.minute);
        dst[22] = ':';
        rtc_put2(dst + 23, dt.second);
        dst[25] = ' ';
        dst[26] = (iTimeZoneMinutes >= 0) ? '+' : '-';
        rtc_put2(dst + 27, (u32)tz_h);
        rtc_put2(dst + 29, (u32)tz_m);
        dst[31] = '\0';
        return CELL_OK;
    }

    rtc_format_rfc2822_slow(dst, &dt, wday, iTimeZoneMinutes, tz_h, tz_m);

    return CELL_OK;
}

RTC_NOSTACKPROTECTOR s32 cellRtcFormatRfc3339(char* pszDateTime, const CellRtcTick* pTick, s32 iTimeZoneMinutes)
{
    if (!pszDateTime || !pTick)
        return CELL_EINVAL;

    s64 unix_time = tick_to_time_t(rtc_tick_read(pTick));
    unix_time += (s64)iTimeZoneMinutes * 60;

    CellRtcDateTime dt;
    rtc_civil_from_unix_utc(unix_time, 0, &dt, NULL);

    char* dst = rtc_str(pszDateTime);
    const u32 tz_abs = (iTimeZoneMinutes < 0)
        ? (0u - (u32)iTimeZoneMinutes) : (u32)iTimeZoneMinutes;
    const s32 tz_h = (s32)(tz_abs / 60u);
    const s32 tz_m = (s32)(tz_abs - (u32)tz_h * 60u);

    if (RTC_LIKELY(unix_time >= -(s64)PS3_UNIX_EPOCH_DIFF && dt.year <= 9999u && tz_h <= 99)) {
        /* "1994-11-06T08:49:37" (19 bytes) */
        rtc_put4(dst + 0, dt.year);
        dst[4] = '-';
        rtc_put2(dst + 5, dt.month);
        dst[7] = '-';
        rtc_put2(dst + 8, dt.day);
        dst[10] = 'T';
        rtc_put2(dst + 11, dt.hour);
        dst[13] = ':';
        rtc_put2(dst + 14, dt.minute);
        dst[16] = ':';
        rtc_put2(dst + 17, dt.second);
        if (iTimeZoneMinutes == 0) {
            dst[19] = 'Z';
            dst[20] = '\0';
        } else {
            dst[19] = (iTimeZoneMinutes >= 0) ? '+' : '-';
            rtc_put2(dst + 20, (u32)tz_h);
            dst[22] = ':';
            rtc_put2(dst + 23, (u32)tz_m);
            dst[25] = '\0';
        }
        return CELL_OK;
    }

    rtc_format_rfc3339_slow(dst, &dt, iTimeZoneMinutes, tz_h, tz_m);

    return CELL_OK;
}

RTC_NOSTACKPROTECTOR s32 cellRtcGetDayOfWeek(s32 year, s32 month, s32 day)
{
    int bdow = 0;
    if (blood_hybrid_rtc_get_day_of_week((int)year, (int)month, (int)day, &bdow))
        return (s32)bdow;
    /* Tomohiko Sakamoto's algorithm */
    static const int t[] = { 0, 3, 2, 5, 0, 3, 5, 1, 4, 6, 2, 4 };
    int y = year;
    if (month < 3) y -= 1;
    return (y + y/4 - y/100 + y/400 + t[month - 1] + day) % 7;
}

RTC_NOSTACKPROTECTOR s32 cellRtcGetDaysInMonth(s32 year, s32 month)
{
    int bdays = 0;
    if (blood_hybrid_rtc_get_days_in_month((int)year, (int)month, &bdays))
        return (s32)bdays;
    if (month < 1 || month > 12)
        return 0;

    if (month == 2 && is_leap_year(year))
        return 29;

    return s_days_in_month[month - 1];
}

RTC_NOSTACKPROTECTOR s32 cellRtcSetTick(CellRtcDateTime* pDateTime, const CellRtcTick* pTick)
{
    if (!pDateTime || !pTick)
        return CELL_EINVAL;

    u64 tick = rtc_tick_read(pTick);
    CellRtcDateTime dt_b;
    if (blood_hybrid_rtc_tick_to_datetime(tick, &dt_b.year, &dt_b.month, &dt_b.day,
                                          &dt_b.hour, &dt_b.minute, &dt_b.second,
                                          &dt_b.microsecond)) {
        rtc_dt_write(pDateTime, &dt_b);
        return CELL_OK;
    }

    u64 secs = tick / USEC_PER_SEC;
    u32 usec = (u32)(tick - secs * USEC_PER_SEC);
    s64 unix_time = tick_to_time_t_with_secs(tick, secs);

    CellRtcDateTime dt_s;
    rtc_civil_from_unix_utc(unix_time, usec, &dt_s, NULL);
    rtc_dt_write(pDateTime, &dt_s);
    return CELL_OK;
}

RTC_NOSTACKPROTECTOR s32 cellRtcGetTick(const CellRtcDateTime* pDateTime, CellRtcTick* pTick)
{
    if (!pDateTime || !pTick)
        return CELL_EINVAL;

    CellRtcDateTime dt_g;
    rtc_dt_read(pDateTime, &dt_g);
    u64 btick = 0;
    if (blood_hybrid_rtc_datetime_to_tick(dt_g.year, dt_g.month, dt_g.day,
                                          dt_g.hour, dt_g.minute, dt_g.second,
                                          dt_g.microsecond, &btick)) {
        rtc_tick_write(pTick, btick);
        return CELL_OK;
    }

    s64 tt = rtc_unix_from_civil_utc(&dt_g);
    rtc_tick_write(pTick, time_t_to_tick(tt) + dt_g.microsecond);
    return CELL_OK;
}
