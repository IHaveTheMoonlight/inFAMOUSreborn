/*
 * ps3recomp - cellAtrac HLE
 *
 * All-data-on-memory decoding of ATRAC3plus RIFF files, with looping. The
 * title hands over the whole .at3 file (SetDataAndGetMemSize), creates a
 * decoder, and then pulls one frame of float PCM per cellAtracDecode.
 *
 * Sample positions. FFmpeg's decoder output is a linear stream of 2048-sample
 * frames. The file's first audible sample sits at index
 *     first = fact[1] + 0x170
 * (0x170 is ATRAC3plus's own decoder delay -- the same constant PPSSPP uses),
 * and fact[0] audible samples follow. `smpl` loop points count from fact[2]
 * (fact[1] when the chunk has no third word). Checked on The Simpsons Arcade
 * Game's three tracks: first + fact[0] lands exactly on the last frame
 * boundary of the data chunk, and each loop spans the whole track.
 *
 * ponytail: no streaming (GetStreamDataInfo/AddStreamData/second buffer) and
 * no plain ATRAC3 -- nothing that runs needs them yet. A title that streams
 * gets a loud log line from SetDataAndGetMemSize; add the ring-buffer
 * bookkeeping then (PPSSPP's sceAtrac is the model).
 */

#include "cellAtrac.h"
#include "../../runtime/ppu/ppu_memory.h"
#include "../../third_party/at3_standalone/at3_bridge.h"
#include <stddef.h>
#include <stdio.h>
#include <string.h>

/* Optional SIMD byte-swap/interleave for the interleaved big-endian float
 * PCM output. Every path has the exact scalar tail below. These operate on
 * float bit patterns only, so IEEE results are bit-for-bit identical. */
#if (defined(_M_X64) || defined(__x86_64__) || defined(__i386__)) && defined(__AVX2__)
  #include <immintrin.h>
  #define ATRAC_SIMD_AVX2 1
#elif (defined(_M_X64) || defined(__x86_64__) || defined(__i386__)) && defined(__SSSE3__)
  #include <tmmintrin.h>
  #define ATRAC_SIMD_SSSE3 1
#elif defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
  #include <emmintrin.h>
  #define ATRAC_SIMD_SSE2 1
#endif
#if defined(__aarch64__) && (defined(__ARM_NEON) || defined(__ARM_NEON__))
  #include <arm_neon.h>
  #define ATRAC_SIMD_NEON 1
#endif
#if defined(ATRAC_SIMD_AVX2) || defined(ATRAC_SIMD_SSSE3) || \
    defined(ATRAC_SIMD_SSE2) || defined(ATRAC_SIMD_NEON)
  #define ATRAC_SIMD_VEC4 1
#endif

/* Keep the large pack loops and the frame decoder out of cellAtracDecode's
 * hot frame: inlining all of them made both GCC and Clang spill layout state
 * around the calls and forced a stack canary on every Decode call. */
#if defined(__clang__) || defined(__GNUC__)
  #define ATRAC_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
  #define ATRAC_NOINLINE __declspec(noinline)
#else
  #define ATRAC_NOINLINE
#endif

#define AT3P_SAMPLES   2048
#define AT3P_DELAY     0x170
#define ATRAC_MAX_SLOTS 16

typedef struct {
    u32 channels, block_align;
    u32 data_off, data_bytes;  /* the data chunk, relative to the file start */
    s32 first, end;            /* decoder-stream indices; end is exclusive   */
    s32 loop_start, loop_end;  /* same space, loop_end exclusive; -1 = none  */
} AtracTrackInfo;

typedef struct {
    u32 handle_ea;             /* 0 = free */
    const u8* file;
    AtracTrackInfo t;
    void* dec;
    s32 pos;                   /* next decoder-stream index to output */
    s32 loop_num;              /* -1 forever, 0 none, n more laps */
    s32 next_frame;            /* frame the decoder expects next */
    s32 pcm_frame;             /* frame held in pcm[], -1 = none */
    float pcm[2][AT3P_SAMPLES];
    AtracTrackInfo parse_tmp;  /* SetData parse target, off the stack */
} AtracSlot;

static AtracSlot s_slots[ATRAC_MAX_SLOTS];
static u32 s_slots_used;   /* bit i set iff s_slots[i].handle_ea != 0 */
static AtracSlot* s_slot_hint;

static inline int atrac_ctz32(u32 v)
{
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_ctz(v);
#else
    int n = 0;
    if ((v & 0xFFFFu) == 0u) { n += 16; v >>= 16; }
    if ((v & 0xFFu) == 0u)   { n += 8;  v >>= 8;  }
    if ((v & 0xFu) == 0u)    { n += 4;  v >>= 4;  }
    if ((v & 0x3u) == 0u)    { n += 2;  v >>= 2;  }
    if ((v & 0x1u) == 0u)    { n += 1; }
    return n;
#endif
}

static u32 le32(const u8* p) { return p[0] | p[1] << 8 | p[2] << 16 | (u32)p[3] << 24; }
static u16 le16(const u8* p) { return (u16)(p[0] | p[1] << 8); }

/* The ATRAC3plus subformat GUID of a WAVE_FORMAT_EXTENSIBLE fmt chunk. */
static const u8 k_at3p_guid[16] = { 0xBF, 0xAA, 0x23, 0xE9, 0x58, 0xCB, 0x71, 0x44,
                                    0xA1, 0x19, 0xFF, 0xFA, 0x01, 0xE4, 0xCE, 0x62 };

/* Parses a RIFF .at3 header. Returns 0 or a CELL_ATRAC_ERROR_*. */
int atrac_parse_riff(const u8* f, u32 bytes, AtracTrackInfo* t)
{
    memset(t, 0, sizeof(*t));
    t->loop_start = t->loop_end = -1;
    if (bytes < 12 || memcmp(f, "RIFF", 4) || memcmp(f + 8, "WAVE", 4))
        return (int)CELL_ATRAC_ERROR_UNKNOWN_FORMAT;
    u32 total = 0, off1 = 0, off2 = 0, has_fact = 0, lstart = 0, lend = 0, has_loop = 0;
    u32 o = 12;
    while (o + 8 <= bytes && !t->data_off) {
        const u8* c = f + o;
        const u32 cs = le32(c + 4);
        if (!memcmp(c, "fmt ", 4)) {
            if (o + 8 + 40 > bytes || cs < 40 || le16(c + 8) != 0xFFFE ||
                memcmp(c + 8 + 24, k_at3p_guid, 16))
                return (int)CELL_ATRAC_ERROR_UNKNOWN_FORMAT;   /* ATRAC3plus only */
            t->channels = le16(c + 10);
            t->block_align = le16(c + 20);
        } else if (!memcmp(c, "fact", 4) && cs >= 8 && o + 16 <= bytes) {
            has_fact = 1;
            total = le32(c + 8);
            off1 = le32(c + 12);
            off2 = (cs >= 12 && o + 20 <= bytes) ? le32(c + 16) : off1;
        } else if (!memcmp(c, "smpl", 4) && cs >= 36 + 24 && o + 8 + 60 <= bytes &&
                   le32(c + 8 + 28)) {
            has_loop = 1;
            lstart = le32(c + 8 + 36 + 8);
            lend = le32(c + 8 + 36 + 12);
        } else if (!memcmp(c, "data", 4)) {
            t->data_off = o + 8;
            t->data_bytes = cs;
        }
        o += 8 + cs;
    }
    if (!t->data_off || !t->block_align || t->channels < 1 || t->channels > 2)
        return (int)CELL_ATRAC_ERROR_ILLEGAL_DATA;
    const s32 stream = (s32)(t->data_bytes / t->block_align) * AT3P_SAMPLES;
    t->first = (s32)off1 + AT3P_DELAY;
    t->end = has_fact ? t->first + (s32)total : stream;
    if (t->end > stream) t->end = stream;
    if (has_loop && lend >= lstart && lstart >= off2) {
        t->loop_start = t->first + (s32)(lstart - off2);
        t->loop_end = t->first + (s32)(lend - off2) + 1;
        if (t->loop_end > t->end) t->loop_end = t->end;
    }
    return 0;
}

static ATRAC_NOINLINE AtracSlot* slot_of_slow(u32 handle_ea)
{
    if (!handle_ea) {
        /* Free-slot lookup used by SetData: handle_ea == 0 means unused. */
        u32 free_mask = ~s_slots_used & ((1u << ATRAC_MAX_SLOTS) - 1u);
        if (!free_mask) return NULL;
        return &s_slots[atrac_ctz32(free_mask)];
    }
    u32 mask = s_slots_used;
    while (mask) {
        int i = atrac_ctz32(mask);
        mask &= mask - 1u;
        if (s_slots[i].handle_ea == handle_ea) {
            s_slot_hint = &s_slots[i];
            return &s_slots[i];
        }
    }
    return NULL;
}

/* Hot lookup: the last-used slot hits in a couple of loads, keeping the
 * entry points leaf functions; the free-slot/miss scan stays out of line. */
static inline AtracSlot* slot_of(u32 handle_ea)
{
    AtracSlot* const hint = s_slot_hint;
    if (handle_ea && hint && hint->handle_ea == handle_ea)
        return hint;
    return slot_of_slow(handle_ea);
}

/* Puts decoder-stream frame k in s->pcm, decoding forward from wherever the
 * decoder is. The decoder overlaps adjacent frames, so a jump backwards
 * restarts one frame early and discards that frame's output. */
static PPU_MEM_NOINLINE void atrac_log_bad_riff(u32 rc)
{
    fprintf(stderr, "[cellAtrac] SetData: not an ATRAC3plus file (0x%08X)\n", rc);
}

static PPU_MEM_NOINLINE void atrac_log_short_data(u32 have, u32 need)
{
    fprintf(stderr, "[cellAtrac] SetData: %u of %u bytes on memory -- STREAMING is "
                    "not implemented; this track will decode garbage\n",
            have, need);
}

static PPU_MEM_NOINLINE void atrac_log_setdata(u32 handle, u32 channels, u32 frames,
                                               s32 first, s32 end, s32 loop_start,
                                               s32 loop_end)
{
    fprintf(stderr, "[cellAtrac] SetData handle=0x%08X ch=%u frames=%u first=%d end=%d loop=[%d,%d)\n",
            handle, channels, frames, first, end, loop_start, loop_end);
}

static ATRAC_NOINLINE int decode_frame(AtracSlot* s, s32 k)
{
    if (s->pcm_frame == k) return 0;
    if (s->next_frame > k) {
        at3p_flush(s->dec);
        s->next_frame = k > 0 ? k - 1 : 0;
    }
    const u32 block_align = s->t.block_align;
    const u8* frame = s->file + s->t.data_off +
                      (u32)s->next_frame * block_align;
    while (s->next_frame <= k) {
        /* Use pcm_frame as the out-count slot so no address-taken local
         * forces a stack canary on every decoded frame; it is overwritten
         * with k below and the decoder resets *samples to 0 itself. */
        if (at3p_decode(s->dec, s->pcm[0], s->pcm[1], &s->pcm_frame, frame,
                        (int)block_align) < 0 || s->pcm_frame != AT3P_SAMPLES) {
            /* A bad frame decodes as silence rather than ending the track. */
            memset(s->pcm, 0, sizeof(s->pcm));
        }
        s->next_frame++;
        if (s->next_frame <= k) frame += block_align;
    }
    s->pcm_frame = k;
    return 0;
}

static int looping(const AtracSlot* s) { return s->t.loop_start >= 0 && s->loop_num != 0; }

s32 cellAtracSetDataAndGetMemSize(u32 pHandle, u32 pucBufferAddr, u32 uiReadByte,
                                  u32 uiBufferByte, u32 puiWorkMemByte)
{
    if (!pHandle || !pucBufferAddr) return (s32)CELL_ATRAC_ERROR_API_FAIL;
    AtracSlot* s = slot_of_slow(pHandle);
    if (!s) s = slot_of_slow(0);
    if (!s) return (s32)CELL_ATRAC_ERROR_API_FAIL;
    const u8* file = vm_base + pucBufferAddr;
    /* Parse into scratch inside the slot (past all live fields) so the
     * caller needs no stack struct/canary; on failure the live slot is
     * still untouched and the next SetData overwrites the scratch. */
    AtracTrackInfo* t = &s->parse_tmp;
    int rc = atrac_parse_riff(file, uiReadByte, t);
    if (rc) {
        atrac_log_bad_riff((u32)rc);
        return rc;
    }
    if (uiReadByte < t->data_off + t->data_bytes)
        atrac_log_short_data(uiReadByte, t->data_off + t->data_bytes);
    if (s->dec) at3p_close(s->dec);
    const int slot_idx = (int)(s - s_slots);
    memset(s, 0, offsetof(AtracSlot, parse_tmp));
    s_slots_used |= (1u << slot_idx);
    s->handle_ea = pHandle;
    s_slot_hint = s;
    s->file = file;
    s->t = *t;
    s->pos = t->first;
    s->next_frame = 0;         /* start of the stream, like the console */
    s->pcm_frame = -1;
    (void)uiBufferByte;
    if (puiWorkMemByte) vm_write32(puiWorkMemByte, 0x1000);
    atrac_log_setdata(pHandle, t->channels, t->data_bytes / t->block_align,
                      t->first, t->end, t->loop_start, t->loop_end);
    return CELL_OK;
}

s32 cellAtracCreateDecoder(u32 pHandle, u32 pucWorkMem, u32 uiPpuThreadPriority,
                           u32 uiSpuThreadPriority)
{
    (void)pucWorkMem; (void)uiPpuThreadPriority; (void)uiSpuThreadPriority;
    AtracSlot* s = slot_of(pHandle);
    if (!s) return (s32)CELL_ATRAC_ERROR_UNSET_DATA;
    if (s->dec) return (s32)CELL_ATRAC_ERROR_DECODER_WAS_CREATED;
    /* Pass the slot field directly (u32/int are corresponding types) so no
     * address-taken local forces a stack canary here; parse rejects 0. */
    s->dec = at3p_open((int)s->t.channels, (int*)&s->t.block_align);
    return s->dec ? CELL_OK : (s32)CELL_ATRAC_ERROR_API_FAIL;
}

s32 cellAtracCreateDecoderExt(u32 pHandle, u32 pucWorkMem, u32 uiPpuThreadPriority,
                              u32 pExtRes)
{
    (void)pExtRes;
    return cellAtracCreateDecoder(pHandle, pucWorkMem, uiPpuThreadPriority, 0);
}

s32 cellAtracDeleteDecoder(u32 pHandle)
{
    AtracSlot* s = slot_of(pHandle);
    if (!s) return (s32)CELL_ATRAC_ERROR_UNSET_DATA;
    if (s->dec) at3p_close(s->dec);
    const int slot_idx = (int)(s - s_slots);
    memset(s, 0, sizeof(*s));
    s_slots_used &= ~(1u << slot_idx);
    if (s_slot_hint == s) s_slot_hint = NULL;
    return CELL_OK;
}

static inline void atrac_store_be32(u8* dst, u32 bits)
{
    const u32 raw = ps3_bswap32(bits);
    memcpy(dst, &raw, 4);
}

#if defined(ATRAC_SIMD_SSE2)
static inline __m128i atrac_bswap32x4_sse2(__m128i v)
{
    v = _mm_or_si128(_mm_slli_epi16(v, 8), _mm_srli_epi16(v, 8));
    /* Swap the 16-bit halves of all four lanes with two shuffles instead of
     * a shift/or pair (saves one uop per 4 samples on SSE2-only targets). */
    v = _mm_shufflelo_epi16(v, _MM_SHUFFLE(2,3,0,1));
    return _mm_shufflehi_epi16(v, _MM_SHUFFLE(2,3,0,1));
}
#endif

static inline void atrac_pack_stereo_one(u8* dst, const float* p0,
                                         const float* p1, s32 i)
{
    u32 b0, b1;
    memcpy(&b0, &p0[i], 4);
    memcpy(&b1, &p1[i], 4);
    atrac_store_be32(dst + (size_t)i * 8u, b0);
    atrac_store_be32(dst + (size_t)i * 8u + 4u, b1);
}

static inline void atrac_pack_mono_one(u8* dst, const float* p0, s32 i)
{
    u32 b0;
    memcpy(&b0, &p0[i], 4);
    atrac_store_be32(dst + (size_t)i * 4u, b0);
}

/* Pack host float PCM as interleaved big-endian float words (same byte order
 * ps3_bswap32 + memcpy produces). The vector loops are unrolled to fill
 * 128-byte / 64-byte output lines per iteration; the scalar tail is exact. */
static ATRAC_NOINLINE void atrac_pack_pcm_stereo_be(u8* dst, const float* p0, const float* p1, s32 n)
{
    s32 i = 0;
#if defined(ATRAC_SIMD_AVX2)
    const __m256i shuf = _mm256_setr_epi8(
        3, 2, 1, 0,  7, 6, 5, 4, 11,10, 9, 8, 15,14,13,12,
        3, 2, 1, 0,  7, 6, 5, 4, 11,10, 9, 8, 15,14,13,12);
    const __m128i shuf128 = _mm_setr_epi8(
        3, 2, 1, 0,  7, 6, 5, 4, 11,10, 9, 8, 15,14,13,12);
    for (; i + 16 <= n; i += 16) {
        const __m256i l0 = _mm256_shuffle_epi8(
            _mm256_castps_si256(_mm256_loadu_ps(p0 + i)), shuf);
        const __m256i r0 = _mm256_shuffle_epi8(
            _mm256_castps_si256(_mm256_loadu_ps(p1 + i)), shuf);
        const __m256i l1 = _mm256_shuffle_epi8(
            _mm256_castps_si256(_mm256_loadu_ps(p0 + i + 8)), shuf);
        const __m256i r1 = _mm256_shuffle_epi8(
            _mm256_castps_si256(_mm256_loadu_ps(p1 + i + 8)), shuf);
        const __m256i lo0 = _mm256_unpacklo_epi32(l0, r0);
        const __m256i hi0 = _mm256_unpackhi_epi32(l0, r0);
        const __m256i lo1 = _mm256_unpacklo_epi32(l1, r1);
        const __m256i hi1 = _mm256_unpackhi_epi32(l1, r1);
        u8* d = dst + (size_t)i * 8u;
        _mm256_storeu_si256((__m256i*)(void*)d,
                            _mm256_permute2x128_si256(lo0, hi0, 0x20));
        _mm256_storeu_si256((__m256i*)(void*)(d + 32),
                            _mm256_permute2x128_si256(lo0, hi0, 0x31));
        _mm256_storeu_si256((__m256i*)(void*)(d + 64),
                            _mm256_permute2x128_si256(lo1, hi1, 0x20));
        _mm256_storeu_si256((__m256i*)(void*)(d + 96),
                            _mm256_permute2x128_si256(lo1, hi1, 0x31));
    }
    for (; i + 8 <= n; i += 8) {
        const __m256i l = _mm256_shuffle_epi8(
            _mm256_castps_si256(_mm256_loadu_ps(p0 + i)), shuf);
        const __m256i r = _mm256_shuffle_epi8(
            _mm256_castps_si256(_mm256_loadu_ps(p1 + i)), shuf);
        const __m256i lo = _mm256_unpacklo_epi32(l, r);
        const __m256i hi = _mm256_unpackhi_epi32(l, r);
        _mm256_storeu_si256((__m256i*)(void*)(dst + (size_t)i * 8u),
                            _mm256_permute2x128_si256(lo, hi, 0x20));
        _mm256_storeu_si256((__m256i*)(void*)(dst + (size_t)i * 8u + 32u),
                            _mm256_permute2x128_si256(lo, hi, 0x31));
    }
    for (; i + 4 <= n; i += 4) {
        const __m128i l = _mm_shuffle_epi8(
            _mm_castps_si128(_mm_loadu_ps(p0 + i)), shuf128);
        const __m128i r = _mm_shuffle_epi8(
            _mm_castps_si128(_mm_loadu_ps(p1 + i)), shuf128);
        _mm_storeu_si128((__m128i*)(void*)(dst + (size_t)i * 8u),
                         _mm_unpacklo_epi32(l, r));
        _mm_storeu_si128((__m128i*)(void*)(dst + (size_t)i * 8u + 16u),
                         _mm_unpackhi_epi32(l, r));
    }
#elif defined(ATRAC_SIMD_SSSE3)
    const __m128i shuf = _mm_setr_epi8(
        3, 2, 1, 0,  7, 6, 5, 4, 11,10, 9, 8, 15,14,13,12);
    for (; i + 16 <= n; i += 16) {
        const __m128i l0 = _mm_shuffle_epi8(
            _mm_castps_si128(_mm_loadu_ps(p0 + i)), shuf);
        const __m128i r0 = _mm_shuffle_epi8(
            _mm_castps_si128(_mm_loadu_ps(p1 + i)), shuf);
        const __m128i l1 = _mm_shuffle_epi8(
            _mm_castps_si128(_mm_loadu_ps(p0 + i + 4)), shuf);
        const __m128i r1 = _mm_shuffle_epi8(
            _mm_castps_si128(_mm_loadu_ps(p1 + i + 4)), shuf);
        const __m128i l2 = _mm_shuffle_epi8(
            _mm_castps_si128(_mm_loadu_ps(p0 + i + 8)), shuf);
        const __m128i r2 = _mm_shuffle_epi8(
            _mm_castps_si128(_mm_loadu_ps(p1 + i + 8)), shuf);
        const __m128i l3 = _mm_shuffle_epi8(
            _mm_castps_si128(_mm_loadu_ps(p0 + i + 12)), shuf);
        const __m128i r3 = _mm_shuffle_epi8(
            _mm_castps_si128(_mm_loadu_ps(p1 + i + 12)), shuf);
        u8* d = dst + (size_t)i * 8u;
        _mm_storeu_si128((__m128i*)(void*)d,         _mm_unpacklo_epi32(l0, r0));
        _mm_storeu_si128((__m128i*)(void*)(d + 16),  _mm_unpackhi_epi32(l0, r0));
        _mm_storeu_si128((__m128i*)(void*)(d + 32),  _mm_unpacklo_epi32(l1, r1));
        _mm_storeu_si128((__m128i*)(void*)(d + 48),  _mm_unpackhi_epi32(l1, r1));
        _mm_storeu_si128((__m128i*)(void*)(d + 64),  _mm_unpacklo_epi32(l2, r2));
        _mm_storeu_si128((__m128i*)(void*)(d + 80),  _mm_unpackhi_epi32(l2, r2));
        _mm_storeu_si128((__m128i*)(void*)(d + 96),  _mm_unpacklo_epi32(l3, r3));
        _mm_storeu_si128((__m128i*)(void*)(d + 112), _mm_unpackhi_epi32(l3, r3));
    }
    for (; i + 8 <= n; i += 8) {
        const __m128i l0 = _mm_shuffle_epi8(
            _mm_castps_si128(_mm_loadu_ps(p0 + i)), shuf);
        const __m128i r0 = _mm_shuffle_epi8(
            _mm_castps_si128(_mm_loadu_ps(p1 + i)), shuf);
        const __m128i l1 = _mm_shuffle_epi8(
            _mm_castps_si128(_mm_loadu_ps(p0 + i + 4)), shuf);
        const __m128i r1 = _mm_shuffle_epi8(
            _mm_castps_si128(_mm_loadu_ps(p1 + i + 4)), shuf);
        u8* d = dst + (size_t)i * 8u;
        _mm_storeu_si128((__m128i*)(void*)d,         _mm_unpacklo_epi32(l0, r0));
        _mm_storeu_si128((__m128i*)(void*)(d + 16),  _mm_unpackhi_epi32(l0, r0));
        _mm_storeu_si128((__m128i*)(void*)(d + 32),  _mm_unpacklo_epi32(l1, r1));
        _mm_storeu_si128((__m128i*)(void*)(d + 48),  _mm_unpackhi_epi32(l1, r1));
    }
    for (; i + 4 <= n; i += 4) {
        const __m128i l = _mm_shuffle_epi8(
            _mm_castps_si128(_mm_loadu_ps(p0 + i)), shuf);
        const __m128i r = _mm_shuffle_epi8(
            _mm_castps_si128(_mm_loadu_ps(p1 + i)), shuf);
        _mm_storeu_si128((__m128i*)(void*)(dst + (size_t)i * 8u),
                         _mm_unpacklo_epi32(l, r));
        _mm_storeu_si128((__m128i*)(void*)(dst + (size_t)i * 8u + 16u),
                         _mm_unpackhi_epi32(l, r));
    }
#elif defined(ATRAC_SIMD_SSE2)
    for (; i + 16 <= n; i += 16) {
        const __m128i l0 = atrac_bswap32x4_sse2(
            _mm_castps_si128(_mm_loadu_ps(p0 + i)));
        const __m128i r0 = atrac_bswap32x4_sse2(
            _mm_castps_si128(_mm_loadu_ps(p1 + i)));
        const __m128i l1 = atrac_bswap32x4_sse2(
            _mm_castps_si128(_mm_loadu_ps(p0 + i + 4)));
        const __m128i r1 = atrac_bswap32x4_sse2(
            _mm_castps_si128(_mm_loadu_ps(p1 + i + 4)));
        const __m128i l2 = atrac_bswap32x4_sse2(
            _mm_castps_si128(_mm_loadu_ps(p0 + i + 8)));
        const __m128i r2 = atrac_bswap32x4_sse2(
            _mm_castps_si128(_mm_loadu_ps(p1 + i + 8)));
        const __m128i l3 = atrac_bswap32x4_sse2(
            _mm_castps_si128(_mm_loadu_ps(p0 + i + 12)));
        const __m128i r3 = atrac_bswap32x4_sse2(
            _mm_castps_si128(_mm_loadu_ps(p1 + i + 12)));
        u8* d = dst + (size_t)i * 8u;
        _mm_storeu_si128((__m128i*)(void*)d,         _mm_unpacklo_epi32(l0, r0));
        _mm_storeu_si128((__m128i*)(void*)(d + 16),  _mm_unpackhi_epi32(l0, r0));
        _mm_storeu_si128((__m128i*)(void*)(d + 32),  _mm_unpacklo_epi32(l1, r1));
        _mm_storeu_si128((__m128i*)(void*)(d + 48),  _mm_unpackhi_epi32(l1, r1));
        _mm_storeu_si128((__m128i*)(void*)(d + 64),  _mm_unpacklo_epi32(l2, r2));
        _mm_storeu_si128((__m128i*)(void*)(d + 80),  _mm_unpackhi_epi32(l2, r2));
        _mm_storeu_si128((__m128i*)(void*)(d + 96),  _mm_unpacklo_epi32(l3, r3));
        _mm_storeu_si128((__m128i*)(void*)(d + 112), _mm_unpackhi_epi32(l3, r3));
    }
    for (; i + 8 <= n; i += 8) {
        const __m128i l0 = atrac_bswap32x4_sse2(
            _mm_castps_si128(_mm_loadu_ps(p0 + i)));
        const __m128i r0 = atrac_bswap32x4_sse2(
            _mm_castps_si128(_mm_loadu_ps(p1 + i)));
        const __m128i l1 = atrac_bswap32x4_sse2(
            _mm_castps_si128(_mm_loadu_ps(p0 + i + 4)));
        const __m128i r1 = atrac_bswap32x4_sse2(
            _mm_castps_si128(_mm_loadu_ps(p1 + i + 4)));
        u8* d = dst + (size_t)i * 8u;
        _mm_storeu_si128((__m128i*)(void*)d,        _mm_unpacklo_epi32(l0, r0));
        _mm_storeu_si128((__m128i*)(void*)(d + 16), _mm_unpackhi_epi32(l0, r0));
        _mm_storeu_si128((__m128i*)(void*)(d + 32), _mm_unpacklo_epi32(l1, r1));
        _mm_storeu_si128((__m128i*)(void*)(d + 48), _mm_unpackhi_epi32(l1, r1));
    }
    for (; i + 4 <= n; i += 4) {
        const __m128i l = atrac_bswap32x4_sse2(
            _mm_castps_si128(_mm_loadu_ps(p0 + i)));
        const __m128i r = atrac_bswap32x4_sse2(
            _mm_castps_si128(_mm_loadu_ps(p1 + i)));
        _mm_storeu_si128((__m128i*)(void*)(dst + (size_t)i * 8u),
                         _mm_unpacklo_epi32(l, r));
        _mm_storeu_si128((__m128i*)(void*)(dst + (size_t)i * 8u + 16u),
                         _mm_unpackhi_epi32(l, r));
    }
#elif defined(ATRAC_SIMD_NEON)
    for (; i + 16 <= n; i += 16) {
        const uint32x4_t l0 = vreinterpretq_u32_u8(vrev32q_u8(
            vreinterpretq_u8_f32(vld1q_f32(p0 + i))));
        const uint32x4_t r0 = vreinterpretq_u32_u8(vrev32q_u8(
            vreinterpretq_u8_f32(vld1q_f32(p1 + i))));
        const uint32x4_t l1 = vreinterpretq_u32_u8(vrev32q_u8(
            vreinterpretq_u8_f32(vld1q_f32(p0 + i + 4))));
        const uint32x4_t r1 = vreinterpretq_u32_u8(vrev32q_u8(
            vreinterpretq_u8_f32(vld1q_f32(p1 + i + 4))));
        const uint32x4_t l2 = vreinterpretq_u32_u8(vrev32q_u8(
            vreinterpretq_u8_f32(vld1q_f32(p0 + i + 8))));
        const uint32x4_t r2 = vreinterpretq_u32_u8(vrev32q_u8(
            vreinterpretq_u8_f32(vld1q_f32(p1 + i + 8))));
        const uint32x4_t l3 = vreinterpretq_u32_u8(vrev32q_u8(
            vreinterpretq_u8_f32(vld1q_f32(p0 + i + 12))));
        const uint32x4_t r3 = vreinterpretq_u32_u8(vrev32q_u8(
            vreinterpretq_u8_f32(vld1q_f32(p1 + i + 12))));
        uint32_t* d = (uint32_t*)(void*)(dst + (size_t)i * 8u);
        vst1q_u32(d,      vzip1q_u32(l0, r0));
        vst1q_u32(d + 4,  vzip2q_u32(l0, r0));
        vst1q_u32(d + 8,  vzip1q_u32(l1, r1));
        vst1q_u32(d + 12, vzip2q_u32(l1, r1));
        vst1q_u32(d + 16, vzip1q_u32(l2, r2));
        vst1q_u32(d + 20, vzip2q_u32(l2, r2));
        vst1q_u32(d + 24, vzip1q_u32(l3, r3));
        vst1q_u32(d + 28, vzip2q_u32(l3, r3));
    }
    for (; i + 8 <= n; i += 8) {
        const uint32x4_t l0 = vreinterpretq_u32_u8(vrev32q_u8(
            vreinterpretq_u8_f32(vld1q_f32(p0 + i))));
        const uint32x4_t r0 = vreinterpretq_u32_u8(vrev32q_u8(
            vreinterpretq_u8_f32(vld1q_f32(p1 + i))));
        const uint32x4_t l1 = vreinterpretq_u32_u8(vrev32q_u8(
            vreinterpretq_u8_f32(vld1q_f32(p0 + i + 4))));
        const uint32x4_t r1 = vreinterpretq_u32_u8(vrev32q_u8(
            vreinterpretq_u8_f32(vld1q_f32(p1 + i + 4))));
        uint32_t* d = (uint32_t*)(void*)(dst + (size_t)i * 8u);
        vst1q_u32(d,      vzip1q_u32(l0, r0));
        vst1q_u32(d + 4,  vzip2q_u32(l0, r0));
        vst1q_u32(d + 8,  vzip1q_u32(l1, r1));
        vst1q_u32(d + 12, vzip2q_u32(l1, r1));
    }
    for (; i + 4 <= n; i += 4) {
        const uint32x4_t l = vreinterpretq_u32_u8(vrev32q_u8(
            vreinterpretq_u8_f32(vld1q_f32(p0 + i))));
        const uint32x4_t r = vreinterpretq_u32_u8(vrev32q_u8(
            vreinterpretq_u8_f32(vld1q_f32(p1 + i))));
        vst1q_u32((uint32_t*)(void*)(dst + (size_t)i * 8u), vzip1q_u32(l, r));
        vst1q_u32((uint32_t*)(void*)(dst + (size_t)i * 8u + 16u), vzip2q_u32(l, r));
    }
#endif
#if defined(ATRAC_SIMD_VEC4)
    /* The 4-sample vector loop leaves at most three samples. Spell the tail
     * out as straight branches so Clang does not auto-vectorise it into a
     * bloated alias-checked epilogue with six callee-saved pushes. */
    if (i < n) { atrac_pack_stereo_one(dst, p0, p1, i); i++; }
    if (i < n) { atrac_pack_stereo_one(dst, p0, p1, i); i++; }
    if (i < n) { atrac_pack_stereo_one(dst, p0, p1, i); }
#else
    for (; i < n; i++) atrac_pack_stereo_one(dst, p0, p1, i);
#endif
}

static ATRAC_NOINLINE void atrac_pack_pcm_mono_be(u8* dst, const float* p0, s32 n)
{
    s32 i = 0;
#if defined(ATRAC_SIMD_AVX2)
    const __m256i shuf = _mm256_setr_epi8(
        3, 2, 1, 0,  7, 6, 5, 4, 11,10, 9, 8, 15,14,13,12,
        3, 2, 1, 0,  7, 6, 5, 4, 11,10, 9, 8, 15,14,13,12);
    const __m128i shuf128 = _mm_setr_epi8(
        3, 2, 1, 0,  7, 6, 5, 4, 11,10, 9, 8, 15,14,13,12);
    for (; i + 32 <= n; i += 32) {
        const __m256i v0 = _mm256_shuffle_epi8(
            _mm256_castps_si256(_mm256_loadu_ps(p0 + i)), shuf);
        const __m256i v1 = _mm256_shuffle_epi8(
            _mm256_castps_si256(_mm256_loadu_ps(p0 + i + 8)), shuf);
        const __m256i v2 = _mm256_shuffle_epi8(
            _mm256_castps_si256(_mm256_loadu_ps(p0 + i + 16)), shuf);
        const __m256i v3 = _mm256_shuffle_epi8(
            _mm256_castps_si256(_mm256_loadu_ps(p0 + i + 24)), shuf);
        u8* d = dst + (size_t)i * 4u;
        _mm256_storeu_si256((__m256i*)(void*)d,         v0);
        _mm256_storeu_si256((__m256i*)(void*)(d + 32),  v1);
        _mm256_storeu_si256((__m256i*)(void*)(d + 64),  v2);
        _mm256_storeu_si256((__m256i*)(void*)(d + 96),  v3);
    }
    for (; i + 16 <= n; i += 16) {
        const __m256i v0 = _mm256_shuffle_epi8(
            _mm256_castps_si256(_mm256_loadu_ps(p0 + i)), shuf);
        const __m256i v1 = _mm256_shuffle_epi8(
            _mm256_castps_si256(_mm256_loadu_ps(p0 + i + 8)), shuf);
        u8* d = dst + (size_t)i * 4u;
        _mm256_storeu_si256((__m256i*)(void*)d,        v0);
        _mm256_storeu_si256((__m256i*)(void*)(d + 32), v1);
    }
    for (; i + 8 <= n; i += 8) {
        const __m256i v = _mm256_shuffle_epi8(
            _mm256_castps_si256(_mm256_loadu_ps(p0 + i)), shuf);
        _mm256_storeu_si256((__m256i*)(void*)(dst + (size_t)i * 4u), v);
    }
    for (; i + 4 <= n; i += 4) {
        const __m128i v = _mm_shuffle_epi8(
            _mm_castps_si128(_mm_loadu_ps(p0 + i)), shuf128);
        _mm_storeu_si128((__m128i*)(void*)(dst + (size_t)i * 4u), v);
    }
#elif defined(ATRAC_SIMD_SSSE3)
    const __m128i shuf = _mm_setr_epi8(
        3, 2, 1, 0,  7, 6, 5, 4, 11,10, 9, 8, 15,14,13,12);
    for (; i + 16 <= n; i += 16) {
        const __m128i v0 = _mm_shuffle_epi8(
            _mm_castps_si128(_mm_loadu_ps(p0 + i)), shuf);
        const __m128i v1 = _mm_shuffle_epi8(
            _mm_castps_si128(_mm_loadu_ps(p0 + i + 4)), shuf);
        const __m128i v2 = _mm_shuffle_epi8(
            _mm_castps_si128(_mm_loadu_ps(p0 + i + 8)), shuf);
        const __m128i v3 = _mm_shuffle_epi8(
            _mm_castps_si128(_mm_loadu_ps(p0 + i + 12)), shuf);
        u8* d = dst + (size_t)i * 4u;
        _mm_storeu_si128((__m128i*)(void*)d,        v0);
        _mm_storeu_si128((__m128i*)(void*)(d + 16), v1);
        _mm_storeu_si128((__m128i*)(void*)(d + 32), v2);
        _mm_storeu_si128((__m128i*)(void*)(d + 48), v3);
    }
    for (; i + 8 <= n; i += 8) {
        const __m128i v0 = _mm_shuffle_epi8(
            _mm_castps_si128(_mm_loadu_ps(p0 + i)), shuf);
        const __m128i v1 = _mm_shuffle_epi8(
            _mm_castps_si128(_mm_loadu_ps(p0 + i + 4)), shuf);
        u8* d = dst + (size_t)i * 4u;
        _mm_storeu_si128((__m128i*)(void*)d,        v0);
        _mm_storeu_si128((__m128i*)(void*)(d + 16), v1);
    }
    for (; i + 4 <= n; i += 4) {
        const __m128i v = _mm_shuffle_epi8(
            _mm_castps_si128(_mm_loadu_ps(p0 + i)), shuf);
        _mm_storeu_si128((__m128i*)(void*)(dst + (size_t)i * 4u), v);
    }
#elif defined(ATRAC_SIMD_SSE2)
    for (; i + 16 <= n; i += 16) {
        const __m128i v0 = atrac_bswap32x4_sse2(
            _mm_castps_si128(_mm_loadu_ps(p0 + i)));
        const __m128i v1 = atrac_bswap32x4_sse2(
            _mm_castps_si128(_mm_loadu_ps(p0 + i + 4)));
        const __m128i v2 = atrac_bswap32x4_sse2(
            _mm_castps_si128(_mm_loadu_ps(p0 + i + 8)));
        const __m128i v3 = atrac_bswap32x4_sse2(
            _mm_castps_si128(_mm_loadu_ps(p0 + i + 12)));
        u8* d = dst + (size_t)i * 4u;
        _mm_storeu_si128((__m128i*)(void*)d,        v0);
        _mm_storeu_si128((__m128i*)(void*)(d + 16), v1);
        _mm_storeu_si128((__m128i*)(void*)(d + 32), v2);
        _mm_storeu_si128((__m128i*)(void*)(d + 48), v3);
    }
    for (; i + 8 <= n; i += 8) {
        const __m128i v0 = atrac_bswap32x4_sse2(
            _mm_castps_si128(_mm_loadu_ps(p0 + i)));
        const __m128i v1 = atrac_bswap32x4_sse2(
            _mm_castps_si128(_mm_loadu_ps(p0 + i + 4)));
        u8* d = dst + (size_t)i * 4u;
        _mm_storeu_si128((__m128i*)(void*)d,        v0);
        _mm_storeu_si128((__m128i*)(void*)(d + 16), v1);
    }
    for (; i + 4 <= n; i += 4) {
        const __m128i v = atrac_bswap32x4_sse2(
            _mm_castps_si128(_mm_loadu_ps(p0 + i)));
        _mm_storeu_si128((__m128i*)(void*)(dst + (size_t)i * 4u), v);
    }
#elif defined(ATRAC_SIMD_NEON)
    for (; i + 16 <= n; i += 16) {
        const uint32x4_t v0 = vreinterpretq_u32_u8(vrev32q_u8(
            vreinterpretq_u8_f32(vld1q_f32(p0 + i))));
        const uint32x4_t v1 = vreinterpretq_u32_u8(vrev32q_u8(
            vreinterpretq_u8_f32(vld1q_f32(p0 + i + 4))));
        const uint32x4_t v2 = vreinterpretq_u32_u8(vrev32q_u8(
            vreinterpretq_u8_f32(vld1q_f32(p0 + i + 8))));
        const uint32x4_t v3 = vreinterpretq_u32_u8(vrev32q_u8(
            vreinterpretq_u8_f32(vld1q_f32(p0 + i + 12))));
        uint32_t* d = (uint32_t*)(void*)(dst + (size_t)i * 4u);
        vst1q_u32(d,      v0);
        vst1q_u32(d + 4,  v1);
        vst1q_u32(d + 8,  v2);
        vst1q_u32(d + 12, v3);
    }
    for (; i + 8 <= n; i += 8) {
        const uint32x4_t v0 = vreinterpretq_u32_u8(vrev32q_u8(
            vreinterpretq_u8_f32(vld1q_f32(p0 + i))));
        const uint32x4_t v1 = vreinterpretq_u32_u8(vrev32q_u8(
            vreinterpretq_u8_f32(vld1q_f32(p0 + i + 4))));
        uint32_t* d = (uint32_t*)(void*)(dst + (size_t)i * 4u);
        vst1q_u32(d,     v0);
        vst1q_u32(d + 4, v1);
    }
    for (; i + 4 <= n; i += 4) {
        const uint32x4_t v = vreinterpretq_u32_u8(vrev32q_u8(
            vreinterpretq_u8_f32(vld1q_f32(p0 + i))));
        vst1q_u32((uint32_t*)(void*)(dst + (size_t)i * 4u), v);
    }
#endif
#if defined(ATRAC_SIMD_VEC4)
    if (i < n) { atrac_pack_mono_one(dst, p0, i); i++; }
    if (i < n) { atrac_pack_mono_one(dst, p0, i); i++; }
    if (i < n) { atrac_pack_mono_one(dst, p0, i); }
#else
    for (; i < n; i++) atrac_pack_mono_one(dst, p0, i);
#endif
}

/* Per-sample fallback for the write-watch/reservation/coherence path; kept
 * out of line so the decode hot frame carries only the block gate. */
static PPU_MEM_NOINLINE void atrac_write_pcm_slow(const AtracSlot* s, u32 out,
                                                  s32 at, s32 n, u32 ch)
{
    if (ch == 2) {
        for (s32 i = 0; i < n; i++) {
            u32 b0, b1;
            memcpy(&b0, &s->pcm[0][at + i], 4);
            memcpy(&b1, &s->pcm[1][at + i], 4);
            vm_write32(out + (u32)i * 8u, b0);
            vm_write32(out + (u32)i * 8u + 4u, b1);
        }
        return;
    }
    for (s32 i = 0; i < n; i++)
        for (u32 c = 0; c < ch; c++) {
            u32 bits;
            memcpy(&bits, &s->pcm[c][at + i], 4);
            vm_write32(out + ((u32)i * ch + c) * 4, bits);
        }
}

/* One call returns at most one frame's worth of samples per channel,
 * interleaved big-endian floats. */
s32 cellAtracDecode(u32 pHandle, u32 pfOutAddr, u32 puiSamples, u32 puiFinishflag,
                    u32 piRemainFrame)
{
    AtracSlot* s = slot_of(pHandle);
    if (!s) return (s32)CELL_ATRAC_ERROR_UNSET_DATA;
    if (!s->dec) return (s32)CELL_ATRAC_ERROR_NO_DECODER;
    if (puiSamples) vm_write32(puiSamples, 0);
    int is_loop = looping(s);
    if (s->pos >= (is_loop ? s->t.loop_end : s->t.end)) {
        if (!is_loop) {
            if (puiFinishflag) vm_write32(puiFinishflag, 1);
            return (s32)CELL_ATRAC_ERROR_ALLDATA_WAS_DECODED;
        }
        s->pos = s->t.loop_start;
        if (s->loop_num > 0) s->loop_num--;
        is_loop = looping(s);
    }
    const s32 limit = is_loop ? s->t.loop_end : s->t.end;
    const s32 pos = s->pos;
    const s32 k = pos / AT3P_SAMPLES, at = pos - k * AT3P_SAMPLES;
    s32 n = AT3P_SAMPLES - at;
    if (n > limit - pos) n = limit - pos;
    decode_frame(s, k);
    const u32 ch = s->t.channels;
    const u32 total_bytes = (u32)n * ch * 4u;
    if (PPU_MEM_UNLIKELY((g_ww_hi | (uint32_t)g_resv_store_active) != 0u ||
                         vm_block_first_reserved(pfOutAddr, total_bytes, NULL))) {
        atrac_write_pcm_slow(s, pfOutAddr, at, n, ch);
    } else if (ch == 2) {
        atrac_pack_pcm_stereo_be(vm_ptr8(pfOutAddr), s->pcm[0] + at,
                                 s->pcm[1] + at, n);
    } else {
        atrac_pack_pcm_mono_be(vm_ptr8(pfOutAddr), s->pcm[0] + at, n);
    }
    s->pos = pos + n;
    if (puiSamples) vm_write32(puiSamples, (u32)n);
    if (puiFinishflag) vm_write32(puiFinishflag, !is_loop && s->pos >= s->t.end);
    if (piRemainFrame) vm_write32(piRemainFrame, (u32)CELL_ATRAC_ALLDATA_IS_ON_MEMORY);
    return CELL_OK;
}

s32 cellAtracGetRemainFrame(u32 pHandle, u32 piRemainFrame)
{
    if (!slot_of(pHandle)) return (s32)CELL_ATRAC_ERROR_UNSET_DATA;
    vm_write32(piRemainFrame, (u32)CELL_ATRAC_ALLDATA_IS_ON_MEMORY);
    return CELL_OK;
}

s32 cellAtracGetChannel(u32 pHandle, u32 puiChannel)
{
    AtracSlot* s = slot_of(pHandle);
    if (!s) return (s32)CELL_ATRAC_ERROR_UNSET_DATA;
    vm_write32(puiChannel, s->t.channels);
    return CELL_OK;
}

s32 cellAtracGetMaxSample(u32 pHandle, u32 puiMaxSample)
{
    if (!slot_of(pHandle)) return (s32)CELL_ATRAC_ERROR_UNSET_DATA;
    vm_write32(puiMaxSample, AT3P_SAMPLES);
    return CELL_OK;
}

/* The API counts samples from the first audible one. */
s32 cellAtracGetNextSample(u32 pHandle, u32 puiNextSample)
{
    AtracSlot* s = slot_of(pHandle);
    if (!s) return (s32)CELL_ATRAC_ERROR_UNSET_DATA;
    const s32 k = s->pos / AT3P_SAMPLES;
    vm_write32(puiNextSample, (u32)(AT3P_SAMPLES - (s->pos - k * AT3P_SAMPLES)));
    return CELL_OK;
}

s32 cellAtracGetSoundInfo(u32 pHandle, u32 piEndSample, u32 piLoopStartSample,
                          u32 piLoopEndSample)
{
    AtracSlot* s = slot_of(pHandle);
    if (!s) return (s32)CELL_ATRAC_ERROR_UNSET_DATA;
    const AtracTrackInfo* t = &s->t;
    vm_write32(piEndSample, (u32)(t->end - t->first - 1));
    vm_write32(piLoopStartSample, (u32)(t->loop_start < 0 ? -1 : t->loop_start - t->first));
    vm_write32(piLoopEndSample, (u32)(t->loop_end < 0 ? -1 : t->loop_end - t->first - 1));
    return CELL_OK;
}

s32 cellAtracGetNextDecodePosition(u32 pHandle, u32 puiSamplePosition)
{
    AtracSlot* s = slot_of(pHandle);
    if (!s) return (s32)CELL_ATRAC_ERROR_UNSET_DATA;
    if (s->pos >= s->t.end) return (s32)CELL_ATRAC_ERROR_ALLDATA_WAS_DECODED;
    vm_write32(puiSamplePosition, (u32)(s->pos - s->t.first));
    return CELL_OK;
}

s32 cellAtracGetBitrate(u32 pHandle, u32 puiBitrate)
{
    AtracSlot* s = slot_of(pHandle);
    if (!s) return (s32)CELL_ATRAC_ERROR_UNSET_DATA;
    /* kbps: block_align bytes per 2048 samples at 48 kHz. */
    vm_write32(puiBitrate, s->t.block_align * 8u * 48000u / AT3P_SAMPLES / 1000u);
    return CELL_OK;
}

s32 cellAtracGetLoopInfo(u32 pHandle, u32 piLoopNum, u32 puiLoopStatus)
{
    AtracSlot* s = slot_of(pHandle);
    if (!s) return (s32)CELL_ATRAC_ERROR_UNSET_DATA;
    vm_write32(piLoopNum, (u32)s->loop_num);
    vm_write32(puiLoopStatus, s->t.loop_start >= 0);
    return CELL_OK;
}

s32 cellAtracSetLoopNum(u32 pHandle, s32 iLoopNum)
{
    AtracSlot* s = slot_of(pHandle);
    if (!s) return (s32)CELL_ATRAC_ERROR_UNSET_DATA;
    if (s->t.loop_start < 0 && iLoopNum != 0) return (s32)CELL_ATRAC_ERROR_UNSET_LOOP_NUM;
    s->loop_num = iLoopNum;
    return CELL_OK;
}

s32 cellAtracResetPlayPosition(u32 pHandle, u32 uiSample, u32 uiWriteByte)
{
    (void)uiWriteByte;
    AtracSlot* s = slot_of(pHandle);
    if (!s) return (s32)CELL_ATRAC_ERROR_UNSET_DATA;
    const s32 p = s->t.first + (s32)uiSample;
    if (p >= s->t.end) return (s32)CELL_ATRAC_ERROR_ILLEGAL_SAMPLE;
    s->pos = p;
    return CELL_OK;
}
