/*
 * ps3recomp - RSX guest vertex fetch (see rsx_vertex_fetch.h)
 */
#include "rsx_vertex_fetch.h"

#include <stdio.h>
#include <stdlib.h>
#include "rsx_getenv_cache.h"   /* cached getenv() for hot paths (2026-10-04) */
#include <string.h>

#if (defined(_M_X64) || defined(__x86_64__)) && defined(__AVX2__)
#include <immintrin.h>
#define RSX_VTX_AVX2 1
#define RSX_VTX_SSSE3 1
#elif (defined(_M_X64) || defined(__x86_64__)) && defined(__SSSE3__)
#include <tmmintrin.h>
#define RSX_VTX_SSSE3 1
#endif

static inline u32 rsx_bswap32_vtx(u32 w)
{
#if defined(__clang__) || defined(__GNUC__)
    return __builtin_bswap32(w);
#elif defined(_MSC_VER)
    return _byteswap_ulong(w);
#else
    return ((w >> 24) & 0xFFu) | ((w >> 8) & 0xFF00u) |
           ((w << 8) & 0xFF0000u) | ((w << 24) & 0xFF000000u);
#endif
}

static inline u32 rsx_rd_be32_vtx(const u8* p)
{
    u32 w;
    memcpy(&w, p, 4);
    return rsx_bswap32_vtx(w);
}

static inline u16 rsx_rd_be16_vtx(const u8* p)
{
    u16 w;
    memcpy(&w, p, 2);
#if defined(__clang__) || defined(__GNUC__)
    return __builtin_bswap16(w);
#elif defined(_MSC_VER)
    return _byteswap_ushort(w);
#else
    return (u16)((w >> 8) | (w << 8));
#endif
}

/* Exact IEEE-754 double reciprocals: verified 0 bit-differences vs float division
 * across the entire domain of u8 [0..255], s16 [-32768..32767],
 * s11 [-1024..1023], and s10 [-512..511]. */
#define RSX_INV_255_D   (1.0 / 255.0)
#define RSX_INV_511_D   (1.0 / 511.0)
#define RSX_INV_1023_D  (1.0 / 1023.0)
#define RSX_INV_32767_D (1.0 / 32767.0)

float rsx_rd_bef(const u8* p)
{
    u32 w = rsx_rd_be32_vtx(p);
    float f;
    memcpy(&f, &w, 4);
    return f;
}

/* v32: CELL_GCM_VERTEX_CMP (type 6) was unhandled and read as float32 -> garbage
 * normals/tangents (G-buffer normals saturated cyan/magenta/black, unlit silhouettes).
 * Layout as RPCS3: x = bits 0-10, y = 11-21 (signed, /1023), z = 22-31 (signed, /511), w = 1. */
void rsx_cmp_decode(const u8* p, float* out)
{
    u32 w = rsx_rd_be32_vtx(p);
    int x = (int)((w & 0x7FFu) ^ 0x400u) - 0x400;
    int y = (int)(((w >> 11) & 0x7FFu) ^ 0x400u) - 0x400;
    int z = (int)((w >> 22) ^ 0x200u) - 0x200;
#ifdef RSX_VTX_AVX2
    __m128i iv = _mm_setr_epi32(x, y, z, 1);
    __m256d dv = _mm256_cvtepi32_pd(iv);
    __m256d scale = _mm256_setr_pd(RSX_INV_1023_D, RSX_INV_1023_D, RSX_INV_511_D, 1.0);
    __m128 fv = _mm256_cvtpd_ps(_mm256_mul_pd(dv, scale));
    _mm_storeu_ps(out, fv);
#else
    out[0] = (float)((double)x * RSX_INV_1023_D);
    out[1] = (float)((double)y * RSX_INV_1023_D);
    out[2] = (float)((double)z * RSX_INV_511_D);
    out[3] = 1.0f;
#endif
}

static inline u32 rsx_half_to_f32_bits(u32 h)
{
    /* Bit-identical to scalar reference: exp==0 flushes subnormals to signed zero,
     * exp==31 preserves raw mantissa payload shifted left 13 (does not quiet sNaN). */
    u32 sgn = (h & 0x8000u) << 16;
    u32 exp = (h >> 10) & 0x1Fu;
    u32 man = (h & 0x03FFu) << 13;
    if (__builtin_expect(exp != 0u && exp != 31u, 1))
        return sgn | ((exp + 112u) << 23) | man;
    if (exp == 0u)
        return sgn;
    return sgn | 0x7F800000u | man;
}

float rsx_rd_half_be(const u8* p)
{
    u32 f = rsx_half_to_f32_bits((u32)rsx_rd_be16_vtx(p));
    float o;
    memcpy(&o, &f, 4);
    return o;
}

#ifdef RSX_VTX_SSSE3
/* Convert 4 big-endian IEEE half-floats at `p` (exactly 8 bytes read) to 4 float32
 * values in `out`, bit-identical to rsx_rd_half_be (subnormals -> signed zero,
 * raw NaN payload preserved). */
static inline void rsx_unpack_4x_half_be(const u8* p, float out[4])
{
    const __m128i shuf = _mm_setr_epi8(
        1, 0, -1, -1,
        3, 2, -1, -1,
        5, 4, -1, -1,
        7, 6, -1, -1);
    const __m128i h = _mm_shuffle_epi8(_mm_loadl_epi64((const __m128i*)p), shuf);
    const __m128i sgn = _mm_slli_epi32(_mm_and_si128(h, _mm_set1_epi32(0x8000)), 16);
    const __m128i exp = _mm_and_si128(_mm_srli_epi32(h, 10), _mm_set1_epi32(0x1F));
    const __m128i man = _mm_slli_epi32(_mm_and_si128(h, _mm_set1_epi32(0x03FF)), 13);

    const __m128i is_zero = _mm_cmpeq_epi32(exp, _mm_setzero_si128());
    const __m128i is_inf  = _mm_cmpeq_epi32(exp, _mm_set1_epi32(31));

    const __m128i norm_body = _mm_or_si128(_mm_slli_epi32(_mm_add_epi32(exp, _mm_set1_epi32(112)), 23), man);
    const __m128i inf_body  = _mm_or_si128(_mm_set1_epi32(0x7F800000), man);

    /* Start with normal, zero out body for exp==0, replace body for exp==31. */
    __m128i body = _mm_andnot_si128(is_zero, norm_body);
    body = _mm_or_si128(_mm_andnot_si128(is_inf, body), _mm_and_si128(is_inf, inf_body));
    _mm_storeu_si128((__m128i*)out, _mm_or_si128(sgn, body));
}
#endif

void rsx_fetch_attrib(const rsx_state* st, int idx, u32 vi, float out[4])
{
    /* A disabled attribute array feeds the CONSTANT vertex attribute register
     * (NV4097_SET_VERTEX_DATA4F_M), not zero -- same rule as glColor4f with
     * the colour array off. Defaulting these to black multiplied Rubber
     * Ducky's duck texture away in the fragment program. Components the array
     * does not supply (size < 4) keep the register's value too. */
    out[0] = st->vertex_data4f[idx][0];
    out[1] = st->vertex_data4f[idx][1];
    out[2] = st->vertex_data4f[idx][2];
    out[3] = st->vertex_data4f[idx][3];

    /* Immediate-mode draw (see rsx_state.imm_verts): the vertices came inline
     * in the FIFO, not from an array in guest memory. */
    if (__builtin_expect(st->imm_active, 0)) {
        if (vi < st->imm_count) memcpy(out, st->imm_verts[vi][idx], 4 * sizeof(float));
        return;
    }

    const rsx_vertex_attrib* a = &st->vertex_attribs[idx];
    if (__builtin_expect(!a->enabled || a->stride == 0 || !vm_base, 0)) return;

    /* Vertex frequency divisor (instancing). freq 0/1 = per-vertex. For
     * freq > 1 the element index is either vertex/freq (DIVIDE: per-instance
     * data advances once per freq verts) or vertex%freq (MODULO: a mesh
     * repeats every freq verts). NV4097_SET_FREQUENCY_DIVIDER_OPERATION's
     * per-attribute bit selects MODULO. DeferredShading's cube rings need
     * this: the shared cube mesh is MODULO, the per-instance transform in
     * attrib9 is DIVIDE -- without it attrib9 advanced every vertex and the
     * instanced cubes drew with garbage transforms (only the baseplate,
     * which isn't instanced, survived). */
    u32 ei = vi;
    if (__builtin_expect(a->frequency > 1, 0)) {
        static int nofreq = -1;                 /* VP_NOFREQ: instancing kill-switch */
        if (__builtin_expect(nofreq < 0, 0)) nofreq = getenv("VP_NOFREQ") ? 1 : 0;
        if (!nofreq)
            ei = (st->frequency_divider_op & (1u << idx))
                     ? (vi % a->frequency)      /* MODULO: repeat mesh */
                     : (vi / a->frequency);     /* DIVIDE: per-instance */
    }

    /* Bit 31 of the vertex-array OFFSET selects the context DMA: 0 = LOCAL
     * (VRAM), 1 = MAIN (IO-mapped system memory). Resolve LOCAL as local --
     * routing it through cellGcmResolveOffset lets the IO table win for any
     * offset whose page the IO region also covers. One title's vertex arrays
     * sit at offsets like 0x4480, shadowed by its 1MB IO window at 0x11100000:
     * the array was uploaded to VRAM 0xC0004480 but resolved to main
     * 0x11104480, which is empty -- so every INDEXED mesh fetched zeros and
     * collapsed to the origin, while non-indexed geometry whose arrays lie
     * outside the shadowed pages drew fine. */
    u32 off = (a->offset & 0x7FFFFFFFu) + ei * a->stride;
    const u8* p = vm_base + ((a->offset & 0x80000000u)
        ? cellGcmResolveLocated(0, off)   /* MAIN:  IO offset table          */
        : cellGcmResolveLocated(1, off)); /* LOCAL: VRAM, never the IO table */

    u32 n = a->size;
    if (__builtin_expect(n == 0 || n > 4, 0)) n = 4;
    switch (a->type) {
    case 2: /* CELL_GCM_VERTEX_F: float32 BE */
#ifdef RSX_VTX_SSSE3
        if (n == 4u) {
            const __m128i bswap32 = _mm_setr_epi8(
                3, 2, 1, 0,  7, 6, 5, 4,  11, 10, 9, 8,  15, 14, 13, 12);
            _mm_storeu_si128((__m128i*)out,
                _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)p), bswap32));
            break;
        }
#endif
        for (u32 k = 0; k < n; k++, p += 4) {
            u32 w = rsx_rd_be32_vtx(p);
            memcpy(&out[k], &w, 4);
        }
        break;
    case 3: /* SF: half float BE */
#ifdef RSX_VTX_SSSE3
        if (n == 4u) {
            rsx_unpack_4x_half_be(p, out);
            break;
        }
#endif
        for (u32 k = 0; k < n; k++, p += 2) {
            u32 f = rsx_half_to_f32_bits((u32)rsx_rd_be16_vtx(p));
            memcpy(&out[k], &f, 4);
        }
        break;
    case 4: /* UB: u8 normalized [0,1] */
#ifdef RSX_VTX_AVX2
        if (n == 4u) {
            u32 raw;
            memcpy(&raw, p, 4);
            __m128i iv = _mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)raw));
            __m256d dv = _mm256_mul_pd(_mm256_cvtepi32_pd(iv), _mm256_set1_pd(RSX_INV_255_D));
            _mm_storeu_ps(out, _mm256_cvtpd_ps(dv));
            break;
        }
#endif
        for (u32 k = 0; k < n; k++)
            out[k] = (float)((double)p[k] * RSX_INV_255_D);
        break;
    case 1: /* S1: s16 normalized [-1,1] */
#ifdef RSX_VTX_AVX2
        if (n == 4u) {
            const __m128i shuf = _mm_setr_epi8(
                1, 0, -1, -1,
                3, 2, -1, -1,
                5, 4, -1, -1,
                7, 6, -1, -1);
            __m128i iv = _mm_shuffle_epi8(_mm_loadl_epi64((const __m128i*)p), shuf);
            iv = _mm_srai_epi32(_mm_slli_epi32(iv, 16), 16);
            __m256d dv = _mm256_mul_pd(_mm256_cvtepi32_pd(iv), _mm256_set1_pd(RSX_INV_32767_D));
            _mm_storeu_ps(out, _mm256_cvtpd_ps(dv));
            break;
        }
#endif
        for (u32 k = 0; k < n; k++, p += 2) {
            s16 s = (s16)rsx_rd_be16_vtx(p);
            out[k] = (float)((double)s * RSX_INV_32767_D);
        }
        break;
    case 5: /* S32K: s16 integer */
#ifdef RSX_VTX_SSSE3
        if (n == 4u) {
            const __m128i shuf = _mm_setr_epi8(
                1, 0, -1, -1,
                3, 2, -1, -1,
                5, 4, -1, -1,
                7, 6, -1, -1);
            __m128i iv = _mm_shuffle_epi8(_mm_loadl_epi64((const __m128i*)p), shuf);
            iv = _mm_srai_epi32(_mm_slli_epi32(iv, 16), 16);
            _mm_storeu_ps(out, _mm_cvtepi32_ps(iv));
            break;
        }
#endif
        for (u32 k = 0; k < n; k++, p += 2)
            out[k] = (float)(s16)rsx_rd_be16_vtx(p);
        break;
    case 7: /* UB256: u8 unnormalized */
#ifdef RSX_VTX_SSSE3
        if (n == 4u) {
            u32 raw;
            memcpy(&raw, p, 4);
            const __m128i shuf = _mm_setr_epi8(
                0, -1, -1, -1,
                1, -1, -1, -1,
                2, -1, -1, -1,
                3, -1, -1, -1);
            __m128i iv = _mm_shuffle_epi8(_mm_cvtsi32_si128((int)raw), shuf);
            _mm_storeu_ps(out, _mm_cvtepi32_ps(iv));
            break;
        }
#endif
        for (u32 k = 0; k < n; k++) out[k] = (float)p[k];
        break;
    case 6: /* CMP: one BE dword = signed-normalized x:11 y:11 z:10 (packed normals/tangents) */
        rsx_cmp_decode(p, out);
        break;
    default:
        { static int t = -1; if (__builtin_expect(t < 0, 0)) t = getenv("VTX_TYPEDBG") ? 1 : 0;
          if (__builtin_expect(t, 0)) { static u32 seen = 0;
              if (!(seen & (1u << (a->type & 31)))) { seen |= 1u << (a->type & 31);
                  fprintf(stderr, "[VTXTYPE] UNHANDLED type=%u attr=%d size=%u stride=%u\n",
                          a->type, idx, a->size, a->stride); } } }
        for (u32 k = 0; k < n; k++, p += 4) {
            u32 w = rsx_rd_be32_vtx(p);
            memcpy(&out[k], &w, 4);
        }
        break;
    }
}
