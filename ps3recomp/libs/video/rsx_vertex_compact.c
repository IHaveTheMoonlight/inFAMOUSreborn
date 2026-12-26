#include "rsx_vertex_compact.h"
#include "rsx_commands.h"
#include "rsx_vertex_formats.h"

#include <limits.h>
#include <stdlib.h>
#include <string.h>

#if (defined(_M_X64) || defined(__x86_64__)) && defined(__AVX2__)
#include <immintrin.h>
#define RSX_CMP_SSE41 1
#define RSX_CMP_SSSE3 1
#elif (defined(_M_X64) || defined(__x86_64__)) && defined(__SSE4_1__)
#include <smmintrin.h>
#define RSX_CMP_SSE41 1
#define RSX_CMP_SSSE3 1
#elif (defined(_M_X64) || defined(__x86_64__)) && defined(__SSSE3__)
#include <tmmintrin.h>
#define RSX_CMP_SSSE3 1
#endif

#if defined(__GNUC__) || defined(__clang__)
#define RSX_CMP_LIKELY(x)   __builtin_expect(!!(x), 1)
#define RSX_CMP_UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#define RSX_CMP_LIKELY(x)   (x)
#define RSX_CMP_UNLIKELY(x) (x)
#endif

/* Exact IEEE-754 double reciprocals: verified 0 bit-differences vs float
 * division across the entire domain of u8 [0..255], s16 [-32768..32767],
 * s11 [-1024..1023], and s10 [-512..511]. */
#define RSX_CMP_INV_255_D   (1.0 / 255.0)
#define RSX_CMP_INV_511_D   (1.0 / 511.0)
#define RSX_CMP_INV_1023_D  (1.0 / 1023.0)
#define RSX_CMP_INV_32767_D (1.0 / 32767.0)

static inline u32 rsx_compact_rd_be32(const u8* p)
{
    u32 w;
    memcpy(&w, p, 4);
#if defined(__clang__) || defined(__GNUC__)
    return __builtin_bswap32(w);
#elif defined(_MSC_VER)
    return _byteswap_ulong(w);
#else
    return ((w >> 24) & 0xFFu) | ((w >> 8) & 0xFF00u) |
           ((w << 8) & 0xFF0000u) | ((w << 24) & 0xFF000000u);
#endif
}

static inline u16 rsx_compact_rd_be16(const u8* p)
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

static inline float rsx_compact_be_f32(const u8* p)
{
    const u32 w = rsx_compact_rd_be32(p);
    float f;
    memcpy(&f, &w, sizeof(f));
    return f;
}

static inline u32 rsx_compact_half_to_f32_bits(u32 h)
{
    const u32 sign = (h & 0x8000u) << 16;
    const u32 exp = (h >> 10) & 0x1Fu;
    const u32 man = (h & 0x03FFu) << 13;
    if (RSX_CMP_LIKELY(exp != 0u && exp != 31u))
        return sign | ((exp + 112u) << 23) | man;
    if (exp == 0u)
        return sign;
    return sign | 0x7F800000u | man;
}

static inline float rsx_compact_be_f16(const u8* p)
{
    const u32 out = rsx_compact_half_to_f32_bits((u32)rsx_compact_rd_be16(p));
    float f;
    memcpy(&f, &out, sizeof(f));
    return f;
}

#ifdef RSX_CMP_SSSE3
static inline __m128i rsx_cmp_half_lanes_to_f32(__m128i h)
{
    const __m128i sgn     = _mm_slli_epi32(_mm_and_si128(h, _mm_set1_epi32(0x8000)), 16);
    const __m128i exp_man = _mm_slli_epi32(_mm_and_si128(h, _mm_set1_epi32(0x7FFF)), 13);
    const __m128i exp     = _mm_and_si128(exp_man, _mm_set1_epi32(0x0F800000));
    const __m128i is_zero = _mm_cmpeq_epi32(exp, _mm_setzero_si128());
    const __m128i is_inf  = _mm_cmpeq_epi32(exp, _mm_set1_epi32(0x0F800000));
    __m128i body = _mm_add_epi32(exp_man, _mm_set1_epi32(0x38000000));
    body = _mm_or_si128(body, _mm_and_si128(is_inf, _mm_set1_epi32(0x7F800000)));
    body = _mm_andnot_si128(is_zero, body);
    return _mm_or_si128(sgn, body);
}

static inline __m128 rsx_cmp_scale_4x_i32(__m128i iv, float denom_f)
{
    return _mm_div_ps(_mm_cvtepi32_ps(iv), _mm_set1_ps(denom_f));
}

static inline void rsx_cmp_store_3f(float out[4], __m128 v)
{
    _mm_storel_pi((__m64*)out, v);
#ifdef RSX_CMP_SSE41
    _MM_EXTRACT_FLOAT(out[2], v, 2);
#else
    _mm_store_ss(out + 2, _mm_movehl_ps(v, v));
#endif
}

static inline __m128i rsx_cmp_load_4x_s16_be(const u8* p)
{
    const __m128i shuf_hi = _mm_setr_epi8(
        -1, -1, 1, 0,  -1, -1, 3, 2,  -1, -1, 5, 4,  -1, -1, 7, 6);
    return _mm_srai_epi32(
        _mm_shuffle_epi8(_mm_loadl_epi64((const __m128i*)p), shuf_hi), 16);
}
#endif

static inline int rsx_vertex_decode_element_fast(
    u32 type, u32 size, const u8* source, float out[4])
{
    if (RSX_CMP_UNLIKELY(!source || !out))
        return 0;
    const u32 n = size < 4u ? size : 4u;
    if (type == RSX_VTX_TYPE_CMP32) {
        if (RSX_CMP_UNLIKELY(n == 0u)) {
            out[0] = out[1] = out[2] = 0.0f;
            out[3] = 1.0f;
            return 1;
        }
        const u32 word = rsx_compact_rd_be32(source);
        const s32 x = (s32)((word & 0x7FFu) ^ 0x400u) - 0x400;
        const s32 y = (s32)(((word >> 11) & 0x7FFu) ^ 0x400u) - 0x400;
        const s32 z = (s32)((word >> 22) ^ 0x200u) - 0x200;
#ifdef RSX_CMP_SSSE3
        const __m128i iv = _mm_setr_epi32(x, y, z, 1);
        const __m128 denom = _mm_setr_ps(1023.0f, 1023.0f, 511.0f, 1.0f);
        _mm_storeu_ps(out, _mm_div_ps(_mm_cvtepi32_ps(iv), denom));
#else
        out[0] = (float)((double)x * RSX_CMP_INV_1023_D);
        out[1] = (float)((double)y * RSX_CMP_INV_1023_D);
        out[2] = (float)((double)z * RSX_CMP_INV_511_D);
        out[3] = 1.0f;
#endif
        return 1;
    }

    if (n < 4u) {
        if (n <= 0u) out[0] = 0.0f;
        if (n <= 1u) out[1] = 0.0f;
        if (n <= 2u) out[2] = 0.0f;
        out[3] = 1.0f;
        if (RSX_CMP_UNLIKELY(n == 0u))
            return 1;
    }

    switch (type) {
    case RSX_VTX_TYPE_FLOAT:
#ifdef RSX_CMP_SSSE3
        if (n == 4u) {
            const __m128i bs32 = _mm_setr_epi8(
                3, 2, 1, 0,  7, 6, 5, 4,  11, 10, 9, 8,  15, 14, 13, 12);
            _mm_storeu_si128((__m128i*)out,
                _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)source), bs32));
            return 1;
        }
#ifdef RSX_CMP_SSE41
        if (n == 3u) {
            const __m128i bs32 = _mm_setr_epi8(
                3, 2, 1, 0,  7, 6, 5, 4,  11, 10, 9, 8,  15, 14, 13, 12);
            u32 w2;
            memcpy(&w2, source + 8, 4);
            __m128i v = _mm_insert_epi32(_mm_loadl_epi64((const __m128i*)source), (int)w2, 2);
            v = _mm_shuffle_epi8(v, bs32);
            _mm_storel_epi64((__m128i*)out, v);
            u32 r2 = (u32)_mm_extract_epi32(v, 2);
            memcpy(out + 2, &r2, 4);
            return 1;
        }
#endif
#endif
        for (u32 c = 0; c < n; c++)
            out[c] = rsx_compact_be_f32(source + c * 4u);
        return 1;
    case RSX_VTX_TYPE_HALF:
#ifdef RSX_CMP_SSSE3
        if (n == 4u) {
            const __m128i shuf = _mm_setr_epi8(
                1, 0, -1, -1,  3, 2, -1, -1,  5, 4, -1, -1,  7, 6, -1, -1);
            const __m128i h = _mm_shuffle_epi8(_mm_loadl_epi64((const __m128i*)source), shuf);
            _mm_storeu_si128((__m128i*)out, rsx_cmp_half_lanes_to_f32(h));
            return 1;
        }
        if (n == 3u) {
            u32 lo4; u16 hi2;
            memcpy(&lo4, source, 4);
            memcpy(&hi2, source + 4, 2);
            const __m128i shuf = _mm_setr_epi8(
                1, 0, -1, -1,  3, 2, -1, -1,  5, 4, -1, -1,  -1, -1, -1, -1);
            __m128i raw = _mm_cvtsi32_si128((int)lo4);
#ifdef RSX_CMP_SSE41
            raw = _mm_insert_epi16(raw, (int)hi2, 2);
#else
            raw = _mm_unpacklo_epi32(raw, _mm_cvtsi32_si128((int)hi2));
#endif
            const __m128i fv = rsx_cmp_half_lanes_to_f32(_mm_shuffle_epi8(raw, shuf));
            rsx_cmp_store_3f(out, _mm_castsi128_ps(fv));
            return 1;
        }
#endif
        for (u32 c = 0; c < n; c++)
            out[c] = rsx_compact_be_f16(source + c * 2u);
        return 1;
    case RSX_VTX_TYPE_UNORM8:
#ifdef RSX_CMP_SSSE3
        if (n == 4u) {
            u32 raw; memcpy(&raw, source, 4);
#ifdef RSX_CMP_SSE41
            const __m128i iv = _mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)raw));
#else
            const __m128i shuf = _mm_setr_epi8(
                0,-1,-1,-1, 1,-1,-1,-1, 2,-1,-1,-1, 3,-1,-1,-1);
            const __m128i iv = _mm_shuffle_epi8(_mm_cvtsi32_si128((int)raw), shuf);
#endif
            _mm_storeu_ps(out, rsx_cmp_scale_4x_i32(iv, 255.0f));
            return 1;
        }
#ifdef RSX_CMP_SSE41
        if (n == 3u) {
            const u32 raw = (u32)source[0] | ((u32)source[1] << 8) | ((u32)source[2] << 16);
            const __m128i iv = _mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)raw));
            rsx_cmp_store_3f(out, rsx_cmp_scale_4x_i32(iv, 255.0f));
            return 1;
        }
#endif
#endif
        for (u32 c = 0; c < n; c++)
            out[c] = (float)((double)source[c] * RSX_CMP_INV_255_D);
        return 1;
    case RSX_VTX_TYPE_UINT8:
#ifdef RSX_CMP_SSSE3
        if (n == 4u) {
            u32 raw; memcpy(&raw, source, 4);
#ifdef RSX_CMP_SSE41
            const __m128i iv = _mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)raw));
#else
            const __m128i shuf = _mm_setr_epi8(
                0,-1,-1,-1, 1,-1,-1,-1, 2,-1,-1,-1, 3,-1,-1,-1);
            const __m128i iv = _mm_shuffle_epi8(_mm_cvtsi32_si128((int)raw), shuf);
#endif
            _mm_storeu_ps(out, _mm_cvtepi32_ps(iv));
            return 1;
        }
#endif
        for (u32 c = 0; c < n; c++)
            out[c] = (float)source[c];
        return 1;
    case RSX_VTX_TYPE_SNORM16:
#ifdef RSX_CMP_SSSE3
        if (n == 4u) {
            _mm_storeu_ps(out, rsx_cmp_scale_4x_i32(rsx_cmp_load_4x_s16_be(source), 32767.0f));
            return 1;
        }
        if (n == 3u) {
            u32 lo4; u16 hi2;
            memcpy(&lo4, source, 4);
            memcpy(&hi2, source + 4, 2);
            const __m128i shuf_hi = _mm_setr_epi8(
                -1, -1, 1, 0,  -1, -1, 3, 2,  -1, -1, 5, 4,  -1, -1, -1, -1);
            __m128i raw = _mm_cvtsi32_si128((int)lo4);
#ifdef RSX_CMP_SSE41
            raw = _mm_insert_epi16(raw, (int)hi2, 2);
#else
            raw = _mm_unpacklo_epi32(raw, _mm_cvtsi32_si128((int)hi2));
#endif
            const __m128i iv = _mm_srai_epi32(_mm_shuffle_epi8(raw, shuf_hi), 16);
            rsx_cmp_store_3f(out, rsx_cmp_scale_4x_i32(iv, 32767.0f));
            return 1;
        }
#endif
        for (u32 c = 0; c < n; c++)
            out[c] = (float)((double)(s16)rsx_compact_rd_be16(source + c * 2u) * RSX_CMP_INV_32767_D);
        return 1;
    case RSX_VTX_TYPE_SINT16:
#ifdef RSX_CMP_SSSE3
        if (n == 4u) {
            _mm_storeu_ps(out, _mm_cvtepi32_ps(rsx_cmp_load_4x_s16_be(source)));
            return 1;
        }
        if (n == 3u) {
            u32 lo4; u16 hi2;
            memcpy(&lo4, source, 4);
            memcpy(&hi2, source + 4, 2);
            const __m128i shuf_hi = _mm_setr_epi8(
                -1, -1, 1, 0,  -1, -1, 3, 2,  -1, -1, 5, 4,  -1, -1, -1, -1);
            __m128i raw = _mm_cvtsi32_si128((int)lo4);
#ifdef RSX_CMP_SSE41
            raw = _mm_insert_epi16(raw, (int)hi2, 2);
#else
            raw = _mm_unpacklo_epi32(raw, _mm_cvtsi32_si128((int)hi2));
#endif
            const __m128i iv = _mm_srai_epi32(_mm_shuffle_epi8(raw, shuf_hi), 16);
            rsx_cmp_store_3f(out, _mm_cvtepi32_ps(iv));
            return 1;
        }
#endif
        for (u32 c = 0; c < n; c++)
            out[c] = (float)(s16)rsx_compact_rd_be16(source + c * 2u);
        return 1;
    default:
        return 0;
    }
}

int rsx_vertex_decode_element(
    u32 type, u32 size, const u8* source, float out[4])
{
    return rsx_vertex_decode_element_fast(type, size, source, out);
}

void rsx_vertex_layout_plan_init(
    rsx_vertex_layout_plan* plan, u32 input_mask)
{
    if (!plan)
        return;
    memset(plan, 0, sizeof(*plan));
    plan->mask = input_mask & 0xFFFFu;
    for (u32 attr = 0; attr < RSX_DSP_NUM_VERTEX_ATTR; attr++)
        plan->slot_by_attr[attr] = -1;
    for (u32 attr = 0; attr < RSX_DSP_NUM_VERTEX_ATTR; attr++) {
        if (!(plan->mask & (1u << attr)))
            continue;
        const u32 slot = plan->count++;
        plan->attrs[slot] = (u8)attr;
        plan->slot_by_attr[attr] = (s8)slot;
    }
    plan->stride = (u32)plan->count * 16u;
}

void rsx_vertex_fetch_plan_init(
    rsx_vertex_fetch_plan* plan, const rsx_dispatch* rsx,
    const rsx_vertex_layout_plan* layout,
    rsx_vertex_guest_ptr_fn guest_ptr, void* guest_user)
{
    if (!plan || !rsx || !layout)
        return;
    memset(plan, 0, sizeof(*plan));
    plan->layout = *layout;
    plan->base_offset = rsx_dsp_vertex_data_base_offset(rsx);
    plan->divider_mask = rsx_dsp_reg(rsx, 0x1FC0);
    plan->guest_ptr = guest_ptr;
    plan->guest_user = guest_user;
    for (u32 attr = 0; attr < RSX_DSP_NUM_VERTEX_ATTR; attr++) {
        rsx_vertex_fetch_attr* fetch = &plan->attr[attr];
        rsx_dsp_get_vertex_attr(rsx, attr, &fetch->desc);
        fetch->elem_size =
            rsx_vertex_attrib_size(fetch->desc.type, fetch->desc.size);
        fetch->stride =
            fetch->desc.stride ? fetch->desc.stride : fetch->elem_size;
        rsx_dsp_vertex_default(rsx, attr, fetch->default_value);
        if (attr == 3 &&
            fetch->default_value[0] == 0.0f &&
            fetch->default_value[1] == 0.0f &&
            fetch->default_value[2] == 0.0f &&
            fetch->default_value[3] == 1.0f) {
            fetch->default_value[0] = 1.0f;
            fetch->default_value[1] = 1.0f;
            fetch->default_value[2] = 1.0f;
        }
    }
}

u32 rsx_vertex_inline_layout(
    const rsx_dispatch* rsx, u32 offsets[RSX_DSP_NUM_VERTEX_ATTR])
{
    u32 packed = 0, declared = 0;
    for (u32 attr = 0; attr < RSX_DSP_NUM_VERTEX_ATTR; attr++) {
        rsx_dsp_vertex_attr desc;
        rsx_dsp_get_vertex_attr(rsx, attr, &desc);
        if (offsets)
            offsets[attr] = packed;
        if (!desc.type || !desc.size)
            continue;
        packed += rsx_vertex_attrib_size(desc.type, desc.size);
        if (desc.stride > declared)
            declared = desc.stride;
    }
    return declared ? declared : packed;
}

void rsx_vertex_fetch_plan_set_inline(
    rsx_vertex_fetch_plan* plan, const rsx_dispatch* rsx,
    const u8* data, u32 bytes)
{
    if (!plan)
        return;
    plan->inline_data = NULL;
    plan->inline_bytes = 0;
    if (!data || !bytes || !rsx)
        return;
    plan->inline_stride = rsx_vertex_inline_layout(rsx, plan->inline_off);
    plan->inline_data = data;
    plan->inline_bytes = bytes;
}

void rsx_vertex_fetch_plan_prepare(
    rsx_vertex_fetch_plan* plan, const rsx_vertex_ref* refs, u32 count)
{
    if (!plan)
        return;
    for (u32 slot = 0; slot < plan->layout.count; slot++) {
        const u32 attr = plan->layout.attrs[slot];
        rsx_vertex_fetch_attr* fetch = &plan->attr[attr];
        fetch->stable_base = NULL;
        fetch->stable_first = 0;
        fetch->stable_last = 0;
        if (!refs || !count ||
            !fetch->desc.type || !fetch->desc.size || !fetch->elem_size)
            continue;

        /* INLINE_ARRAY: the stream is already one contiguous, correctly
         * strided array per attribute, which is exactly what stable_base
         * describes -- so it needs no resolver and no bounds fallback, only
         * the right base. */
        if (plan->inline_data) {
            const u32 stride =
                plan->inline_stride ? plan->inline_stride : fetch->stride;
            const u32 off = plan->inline_off[attr];
            if (!stride || off + fetch->elem_size > stride)
                continue;
            const u32 verts = plan->inline_bytes / stride;
            if (!verts)
                continue;
            fetch->stride = stride;
            fetch->stable_base = plan->inline_data + off;
            fetch->stable_first = 0;
            fetch->stable_last = verts - 1;
            continue;
        }

        if (!plan->guest_ptr)
            continue;

        u32 first = UINT_MAX;
        u32 last = 0;
        for (u32 i = 0; i < count; i++) {
            const u32 element = rsx_vertex_element_index(
                refs[i].vertex_id, refs[i].base_index,
                fetch->desc.frequency,
                (plan->divider_mask >> attr) & 1u);
            if (element < first) first = element;
            if (element > last) last = element;
        }

        const u64 prefix =
            (u64)plan->base_offset + (u64)fetch->desc.offset;
        const u64 start = prefix + (u64)first * fetch->stride;
        const u64 end =
            prefix + (u64)last * fetch->stride + fetch->elem_size;
        if (start > UINT_MAX || end > 0x100000000ull || end <= start ||
            end - start > UINT_MAX)
            continue;

        const u8* base = plan->guest_ptr(
            plan->guest_user, fetch->desc.location, (u32)start,
            (u32)(end - start));
        if (!base)
            continue;
        fetch->stable_base = base;
        fetch->stable_first = first;
        fetch->stable_last = last;
    }
}

int rsx_vertex_fetch_one(
    const rsx_vertex_fetch_plan* plan, const rsx_vertex_ref* ref, u8* out)
{
    if (!plan || !ref || (!out && plan->layout.stride))
        return 0;
    for (u32 slot = 0; slot < plan->layout.count; slot++) {
        const u32 attr = plan->layout.attrs[slot];
        const rsx_vertex_fetch_attr* fetch = &plan->attr[attr];
        float* value = (float*)(out + slot * 16u);
        if (!fetch->desc.type || !fetch->desc.size) {
            memcpy(value, fetch->default_value, 16);
            continue;
        }

        const u32 element = rsx_vertex_element_index(
            ref->vertex_id, ref->base_index, fetch->desc.frequency,
            (plan->divider_mask >> attr) & 1u);
        const u8* source = NULL;
        if (fetch->stable_base &&
            element >= fetch->stable_first && element <= fetch->stable_last) {
            source = fetch->stable_base +
                (u64)(element - fetch->stable_first) * fetch->stride;
        } else if (plan->inline_data) {
            /* An inline draw has no vertex array to fall back to: the array
             * offsets still hold whatever the last ordinary draw bound, and
             * reading them would feed this draw another mesh's vertices.
             * An attribute the stream does not supply gets its default,
             * which is what the hardware feeds. */
            source = NULL;
        } else if (plan->guest_ptr) {
            const u32 offset =
                plan->base_offset + fetch->desc.offset +
                element * fetch->stride;
            source = plan->guest_ptr(
                plan->guest_user, fetch->desc.location, offset,
                fetch->elem_size);
        }

        if (source && rsx_vertex_decode_element_fast(
                fetch->desc.type, fetch->desc.size, source, value))
            continue;
        if (attr == 0)
            return 0;
        memcpy(value, fetch->default_value, 16);
    }
    return 1;
}

static inline u32 rsx_vertex_remap_hash(u64 value, u32 mask)
{
    value ^= value >> 32;
    value *= 0x9e3779b97f4a7c15ull;
    return (u32)(value >> 32) & mask;
}

int rsx_vertex_remap_build(
    rsx_vertex_remap* remap, rsx_vertex_ref* refs, u32 count,
    u32* unique_count)
{
    if (!remap || (!refs && count) || !unique_count)
        return 0;
    *unique_count = count;
    if (!count)
        return 1;

    if (count > remap->occurrence_capacity) {
        u32* occurrences = (u32*)realloc(
            remap->occurrence_to_unique, (size_t)count * sizeof(u32));
        if (!occurrences)
            return 0;
        remap->occurrence_to_unique = occurrences;
        remap->occurrence_capacity = count;
    }

    if (count > UINT_MAX / 2u)
        return 0;
    u32 slot_capacity = 16u;
    const u32 required_slots = count * 2u;
    while (slot_capacity < required_slots) {
        if (slot_capacity > UINT_MAX / 2u)
            return 0;
        slot_capacity *= 2u;
    }
    if (slot_capacity > remap->slot_capacity) {
        rsx_vertex_remap_slot* slots = (rsx_vertex_remap_slot*)realloc(
            remap->slots, (size_t)slot_capacity * sizeof(*slots));
        if (!slots)
            return 0;
        remap->slots = slots;
        remap->slot_capacity = slot_capacity;
        memset(remap->slots, 0,
               (size_t)remap->slot_capacity * sizeof(*remap->slots));
        remap->generation = 1u;
    } else {
        remap->generation++;
        if (!remap->generation) {
            memset(remap->slots, 0,
                   (size_t)remap->slot_capacity * sizeof(*remap->slots));
            remap->generation = 1u;
        }
    }

    u32 unique = 0;
    const u32 mask = remap->slot_capacity - 1u;
    const u32 gen = remap->generation;
    rsx_vertex_remap_slot* const slots = remap->slots;
    u32* const occ = remap->occurrence_to_unique;
    for (u32 occurrence = 0; occurrence < count; occurrence++) {
        const rsx_vertex_ref ref = refs[occurrence];
        const u64 key = ((u64)ref.base_index << 32) | ref.vertex_id;
        u32 slot_index = rsx_vertex_remap_hash(key, mask);
        for (;;) {
            rsx_vertex_remap_slot* slot = &slots[slot_index];
            const u32 sgen = slot->generation;
            if (sgen != gen) {
                slot->key = key;
                slot->value = unique;
                slot->generation = gen;
                refs[unique] = ref;
                occ[occurrence] = unique;
                unique++;
                break;
            }
            if (slot->key == key) {
                occ[occurrence] = slot->value;
                break;
            }
            slot_index = (slot_index + 1u) & mask;
        }
    }
    *unique_count = unique;
    return 1;
}

u32 rsx_vertex_remap_index(
    const rsx_vertex_remap* remap, u32 occurrence)
{
    return remap && occurrence < remap->occurrence_capacity
        ? remap->occurrence_to_unique[occurrence] : occurrence;
}

void rsx_vertex_remap_destroy(rsx_vertex_remap* remap)
{
    if (!remap)
        return;
    free(remap->occurrence_to_unique);
    free(remap->slots);
    memset(remap, 0, sizeof(*remap));
}

int rsx_vertex_topology_plan(
    u32 primitive, int refs_remapped, int* indexed)
{
    if (!indexed)
        return 0;
    switch (primitive) {
    case RSX_PRIMITIVE_TRIANGLES:
        *indexed = refs_remapped != 0;
        return 1;
    case RSX_PRIMITIVE_TRIANGLE_STRIP:
    case RSX_PRIMITIVE_TRIANGLE_FAN:
    case RSX_PRIMITIVE_QUADS:
        *indexed = 1;
        return 1;
    default:
        *indexed = 0;
        return 0;
    }
}
