/*
 * ps3recomp - RSX primitive types
 *
 * Two questions every backend has to answer about a primitive, and neither is
 * host-API business:
 *
 *   - can the hardware draw it directly, or must the CPU expand it first?
 *   - which of the topologies every modern API does have does it become?
 *
 * Both were being answered separately in three places, and the three did not
 * agree. The D3D12 backend dispatched on bare numbers (`primitive == 8`) with
 * the name only in a comment. The Metal backend had its own prim_to_metal and
 * prim_needs_expansion. This header had a third set that nothing called at all
 * -- and which counted LINE_LOOP as needing conversion while leaving POLYGON
 * out, the opposite of what Metal did. Those dead helpers generated index
 * buffers, which is not how either backend actually works: both expand
 * vertices on the CPU. They are gone rather than reconciled; a third backend
 * following them would have written the wrong thing.
 */
#ifndef PS3RECOMP_RSX_PRIMITIVES_H
#define PS3RECOMP_RSX_PRIMITIVES_H

#include "rsx_commands.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Tiny classification and index-emission helpers sit directly in the draw
 * path. Force them inline on every compiler the renderer supports; the plain
 * `inline` hint is not honoured by MSVC in C mode and was left to the linker
 * at low optimisation levels. */
#if defined(_MSC_VER)
#define RSX_PRIM_ALWAYS_INLINE __forceinline
#elif defined(__GNUC__) || defined(__clang__)
#define RSX_PRIM_ALWAYS_INLINE __attribute__((always_inline)) inline
#else
#define RSX_PRIM_ALWAYS_INLINE inline
#endif

/* The topologies every modern host API has. A backend maps these to its own
 * enum; nothing here assumes any particular API's numbering. */
typedef enum {
    RSX_TOPOLOGY_UNSUPPORTED = 0,
    RSX_TOPOLOGY_POINTS,
    RSX_TOPOLOGY_LINES,
    RSX_TOPOLOGY_LINE_STRIP,
    RSX_TOPOLOGY_TRIANGLES,
    RSX_TOPOLOGY_TRIANGLE_STRIP
} rsx_topology;

/* Does drawing this primitive require the CPU to expand it into triangles
 * first?
 *
 * Quads, quad strips, triangle fans and polygons have no equivalent on any
 * modern API, so their vertices must be re-emitted as a triangle list.
 *
 * LINE_LOOP is deliberately NOT in that set. It is a line strip plus one
 * closing edge, which is a smaller fix than a full expansion, and both
 * backends currently approximate it as a plain strip -- so saying "yes" here
 * would claim an expansion that neither performs. Whoever closes the loop
 * should revisit this, and the test says so. */
static RSX_PRIM_ALWAYS_INLINE int rsx_primitive_needs_expansion(u32 rsx_prim)
{
    /* Bits 7..10 (FAN, QUADS, QUAD_STRIP, POLYGON) expand. A single range
     * check plus a shift-and-mask avoids a rodata load in the draw path. */
    return rsx_prim < 16u ? (int)((0x780u >> rsx_prim) & 1u) : 0;
}

/* The topology this primitive is DRAWN as, after any expansion above.
 *
 * So the expandable types report TRIANGLES: that is what comes out of the
 * expansion, not a claim the hardware understands them. LINE_LOOP reports
 * LINE_STRIP, matching the approximation described above. */
static RSX_PRIM_ALWAYS_INLINE rsx_topology rsx_primitive_topology(u32 rsx_prim)
{
    /* Indexed by the raw NV4097 primitive id, one nibble per entry so the
     * 16-entry table lives in one immediate instead of a rodata load:
     *   0:END 0, 1:POINTS 1, 2:LINES 2, 3:LOOP 3, 4:STRIP 3,
     *   5:TRIANGLES 4, 6:STRIP 5, 7:FAN 4, 8:QUADS 4, 9:QSTRIP 4,
     *   10:POLYGON 4, 11..15:0. Values outside 0..15 are unsupported. */
    return rsx_prim < 16u
        ? (rsx_topology)((0x0000044445433210ULL >> (rsx_prim << 2)) & 0xFu)
        : RSX_TOPOLOGY_UNSUPPORTED;
}

/* Index count for a single restart-free strip/fan segment of `vertices`
 * vertices: (N-2) triangles, three indices each. */
static RSX_PRIM_ALWAYS_INLINE u32 rsx_primitive_strip_index_count(u32 vertices)
{
    return vertices >= 3u ? (vertices - 2u) * 3u : 0u;
}

/* Index count for a quad list of `vertices` vertices: floor(N/4) quads,
 * two triangles per quad. */
static RSX_PRIM_ALWAYS_INLINE u32 rsx_primitive_quad_index_count(u32 vertices)
{
    return (vertices >> 2) * 6u;
}

/* Append one strip segment's expanded triangle-list indices. `first` is the
 * absolute vertex index of the segment's first vertex, `count` its vertex
 * count. Returns the number of indices written. Pairs of triangles share
 * vertices and alternate winding, so emitting them two at a time removes
 * the per-index parity branch and cuts loop overhead in half. */
static RSX_PRIM_ALWAYS_INLINE u32 rsx_primitive_emit_strip_indices(
    u32* out, u32 first, u32 count)
{
    if (count < 3u)
        return 0u;
    const u32 triangles = count - 2u;
    u32* p = out;
    u32 i = 0u;
    for (; triangles - i > 3u; i += 4u, p += 12) {
        const u32 v = first + i;
        p[0] = v;      p[1] = v + 1u; p[2] = v + 2u;
        p[3] = v + 2u; p[4] = v + 1u; p[5] = v + 3u;
        p[6] = v + 2u; p[7] = v + 3u; p[8] = v + 4u;
        p[9] = v + 4u; p[10] = v + 3u; p[11] = v + 5u;
    }
    for (; triangles - i > 1u; i += 2u, p += 6) {
        const u32 v = first + i;
        p[0] = v;      p[1] = v + 1u; p[2] = v + 2u;
        p[3] = v + 2u; p[4] = v + 1u; p[5] = v + 3u;
    }
    if (i < triangles) {
        const u32 v = first + i;
        p[0] = v; p[1] = v + 1u; p[2] = v + 2u;
    }
    return triangles * 3u;
}

/* Append one triangle-fan segment's expanded triangle-list indices. The
 * centre vertex is loaded once for the whole segment; two rim vertices are
 * reused per unrolled pair. */
static RSX_PRIM_ALWAYS_INLINE u32 rsx_primitive_emit_fan_indices(
    u32* out, u32 first, u32 count)
{
    if (count < 3u)
        return 0u;
    const u32 triangles = count - 2u;
    u32* p = out;
    u32 i = 1u;
    for (; i < triangles && triangles - i > 2u; i += 4u, p += 12) {
        const u32 v = first + i;
        p[0] = first; p[1] = v;      p[2] = v + 1u;
        p[3] = first; p[4] = v + 1u; p[5] = v + 2u;
        p[6] = first; p[7] = v + 2u; p[8] = v + 3u;
        p[9] = first; p[10] = v + 3u; p[11] = v + 4u;
    }
    for (; i < triangles; i += 2u, p += 6) {
        const u32 v = first + i;
        p[0] = first; p[1] = v;      p[2] = v + 1u;
        p[3] = first; p[4] = v + 1u; p[5] = v + 2u;
    }
    if (i + 1u < count) {
        const u32 v = first + i;
        p[0] = first; p[1] = v; p[2] = v + 1u;
    }
    return triangles * 3u;
}

/* Append quad-list expanded triangle-list indices (two triangles per quad,
 * diagonal 0-2), two quads per iteration. */
static RSX_PRIM_ALWAYS_INLINE u32 rsx_primitive_emit_quad_indices(
    u32* out, u32 first_vertex, u32 vertex_count)
{
    const u32 quads = vertex_count >> 2;
    u32* p = out;
    u32 base = first_vertex;
    u32 q = 0u;
    for (; quads - q >= 4u; q += 4u, base += 16u, p += 24) {
        p[0] = base;       p[1] = base + 1u;  p[2] = base + 2u;
        p[3] = base + 2u;  p[4] = base + 3u;  p[5] = base;
        p[6] = base + 4u;  p[7] = base + 5u;  p[8] = base + 6u;
        p[9] = base + 6u;  p[10] = base + 7u; p[11] = base + 4u;
        p[12] = base + 8u; p[13] = base + 9u; p[14] = base + 10u;
        p[15] = base + 10u; p[16] = base + 11u; p[17] = base + 8u;
        p[18] = base + 12u; p[19] = base + 13u; p[20] = base + 14u;
        p[21] = base + 14u; p[22] = base + 15u; p[23] = base + 12u;
    }
    for (; quads - q >= 2u; q += 2u, base += 8u, p += 12) {
        p[0] = base;      p[1] = base + 1u; p[2] = base + 2u;
        p[3] = base + 2u; p[4] = base + 3u; p[5] = base;
        p[6] = base + 4u; p[7] = base + 5u; p[8] = base + 6u;
        p[9] = base + 6u; p[10] = base + 7u; p[11] = base + 4u;
    }
    if (q < quads) {
        p[0] = base;      p[1] = base + 1u; p[2] = base + 2u;
        p[3] = base + 2u; p[4] = base + 3u; p[5] = base;
    }
    return quads * 6u;
}

#ifdef __cplusplus
}
#endif
#endif
