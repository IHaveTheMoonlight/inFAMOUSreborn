#ifndef RSX_PARTICLE_RESOLUTION_H
#define RSX_PARTICLE_RESOLUTION_H
#if defined(_MSC_VER)
#  define RSX_PARTICLE_INLINE __forceinline
#  define RSX_PARTICLE_LIKELY(x)   (x)
#  define RSX_PARTICLE_UNLIKELY(x) (x)
#else
#  define RSX_PARTICLE_INLINE inline __attribute__((always_inline))
#  if defined(__GNUC__) || defined(__clang__)
#    define RSX_PARTICLE_LIKELY(x)   __builtin_expect(!!(x), 1)
#    define RSX_PARTICLE_UNLIKELY(x) __builtin_expect(!!(x), 0)
#  else
#    define RSX_PARTICLE_LIKELY(x)   (x)
#    define RSX_PARTICLE_UNLIKELY(x) (x)
#  endif
#endif
/* Opt-in inFamous particle target scaling. Guest texture coordinates and
 * pitches stay in guest units; only GPU attachments/viewports are enlarged. */
static RSX_PARTICLE_INLINE void rsx_particle_size(unsigned* w, unsigned* h, int enabled,
                                                   unsigned display_w, unsigned display_h)
{
    /* opt-in: disabled is the common case */
    if (RSX_PARTICLE_LIKELY(!enabled)) return;
    if (RSX_PARTICLE_UNLIKELY(((display_w ^ 1280u) | (display_h ^ 720u) |
                               (*w ^ 512u) | (*h ^ 288u)) != 0u)) return;
    *w = display_w;
    *h = display_h;
}
#endif
