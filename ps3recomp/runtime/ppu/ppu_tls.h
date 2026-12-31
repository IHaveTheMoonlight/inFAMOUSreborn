/*
 * ps3recomp - the thread-local storage qualifier, on its own.
 *
 * PPU_THREAD_LOCAL is defined in three places that must agree: here,
 * ppu_context.h, and the lifter's HEADER_PREAMBLE (tools/ppu_lifter.py) which
 * bakes it into every generated ppu_recomp.h. The #ifndef makes including any
 * combination harmless.
 *
 * It lives in its own header because the boot scaffold and the loader need the
 * QUALIFIER but must not pull in a second definition of `ppu_context`: a port
 * built from a generated ppu_recomp.h already declares that struct, and
 * including ppu_context.h there is a redefinition error. Ports generated before
 * the qualifier existed do not define it at all, so the scaffold has to carry
 * its own reachable definition or it fails to build against exactly those
 * (older, not yet re-lifted) titles.
 *
 * Per-platform spelling (all are the native, guard-free TLS model so a read
 * compiles to a single TP-relative load/store):
 *   - MSVC / clang-cl: __declspec(thread). clang-cl additionally needs
 *     require_constant_initialization in C++ or it emits an on-demand TLS-init
 *     guard in front of every access to an extern thread-local (v181).
 *   - ELF (Linux/BSD) GCC/Clang: __thread with initial-exec, which resolves the
 *     offset from the thread pointer instead of calling __tls_get_addr from
 *     -fPIC lifted code. The runtime/executable is statically linked, so IE is
 *     safe; layout is unchanged. Non-PIC/non-PIE executable builds (where the
 *     module is known to be the main executable) can use the cheaper local-exec
 *     model: a direct TP-relative offset with no GOT slot load. PIC/PIE builds
 *     keep initial-exec so shared objects stay valid.
 *   - macOS (Mach-O): __thread uses the native TLV access; tls_model is ELF-only
 *     and is deliberately not applied.
 *   - Windows clang (gnu target): __declspec(thread) selects native TLS rather
 *     than emutls. MinGW GCC keeps __thread (native TLS where supported).
 *   - Everything else: GNU __thread, the baseline accepted by GCC/Clang.
 */
#ifndef PS3RECOMP_PPU_TLS_H
#define PS3RECOMP_PPU_TLS_H

#ifndef PPU_THREAD_LOCAL
#  if defined(_WIN32) && defined(__clang__) && defined(__cplusplus)
     /* v181: clang-cl / clang Windows (MSVC >= 19.25 compat) puts an on-demand TLS-init guard (__tls_guard test + call) in
      * front of EVERY access to an extern thread-local -- ~200k sites in the lifted PPU code (the g_trampoline_fn drain
      * after each call). require_constant_initialization tells it the object needs no dynamic init (clang ENFORCES that
      * at every definition: a non-constant initializer is a compile error), so the guard goes. C ignores it. */
#    define PPU_THREAD_LOCAL __attribute__((require_constant_initialization)) __declspec(thread)
#  elif defined(_MSC_VER)
#    define PPU_THREAD_LOCAL __declspec(thread)
#  elif defined(__ELF__) && (defined(__GNUC__) || defined(__clang__))
     /* Static-linked runtime/executable TLS: resolve the offset from the thread
      * pointer directly instead of emitting a general-dynamic __tls_get_addr
      * call on every hot read in -fPIC builds. Layout is unchanged. v211: clang
      * C++ also asserts constant initialization here, dropping the TLS-init
      * guard for the same reason clang-cl needs it above. */
#    if defined(__clang__) && defined(__cplusplus)
#      if defined(__PIC__) || defined(__PIE__)
#        define PPU_THREAD_LOCAL __attribute__((require_constant_initialization)) __thread __attribute__((tls_model("initial-exec")))
#      else
#        define PPU_THREAD_LOCAL __attribute__((require_constant_initialization)) __thread __attribute__((tls_model("local-exec")))
#      endif
#    else
#      if defined(__PIC__) || defined(__PIE__)
#        define PPU_THREAD_LOCAL __thread __attribute__((tls_model("initial-exec")))
#      else
#        define PPU_THREAD_LOCAL __thread __attribute__((tls_model("local-exec")))
#      endif
#    endif
#  elif defined(_WIN32) && defined(__clang__)
#    define PPU_THREAD_LOCAL __declspec(thread)
#  elif defined(__APPLE__) && (defined(__GNUC__) || defined(__clang__))
#    if defined(__clang__) && defined(__cplusplus)
#      define PPU_THREAD_LOCAL __attribute__((require_constant_initialization)) __thread
#    else
#      define PPU_THREAD_LOCAL __thread
#    endif
#  else
#    define PPU_THREAD_LOCAL __thread
#  endif
#endif

#endif /* PS3RECOMP_PPU_TLS_H */
