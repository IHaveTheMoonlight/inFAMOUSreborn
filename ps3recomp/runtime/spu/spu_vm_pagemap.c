/* Committed-page bitmap: one bit per 64 KB page across the 4 GB guest space
 * (8 KB total). The MFC DMA guard (mfc_ea_range_committed in spu_dma.h) tests
 * these bits instead of calling VirtualQuery per transfer -- the syscall version
 * measured 94 CPU-s in a 50 s run.
 *
 * Storage lives here, in the runtime, because spu_dma.h is a header inlined into
 * whichever TU handles MFC (the runtime's spu_channels.c, or a per-game override
 * of it). It used to be defined in lbp/main.cpp, which made every other port fail
 * to link. Titles whose demand-commit fault handler seeds the bitmap just declare
 * `extern uint8_t g_vm_page_bitmap[65536/8]` and set bits; the guard treats it as
 * a self-healing cache (miss -> one VirtualQuery -> remember), so a port that
 * never seeds it is correct, just slower on first touch per page. */

/* 8 KB aligned (also covers 4 KB pages and x86/Apple cache lines): the bitmap
 * is a hot read-mostly table shared by all SPU workers (mfc_ea_range_committed
 * / atomic fast paths). Aligning it keeps the 8 KB table off unrelated global
 * cache lines, makes it span exactly two host 4 KB pages, and since 2 MB is a
 * multiple of 8 KB, guarantees both pages stay inside one 2 MB hugepage/TLB
 * region instead of possibly crossing that boundary. */
/* Hidden visibility marks the table non-preemptible so the linker can relax
 * PIC/GOT accesses to it in every same-image TU to direct RIP-relative loads
 * (the same trick as the internal SPU fastjmp symbols). */
#if (defined(__GNUC__) || defined(__clang__)) && !defined(_WIN32)
#  define SPU_PAGEMAP_HIDDEN __attribute__((visibility("hidden")))
#else
#  define SPU_PAGEMAP_HIDDEN
#endif
/* Explicit zero initializer forces a real zero-fill .bss definition (even
 * under -fcommon) so the 8 KB alignment and hidden visibility are preserved
 * in the object rather than downgraded to a common symbol. */
_Alignas(8192) SPU_PAGEMAP_HIDDEN unsigned char g_vm_page_bitmap[65536 / 8] = { 0 };
#undef SPU_PAGEMAP_HIDDEN
