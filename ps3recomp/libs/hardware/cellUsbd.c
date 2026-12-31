/*
 * ps3recomp - cellUsbd HLE implementation
 *
 * Stub. Init/term work, no USB devices are enumerated.
 * Games that require specific USB peripherals will need
 * proper device emulation.
 */

#include "cellUsbd.h"
#include <stdio.h>
#include <string.h>
#include "../../runtime/ppu/ppu_memory.h"   /* GUEST_PTR, vm_read/vm_write: guest EA -> host */

/* Internal state */

static int s_initialized = 0;

#define MAX_LDD_OPS 8
static const CellUsbdLddOps* s_ldd_ops[MAX_LDD_OPS];
static int s_ldd_count = 0;

#if defined(_MSC_VER)
#define USBD_NOINLINE __declspec(noinline)
#define USBD_COLD
#elif defined(__GNUC__) || defined(__clang__)
#define USBD_NOINLINE __attribute__((noinline, cold))
#define USBD_COLD     __attribute__((cold))
#else
#define USBD_NOINLINE
#define USBD_COLD
#endif

#if defined(__GNUC__) || defined(__clang__)
#define USBD_UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#define USBD_UNLIKELY(x) (x)
#endif

/* Cold trace helpers keep printf formatting out of lifecycle/poll paths. */
static USBD_NOINLINE void log_usbd_init(void)
{
    printf("[cellUsbd] Init()\n");
}

static USBD_NOINLINE void log_usbd_end(void)
{
    printf("[cellUsbd] End()\n");
}

static USBD_NOINLINE void log_usbd_register_ldd(const CellUsbdLddOps* ops)
{
    /* CellUsbdLddOps leads with a char* -- a 4-byte EA to the guest. */
    u32 name_ea = ops ? vm_read32((u32)(uintptr_t)ops) : 0;
    printf("[cellUsbd] RegisterLdd(%s)\n",
           name_ea ? (const char*)(vm_base + name_ea) : (ops ? "?" : "null"));
}

/* API */

USBD_COLD s32 cellUsbdInit(void)
{
    log_usbd_init();
    if (USBD_UNLIKELY(s_initialized))
        return (s32)CELL_USBD_ERROR_ALREADY_INITIALIZED;
    /* Every reader/writer of s_ldd_ops is bounded by s_ldd_count, so resetting
     * the count retires the table without clearing 8 unused pointers. */
    s_ldd_count = 0;
    s_initialized = 1;
    return CELL_OK;
}

USBD_COLD s32 cellUsbdEnd(void)
{
    log_usbd_end();
    s_initialized = 0;
    return CELL_OK;
}

USBD_COLD s32 cellUsbdRegisterLdd(const CellUsbdLddOps* ops)
{
    log_usbd_register_ldd(ops);
    if (USBD_UNLIKELY(!s_initialized)) return (s32)CELL_USBD_ERROR_NOT_INITIALIZED;
    if (USBD_UNLIKELY(!ops)) return (s32)CELL_USBD_ERROR_INVALID_ARGUMENT;
    if (USBD_UNLIKELY(s_ldd_count >= MAX_LDD_OPS)) return (s32)CELL_USBD_ERROR_INVALID_ARGUMENT;
    s_ldd_ops[s_ldd_count++] = ops;
    return CELL_OK;
}

USBD_COLD s32 cellUsbdUnregisterLdd(const CellUsbdLddOps* ops)
{
    if (USBD_UNLIKELY(!s_initialized)) return (s32)CELL_USBD_ERROR_NOT_INITIALIZED;
    for (int i = 0; i < s_ldd_count; i++) {
        if (s_ldd_ops[i] == ops) {
            int remaining = s_ldd_count - i - 1;
            if (remaining > 0)
                memmove(&s_ldd_ops[i], &s_ldd_ops[i + 1],
                        (size_t)remaining * sizeof s_ldd_ops[0]);
            s_ldd_count--;
            return CELL_OK;
        }
    }
    return CELL_OK;
}

s32 cellUsbdGetDeviceList(CellUsbdDeviceInfo* list, u32 maxDevices,
                            u32* numDevices)
{
    (void)list; (void)maxDevices;
    if (USBD_UNLIKELY(!s_initialized)) return (s32)CELL_USBD_ERROR_NOT_INITIALIZED;
    if (USBD_UNLIKELY(!numDevices)) return (s32)CELL_USBD_ERROR_INVALID_ARGUMENT;
    vm_write32((u32)(uintptr_t)numDevices, 0); /* no devices */
    return CELL_OK;
}

s32 cellUsbdOpenPipe(CellUsbdDeviceId deviceId, u32 endpoint,
                       CellUsbdPipeId* pipeId)
{
    (void)deviceId; (void)endpoint; (void)pipeId;
    return (s32)CELL_USBD_ERROR_NO_DEVICE;
}

s32 cellUsbdClosePipe(CellUsbdPipeId pipeId)
{
    (void)pipeId;
    return (s32)CELL_USBD_ERROR_PIPE_NOT_FOUND;
}

s32 cellUsbdBulkTransfer(CellUsbdPipeId pipeId, void* data,
                           u32 length, u32* transferred)
{
    (void)pipeId; (void)data; (void)length; (void)transferred;
    return (s32)CELL_USBD_ERROR_PIPE_NOT_FOUND;
}

s32 cellUsbdControlTransfer(CellUsbdPipeId pipeId, u8 requestType,
                              u8 request, u16 value, u16 index,
                              void* data, u32 length, u32* transferred)
{
    (void)pipeId; (void)requestType; (void)request;
    (void)value; (void)index; (void)data; (void)length; (void)transferred;
    return (s32)CELL_USBD_ERROR_PIPE_NOT_FOUND;
}
