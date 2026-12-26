/*
 * ps3recomp - cellUserInfo HLE implementation
 *
 * Reports a single default user (ID=00000001, name="User").
 */

#include "cellUserInfo.h"
#include "../../runtime/ps3_log.h"
#include <stdio.h>
#include <string.h>
#include <stdint.h>
#ifdef _MSC_VER
#include <stdlib.h>
#endif
#include "../../runtime/ppu/ppu_memory.h"   /* vm_base (guest mem) */
/* HLE args arrive as guest effective addresses; translate before deref. */
#define GUEST_PTR(p, T) ((T)((p) ? (void*)(vm_base + (uint32_t)(uintptr_t)(p)) : (void*)0))
/* The guest is big-endian; u32 fields we write into guest structs must be stored
 * byte-swapped or the guest reads them mangled (e.g. a count of 1 read as
 * 0x01000000 = 16.7M, blowing up the caller's enumeration loop). */
static inline u32 userinfo_be32(u32 v)
{
#if defined(_MSC_VER)
    return _byteswap_ulong(v);
#elif defined(__GNUC__) || defined(__clang__)
    return __builtin_bswap32(v);
#else
    return ((v & 0x000000FFu) << 24) | ((v & 0x0000FF00u) << 8) |
           ((v & 0x00FF0000u) >> 8)  | ((v & 0xFF000000u) >> 24);
#endif
}

/* ---------------------------------------------------------------------------
 * Internal state
 * -----------------------------------------------------------------------*/

/* The emulated PS3 has one user */
#define EMU_USER_ID     CELL_USERINFO_DEFAULT_USER_ID
#define EMU_USER_NAME   "User"
#define EMU_HOME_DIR    "/dev_hdd0/home/00000001"

static u32 s_selected_user = EMU_USER_ID;

/* ---------------------------------------------------------------------------
 * API implementations
 * -----------------------------------------------------------------------*/

s32 cellUserInfoGetStat(u32 id, CellUserInfoUserStat* stat)
{
    if (!stat)
        return CELL_USERINFO_ERROR_PARAM;
    stat = GUEST_PTR(stat, CellUserInfoUserStat*);

    if (id != EMU_USER_ID)
        return CELL_USERINFO_ERROR_NOUSER;

    /* NOTE: write ONLY the real 68-byte struct (id+name). Anything more
     * overflows the guest's stack buffer (see header comment). */
    memset(stat, 0, sizeof(CellUserInfoUserStat));
    stat->id = userinfo_be32(EMU_USER_ID);
    memcpy(stat->name, EMU_USER_NAME, sizeof(EMU_USER_NAME));

    return CELL_OK;
}

s32 cellUserInfoGetList(u32* listNum, CellUserInfoUserList* list, u32* currentUser)
{
    if (ps3_log_verbose())
        printf("[cellUserInfo] GetList()\n");
    u32* listNum_h = GUEST_PTR(listNum, u32*);
    CellUserInfoUserList* list_h = GUEST_PTR(list, CellUserInfoUserList*);
    u32* currentUser_h = GUEST_PTR(currentUser, u32*);

    if (listNum_h)
        *listNum_h = userinfo_be32(1);

    if (list_h) {
        memset(list_h, 0, sizeof(CellUserInfoUserList));
        list_h->userId[0] = userinfo_be32(EMU_USER_ID);
    }

    if (currentUser_h)
        *currentUser_h = userinfo_be32(EMU_USER_ID);

    return CELL_OK;
}

s32 cellUserInfoSelectUser_ListSet(u32 listType,
                                    const CellUserInfoListSet* listSet,
                                    CellUserInfoFinishCallback callback,
                                    void* userdata)
{
    (void)listType;
    (void)listSet;
    if (ps3_log_verbose())
        printf("[cellUserInfo] SelectUser_ListSet()\n");

    /* Auto-select the default user */
    s_selected_user = EMU_USER_ID;

    /* Invoke callback immediately (synchronous selection) */
    if (callback)
        callback(CELL_OK, EMU_USER_ID, userdata);

    return CELL_OK;
}

s32 cellUserInfoSelectUser_ListGet(u32* selectedUser)
{
    if (ps3_log_verbose())
        printf("[cellUserInfo] SelectUser_ListGet()\n");

    if (!selectedUser)
        return CELL_USERINFO_ERROR_PARAM;
    selectedUser = GUEST_PTR(selectedUser, u32*);

    *selectedUser = userinfo_be32(s_selected_user);
    return CELL_OK;
}

s32 cellUserInfoEnableOverlay(s32 enable)
{
    if (ps3_log_verbose())
        printf("[cellUserInfo] EnableOverlay(%d)\n", enable);
    /* No-op in recomp -- no system overlay */
    return CELL_OK;
}

s32 cellUserInfoGetHomeDir(u32 id, char* homePath, u32 homePathSize)
{
    if (ps3_log_verbose())
        printf("[cellUserInfo] GetHomeDir(id=%u)\n", id);

    if (!homePath || homePathSize == 0)
        return CELL_USERINFO_ERROR_PARAM;
    homePath = GUEST_PTR(homePath, char*);

    if (id != EMU_USER_ID)
        return CELL_USERINFO_ERROR_NOUSER;

    const size_t cap = (size_t)homePathSize - 1u;
    const size_t len = sizeof(EMU_HOME_DIR) - 1u;
    if (len < cap) {
        memcpy(homePath, EMU_HOME_DIR, len);
        memset(homePath + len, 0, cap - len + 1u);
    } else {
        memcpy(homePath, EMU_HOME_DIR, cap);
        homePath[cap] = '\0';
    }

    return CELL_OK;
}
