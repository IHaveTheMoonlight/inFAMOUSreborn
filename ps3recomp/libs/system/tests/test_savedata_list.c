/* clang -std=gnu17 -ffunction-sections -Wl,--gc-sections -I ps3recomp/include -I ps3recomp/runtime/ppu -I ps3recomp/runtime/spu ps3recomp/libs/system/tests/test_savedata_list.c -o /tmp/test_savedata_list && /tmp/test_savedata_list */
#include "../cellSaveData.c"
#include <assert.h>
#include <utime.h>

uint8_t* vm_base;
uint32_t ppu_vm_size;
int g_resv_store_active;
uint32_t g_ww_lo, g_ww_hi;
void ppu_resv_break_store(uint64_t ea) { (void)ea; }
void ps3_ww_report_inline(uint32_t a, uint64_t v, int w) { (void)a; (void)v; (void)w; }
int spu_coh_is_reserved(uint32_t a) { (void)a; return 0; }
void spu_coh_notify_write(uint32_t a) { (void)a; }
void spu_lockline_lock(void) {}
void spu_lockline_unlock(void) {}

ps3_guest_caller_fn g_ps3_guest_caller;

/* Test state */
static int g_phase; /* 0 = save slot 1, 1 = save slot 2, 2 = autoload, 3 = listload2 */
static int g_file_step;
static int g_post_load_calls;
static char g_autoload_first[32];
static char g_autoload_second[32];
static char g_autoload_first_lp[8];
static char g_loaded_dir[32];
static char g_loaded_detail[1024];
static char g_loaded_subtitle[128];
static u32  g_loaded_sizekb;

static const char g_payload_1[] = "INFAMOUS_SAVE_SLOT_ONE_DATA";
static const char g_payload_2[] = "INFAMOUS_SAVE_SLOT_TWO_NEWEST_DATA";
static const char g_detail_multiline[] = "Line 1: Genesis\nLine 2: Karma=Hero\\Path";

static void on_post_load(void) { g_post_load_calls++; }

static void guest_cb(u32 opd, u64 cb, u64 get, u64 set,
                     u64 a, u64 b, u64 c, u64 d, u64 e)
{
    assert(!a && !b && !c && !d && !e);
    if (opd == 0x800) {
        /* funcList (ListSave2 / ListLoad2) or funcFixed (ListAutoLoad) */
        if (g_phase == 0) {
            /* Save slot 1 via newData */
            assert(vm_read32(cb + 16) == 0x1111);
            assert(vm_read32(get + 0) == 0); /* empty dir (incomplete dir without PARAM.SFO ignored) */
            vm_write32(cb + 16, 0x2222);
            /* CellSaveDataListNewData at 0x600: dirName* at +4 -> 0x640 */
            strcpy((char*)vm_base + 0x640, "BLES00000_INFAMOUS_1");
            vm_write32(0x600 + 0, 0);
            vm_write32(0x600 + 4, 0x640);
            vm_write32(set + 0, CELL_SAVEDATA_FOCUSPOS_NEWDATA);
            vm_write32(set + 16, 0x600);
        } else if (g_phase == 1) {
            /* Save slot 2 via newData (while slot 1 exists) */
            assert(vm_read32(cb + 16) == 0x1111);
            assert(vm_read32(get + 0) == 1);
            assert(vm_read32(get + 4) == 1);
            u32 list_ea = vm_read32(get + 8);
            assert(strcmp((char*)vm_base + list_ea, "BLES00000_INFAMOUS_1") == 0);
            vm_write32(cb + 16, 0x2222);
            strcpy((char*)vm_base + 0x640, "BLES00000_INFAMOUS_2");
            vm_write32(0x600 + 0, 0);
            vm_write32(0x600 + 4, 0x640);
            vm_write32(set + 0, CELL_SAVEDATA_FOCUSPOS_NEWDATA);
            vm_write32(set + 16, 0x600);
        } else if (g_phase == 2) {
            /* ListAutoLoad (funcFixed): verify MODIFIEDTIME DESCENT put slot 2 first! */
            assert(vm_read32(get + 0) == 2);
            assert(vm_read32(get + 4) == 2);
            u32 list_ea = vm_read32(get + 8);
            memcpy(g_autoload_first, vm_base + list_ea, 32);
            memcpy(g_autoload_first_lp, vm_base + list_ea + 32, 8);
            memcpy(g_autoload_second, vm_base + list_ea + 48, 32);
            /* Finish enumeration cleanly without loading yet */
            vm_write32(cb, CELL_SAVEDATA_CBRESULT_OK_LAST);
        } else if (g_phase == 3) {
            /* ListLoad2: focusPosition = DIRNAME targeting slot 1 specifically */
            assert(vm_read32(cb + 16) == 0x3333);
            assert(vm_read32(get + 0) == 2);
            assert(vm_read32(get + 4) == 2);
            u32 list_ea = vm_read32(get + 8);
            /* Verify newest-first sort in ListLoad2 too */
            assert(strcmp((char*)vm_base + list_ea, "BLES00000_INFAMOUS_2") == 0);
            assert(strcmp((char*)vm_base + list_ea + 48, "BLES00000_INFAMOUS_1") == 0);
            vm_write32(cb + 16, 0x4444);
            strcpy((char*)vm_base + 0x680, "BLES00000_INFAMOUS_1");
            vm_write32(set + 0, CELL_SAVEDATA_FOCUSPOS_DIRNAME);
            vm_write32(set + 4, 0x680);
            vm_write32(set + 8, 2);
            vm_write32(set + 12, list_ea);
        }
    } else if (opd == 0x900) {
        /* funcStat */
        if (g_phase == 0 || g_phase == 1) {
            assert(vm_read32(cb + 16) == 0x2222); /* userdata propagated from funcList! */
            assert(vm_read32(get + 4) == 1);      /* isNewData == 1 */
            /* Populate CellSaveDataSystemFileParam inside get+64 */
            strcpy((char*)vm_base + get + 64 + 0, "inFamous");
            strcpy((char*)vm_base + get + 64 + 128, g_phase == 0 ? "1. Genesis" : "2. Neon");
            strcpy((char*)vm_base + get + 64 + 256, g_detail_multiline);
            vm_write32(get + 64 + 1280, 0);
            strcpy((char*)vm_base + get + 64 + 1288, g_phase == 0 ? "LP1" : "LP2");
            vm_write32(set + 0, get + 64); /* setParam* */
            vm_write32(cb + 16, 0x5555);
        } else if (g_phase == 3) {
            assert(vm_read32(cb + 16) == 0x4444); /* userdata propagated from funcList! */
            assert(vm_read32(get + 4) == 0);      /* existing save */
            memcpy(g_loaded_dir, vm_base + get + 32, 32);
            memcpy(g_loaded_subtitle, vm_base + get + 64 + 128, 128);
            memcpy(g_loaded_detail, vm_base + get + 64 + 256, 1024);
            g_loaded_sizekb = vm_read32(get + 1620);
            vm_write32(cb + 16, 0x6666);
        }
    } else if (opd == 0xA00) {
        /* funcFile */
        if (g_phase == 0 || g_phase == 1) {
            assert(vm_read32(cb + 16) == 0x5555);
            if (g_file_step == 1) {
                vm_write32(cb, CELL_SAVEDATA_CBRESULT_OK_LAST);
                g_file_step++;
                return;
            }
            const char* data = (g_phase == 0) ? g_payload_1 : g_payload_2;
            u32 len = (u32)strlen(data) + 1u;
            strcpy((char*)vm_base + 0x700, "STATE");
            memcpy(vm_base + 0x800, data, len);
            vm_write32(set + 0, CELL_SAVEDATA_FILEOP_WRITE);
            vm_write32(set + 8, CELL_SAVEDATA_FILETYPE_NORMALFILE);
            vm_write32(set + 28, 0x700);
            vm_write32(set + 36, len);
            vm_write32(set + 40, len);
            vm_write32(set + 44, 0x800);
            g_file_step++;
        } else if (g_phase == 3) {
            assert(vm_read32(cb + 16) == 0x6666);
            if (g_file_step == 1) {
                vm_write32(cb, CELL_SAVEDATA_CBRESULT_OK_LAST);
                g_file_step++;
                return;
            }
            u32 len = (u32)strlen(g_payload_1) + 1u;
            strcpy((char*)vm_base + 0x700, "STATE");
            vm_write32(set + 0, CELL_SAVEDATA_FILEOP_READ);
            vm_write32(set + 8, CELL_SAVEDATA_FILETYPE_NORMALFILE);
            vm_write32(set + 28, 0x700);
            vm_write32(set + 36, len);
            vm_write32(set + 40, len);
            vm_write32(set + 44, 0x900);
            g_file_step++;
        }
    }
}

int main(void)
{
    /* Force headless deterministic selection (no native UI in unit test) */
    setenv("SAVEDATA_NATIVE_UI", "0", 1);

    char root[] = "/tmp/ps3recomp-savedata-list-XXXXXX";
    assert(mkdtemp(root));
    strcpy(s_save_root, root);

    /* Create an incomplete directory WITHOUT PARAM.SFO — must be ignored */
    char path[300];
    snprintf(path, sizeof(path), "%s/BLES00000_INFAMOUS_ORPHAN", root);
    assert(mkdir(path, 0700) == 0);

    vm_base = calloc(1, 0x200000);
    assert(vm_base);
    assert(cellSaveData_set_scratch_region(0x100000, 0x20000) == CELL_OK);

    /* CellSaveDataSetList at 0x100: sortType=MODIFIEDTIME(0), sortOrder=DESCENT(0), dirNamePrefix*=0x300 */
    strcpy((char*)vm_base + 0x300, "BLES00000_INFAMOUS");
    vm_write32(0x100 + 0, CELL_SAVEDATA_SORTTYPE_MODIFIEDTIME);
    vm_write32(0x100 + 4, CELL_SAVEDATA_SORTORDER_DESCENT);
    vm_write32(0x100 + 8, 0x300);

    /* CellSaveDataSetBuf at 0x200: dirListMax=16, fileListMax=8, bufSize=0x1000, buf*=0x10000 */
    vm_write32(0x200 + 0, 16);
    vm_write32(0x200 + 4, 8);
    vm_write32(0x200 + 32, 0x1000);
    vm_write32(0x200 + 36, 0x10000);

    g_ps3_guest_caller = guest_cb;
    g_savedata_post_load_fn = on_post_load;

    /* 1. Save slot 1 */
    g_phase = 0; g_file_step = 0;
    assert(cellSaveDataListSave2(0, (void*)0x100, (void*)0x200,
           (void*)0x800, (void*)0x900, (void*)0xA00, 0, (void*)0x1111) == CELL_OK);
    assert(g_file_step == 2);
    assert(g_post_load_calls == 0); /* post-load hook must NOT run on Save */

    /* Backdate slot 1 so slot 2 has a strictly newer mtime */
    struct utimbuf old_t = { 1700000000, 1700000000 };
    snprintf(path, sizeof(path), "%s/BLES00000_INFAMOUS_1/PARAM.SFO", root);
    assert(utime(path, &old_t) == 0);
    snprintf(path, sizeof(path), "%s/BLES00000_INFAMOUS_1", root);
    assert(utime(path, &old_t) == 0);

    /* 2. Save slot 2 */
    g_phase = 1; g_file_step = 0;
    assert(cellSaveDataListSave2(0, (void*)0x100, (void*)0x200,
           (void*)0x800, (void*)0x900, (void*)0xA00, 0, (void*)0x1111) == CELL_OK);
    assert(g_file_step == 2);
    assert(g_post_load_calls == 0);

    /* 3. ListAutoLoad: verify MODIFIEDTIME DESCENT + listParam */
    g_phase = 2;
    assert(cellSaveDataListAutoLoad(0, 0, (void*)0x100, (void*)0x200,
           (void*)0x800, (void*)0x900, (void*)0xA00, 0, (void*)0x1111) == CELL_OK);
    assert(strcmp(g_autoload_first, "BLES00000_INFAMOUS_2") == 0);
    assert(strcmp(g_autoload_first_lp, "LP2") == 0);
    assert(strcmp(g_autoload_second, "BLES00000_INFAMOUS_1") == 0);

    /* 4. ListLoad2: focusPosition=DIRNAME -> slot 1, multiline DETAIL round-trip, post-load hook */
    g_phase = 3; g_file_step = 0;
    assert(cellSaveDataListLoad2(0, (void*)0x100, (void*)0x200,
           (void*)0x800, (void*)0x900, (void*)0xA00, 0, (void*)0x3333) == CELL_OK);
    assert(g_file_step == 2);
    assert(strcmp(g_loaded_dir, "BLES00000_INFAMOUS_1") == 0);
    assert(strcmp(g_loaded_subtitle, "1. Genesis") == 0);
    assert(strcmp(g_loaded_detail, g_detail_multiline) == 0);
    assert(g_loaded_sizekb >= 1);
    assert(strcmp((char*)vm_base + 0x900, g_payload_1) == 0);
    assert(g_post_load_calls == 1);

    /* Cleanup */
    snprintf(path, sizeof(path), "%s/BLES00000_INFAMOUS_1/STATE", root); remove(path);
    snprintf(path, sizeof(path), "%s/BLES00000_INFAMOUS_1/PARAM.SFO", root); remove(path);
    snprintf(path, sizeof(path), "%s/BLES00000_INFAMOUS_1", root); assert(rmdir(path) == 0);
    snprintf(path, sizeof(path), "%s/BLES00000_INFAMOUS_2/STATE", root); remove(path);
    snprintf(path, sizeof(path), "%s/BLES00000_INFAMOUS_2/PARAM.SFO", root); remove(path);
    snprintf(path, sizeof(path), "%s/BLES00000_INFAMOUS_2", root); assert(rmdir(path) == 0);
    snprintf(path, sizeof(path), "%s/BLES00000_INFAMOUS_ORPHAN", root); assert(rmdir(path) == 0);
    assert(rmdir(root) == 0);
    free(vm_base);
    puts("ListSave2/ListLoad2/ListAutoLoad sort, PARAM.SFO escaping, userdata, focus & post-load checks passed");
    return 0;
}
