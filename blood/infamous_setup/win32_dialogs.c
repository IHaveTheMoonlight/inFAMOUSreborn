#define COBJMACROS
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <shobjidl.h>
#include <stdint.h>

static int utf8_to_wide(const char *s, wchar_t *out, int cap) {
    if (!s || !*s) {
        if (cap > 0) out[0] = 0;
        return 0;
    }
    int n = MultiByteToWideChar(CP_UTF8, 0, s, -1, out, cap);
    if (n <= 0 && cap > 0) out[0] = 0;
    return n;
}

static int pick_common(
    uint64_t hwnd_raw,
    const char *title_utf8,
    const char *filter_label_utf8,
    const char *filter_spec_utf8,
    int folders_only,
    uint8_t *out_buf,
    uint32_t out_cap
) {
    if (!out_buf || out_cap < 2) return 0;
    out_buf[0] = 0;

    HRESULT hr_com = CoInitializeEx(NULL, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);
    int did_init = SUCCEEDED(hr_com) ? 1 : 0;

    IFileOpenDialog *dlg = NULL;
    HRESULT hr = CoCreateInstance(
        &CLSID_FileOpenDialog,
        NULL,
        CLSCTX_INPROC_SERVER,
        &IID_IFileOpenDialog,
        (void **)&dlg
    );
    if (FAILED(hr) || !dlg) {
        if (did_init) CoUninitialize();
        return 0;
    }

    DWORD opts = 0;
    if (SUCCEEDED(IFileOpenDialog_GetOptions(dlg, &opts))) {
        opts |= FOS_FORCEFILESYSTEM | FOS_NOCHANGEDIR | FOS_PATHMUSTEXIST;
        if (folders_only) {
            opts |= FOS_PICKFOLDERS;
        } else {
            opts |= FOS_FILEMUSTEXIST;
        }
        IFileOpenDialog_SetOptions(dlg, opts);
    }

    wchar_t wtitle[256];
    if (title_utf8 && *title_utf8 && utf8_to_wide(title_utf8, wtitle, 256) > 0) {
        IFileOpenDialog_SetTitle(dlg, wtitle);
    }

    wchar_t wlabel[128];
    wchar_t wspec[128];
    if (!folders_only && filter_label_utf8 && *filter_label_utf8 && filter_spec_utf8 && *filter_spec_utf8) {
        if (utf8_to_wide(filter_label_utf8, wlabel, 128) > 0 &&
            utf8_to_wide(filter_spec_utf8, wspec, 128) > 0) {
            COMDLG_FILTERSPEC specs[2];
            specs[0].pszName = wlabel;
            specs[0].pszSpec = wspec;
            specs[1].pszName = L"All Files (*.*)";
            specs[1].pszSpec = L"*.*";
            IFileOpenDialog_SetFileTypes(dlg, 2, specs);
            IFileOpenDialog_SetFileTypeIndex(dlg, 1);
        }
    }

    int ok = 0;
    HWND hwnd = (HWND)(uintptr_t)hwnd_raw;
    hr = IFileOpenDialog_Show(dlg, hwnd);
    if (SUCCEEDED(hr)) {
        IShellItem *item = NULL;
        if (SUCCEEDED(IFileOpenDialog_GetResult(dlg, &item)) && item) {
            PWSTR wpath = NULL;
            if (SUCCEEDED(IShellItem_GetDisplayName(item, SIGDN_FILESYSPATH, &wpath)) && wpath) {
                int n = WideCharToMultiByte(CP_UTF8, 0, wpath, -1, (char *)out_buf, (int)out_cap, NULL, NULL);
                if (n > 1) ok = 1;
                CoTaskMemFree(wpath);
            }
            IShellItem_Release(item);
        }
    }

    IFileOpenDialog_Release(dlg);
    if (did_init) CoUninitialize();
    return ok;
}

int infamous_win32_pick_folder(uint64_t hwnd, const char *title, uint8_t *out_buf, uint32_t out_cap) {
    return pick_common(hwnd, title, NULL, NULL, 1, out_buf, out_cap);
}

int infamous_win32_pick_file(
    uint64_t hwnd,
    const char *title,
    const char *filter_label,
    const char *filter_spec,
    uint8_t *out_buf,
    uint32_t out_cap
) {
    return pick_common(hwnd, title, filter_label, filter_spec, 0, out_buf, out_cap);
}
