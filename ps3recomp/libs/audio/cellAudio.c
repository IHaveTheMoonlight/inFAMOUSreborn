/*
 * ps3recomp - cellAudio HLE implementation
 *
 * Real audio mixing and output. A background mixing thread reads audio data
 * from each active port's buffer in guest memory, mixes them, and outputs
 * to the host audio device.
 *
 * Backend selection:
 *   - Windows default: WASAPI (via mmdeviceapi)
 *   - Everywhere else / if PS3RECOMP_AUDIO_USE_SDL2 defined: SDL2 audio
 *
 * Define PS3RECOMP_AUDIO_USE_SDL2 to force SDL2 backend on Windows.
 */

#include "../../runtime/memory/vm.h"   /* vm_commit */
#include "cellAudio.h"
#include "ps3emu/blood_hybrid.h"
#include "../../runtime/ppu/ppu_memory.h"   /* vm_base, vm_read64, vm_write32 */
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <time.h>    /* v145 */
#if defined(__AVX2__) || defined(__SSE4_1__) || defined(__SSSE3__) || defined(__SSE2__)
  #include <immintrin.h>
#endif
#if defined(__aarch64__) && (defined(__ARM_NEON) || defined(__ARM_NEON__))
  #include <arm_neon.h>
  #define AUDIO_NEON 1
#else
  #define AUDIO_NEON 0
#endif

/* Event-queue push/lookup (runtime/syscalls/sys_event.c). Forward-declared
 * rather than including sys_event.h to avoid pulling PPU context/syscall
 * table types into the HLE audio module. */
extern int      sys_event_queue_push_by_id(uint32_t queue_id,
                                            uint64_t source, uint64_t data1,
                                            uint64_t data2,  uint64_t data3);
extern uint32_t sys_event_find_queue_by_key(uint64_t key);
extern uint32_t sys_event_queue_create_direct(uint64_t key, int32_t size);

/* ---------------------------------------------------------------------------
 * Backend selection
 * -----------------------------------------------------------------------*/

#if defined(PS3RECOMP_AUDIO_USE_SDL2)
  #define AUDIO_BACKEND_SDL2    1
  #define AUDIO_BACKEND_WASAPI  0
#elif defined(_WIN32)
  #define AUDIO_BACKEND_SDL2    0
  #define AUDIO_BACKEND_WASAPI  1
#else
  #define AUDIO_BACKEND_SDL2    1
  #define AUDIO_BACKEND_WASAPI  0
#endif

#if AUDIO_BACKEND_WASAPI
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #include <windows.h>
  #include <mmdeviceapi.h>
  #include <audioclient.h>
  #include <mmreg.h>          /* WAVEFORMATEXTENSIBLE (mix-format logging) */

  /* v247: older SDK headers lack these (values from audiosessiontypes.h). */
  #ifndef AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM
    #define AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM      0x80000000
  #endif
  #ifndef AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY
    #define AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY 0x08000000
  #endif
  #include <process.h>

  /* Define WASAPI COM GUIDs (avoids needing uuid.lib linkage for these) */
  #ifdef __cplusplus
    #define GUID_SECT
  #else
    #define GUID_SECT
  #endif
  #ifndef DEFINE_AUDIO_GUID
    #ifdef INITGUID
      #define DEFINE_AUDIO_GUID(name, l, w1, w2, b1, b2, b3, b4, b5, b6, b7, b8) \
              const GUID name = { l, w1, w2, { b1, b2, b3, b4, b5, b6, b7, b8 } }
    #else
      #define DEFINE_AUDIO_GUID(name, l, w1, w2, b1, b2, b3, b4, b5, b6, b7, b8) \
              const GUID name = { l, w1, w2, { b1, b2, b3, b4, b5, b6, b7, b8 } }
    #endif
  #endif
  DEFINE_AUDIO_GUID(ps3r_CLSID_MMDeviceEnumerator, 0xBCDE0395,0xE52F,0x467C,0x8E,0x3D,0xC4,0x57,0x92,0x91,0x69,0x2E);
  DEFINE_AUDIO_GUID(ps3r_IID_IMMDeviceEnumerator,  0xA95664D2,0x9614,0x4F35,0xA7,0x46,0xDE,0x8D,0xB6,0x36,0x17,0xE6);
  DEFINE_AUDIO_GUID(ps3r_IID_IAudioClient,         0x1CB9AD4C,0xDBFA,0x4c32,0xB1,0x78,0xC2,0xF5,0x68,0xA7,0x03,0xB2);
  DEFINE_AUDIO_GUID(ps3r_IID_IAudioRenderClient,   0xF294ACFC,0x3146,0x4483,0xA7,0xBF,0xAD,0xDC,0xA7,0xC2,0x60,0xE2);

  /* Map to the names used in the code */
  #define IID_IMMDeviceEnumerator  ps3r_IID_IMMDeviceEnumerator
  #define CLSID_MMDeviceEnumerator ps3r_CLSID_MMDeviceEnumerator
  #define IID_IAudioClient         ps3r_IID_IAudioClient
  #define IID_IAudioRenderClient   ps3r_IID_IAudioRenderClient
#endif

#if AUDIO_BACKEND_SDL2
  #include <SDL2/SDL.h>
#endif

/* Portable threading */
#ifdef _WIN32
  #include <windows.h>
  typedef HANDLE thread_t;
  typedef CRITICAL_SECTION mutex_t;
  #define mutex_init(m)    InitializeCriticalSection(m)
  #define mutex_destroy(m) DeleteCriticalSection(m)
  #define mutex_lock(m)    EnterCriticalSection(m)
  #define mutex_unlock(m)  LeaveCriticalSection(m)
#else
  #include <pthread.h>
  #include <unistd.h>
  #include <time.h>
  typedef pthread_t thread_t;
  typedef pthread_mutex_t mutex_t;
  #define mutex_init(m)    pthread_mutex_init(m, NULL)
  #define mutex_destroy(m) pthread_mutex_destroy(m)
  #define mutex_lock(m)    pthread_mutex_lock(m)
  #define mutex_unlock(m)  pthread_mutex_unlock(m)
#endif

/* ---------------------------------------------------------------------------
 * Internal state
 * -----------------------------------------------------------------------*/

/* Portable 64-byte alignment for Zen 2 cache-line alignment. */
#if defined(_MSC_VER)
  #define AUDIO_ALIGN64 __declspec(align(64))
#elif defined(__GNUC__) || defined(__clang__)
  #define AUDIO_ALIGN64 __attribute__((aligned(64)))
#else
  #define AUDIO_ALIGN64
#endif

#if defined(__GNUC__) || defined(__clang__)
  #define AUDIO_UNUSED __attribute__((unused))
  #define AUDIO_NOINLINE __attribute__((noinline))
  #define AUDIO_ALWAYS_INLINE inline __attribute__((always_inline))
#elif defined(_MSC_VER)
  #define AUDIO_UNUSED
  #define AUDIO_NOINLINE __declspec(noinline)
  #define AUDIO_ALWAYS_INLINE __forceinline
#else
  #define AUDIO_UNUSED
  #define AUDIO_NOINLINE
  #define AUDIO_ALWAYS_INLINE inline
#endif

/* Per-port audio buffer allocated on the host side.
 * In a full emulator these would be in guest VM memory; here we allocate
 * host buffers and expose their addresses through portAddr/readIndexAddr. */
#define AUDIO_PORT_BUF_MAX  (CELL_AUDIO_BLOCK_32 * CELL_AUDIO_BLOCK_SAMPLES * CELL_AUDIO_PORT_8CH)

/* 64-byte cache-line padded so each hot port slot owns its own line(s) when
 * the mixer thread walks s_ports under s_audio_mutex. */
typedef struct {
    int                  in_use;
    int                  running;
    CellAudioPortParam   param;
    float*               buffer;        /* host audio buffer (float samples) */
    u32                  buf_size;       /* buffer size in bytes */
    u64                  read_index;     /* current read position (block index) */
    u64                  write_index;    /* where the game is writing */
    /* For address reporting to guest */
    u64                  port_addr;      /* guest-visible buffer address */
    u64                  read_idx_addr;  /* guest-visible read index address */
    u8                   _pad_cacheline[40]; /* pad 88 -> 128 bytes (2 cache lines) */
} AudioPortSlot;

static int            s_audio_initialized = 0;
static AUDIO_ALIGN64 AudioPortSlot s_ports[CELL_AUDIO_PORT_MAX];

/* Event queue notification */
typedef struct {
    int  in_use;
    u64  key;
} AudioNotifySlot;
static AudioNotifySlot s_notify_queues[CELL_AUDIO_MAX_NOTIFY_EVENT_QUEUES];
static int             s_notify_count = 0;

/* Timestamp anchor for cellAudioGetPortTimestamp (microseconds, set at init) */
static u64            s_audio_start_us = 0;

/* Mixing thread */
#ifdef _WIN32
static unsigned long long g_audio_dropped;   /* frames the device had no room for */
#endif
static volatile int  s_mix_thread_running = 0;
static thread_t      s_mix_thread;
#ifndef _WIN32
/* Is s_mix_thread a thread that exists and has not been joined? The Win32
 * branch asks that of the HANDLE itself, which it nulls after closing;
 * pthread_t has no such value, so carry the flag. */
static int           s_mix_thread_live = 0;
#endif
static AUDIO_ALIGN64 mutex_t s_audio_mutex;

/* Output mix buffer (stereo, one block worth) */
static AUDIO_ALIGN64 float s_mix_buffer[CELL_AUDIO_BLOCK_SAMPLES * 2];

/* ---------------------------------------------------------------------------
 * Host audio output backend
 * -----------------------------------------------------------------------*/

#if AUDIO_BACKEND_SDL2

static SDL_AudioDeviceID s_sdl_audio_dev = 0;

static int audio_backend_init(void)
{
    if (SDL_WasInit(SDL_INIT_AUDIO) == 0) {
        if (SDL_InitSubSystem(SDL_INIT_AUDIO) < 0) {
            printf("[cellAudio] SDL audio init failed: %s\n", SDL_GetError());
            return -1;
        }
    }

    SDL_AudioSpec want, have;
    memset(&want, 0, sizeof(want));
    want.freq     = CELL_AUDIO_SAMPLE_RATE;
    want.format   = AUDIO_F32SYS;
    want.channels = 2;
    want.samples  = CELL_AUDIO_BLOCK_SAMPLES;
    want.callback = NULL; /* We'll use SDL_QueueAudio */

    s_sdl_audio_dev = SDL_OpenAudioDevice(NULL, 0, &want, &have, 0);
    if (s_sdl_audio_dev == 0) {
        printf("[cellAudio] SDL_OpenAudioDevice failed: %s\n", SDL_GetError());
        return -1;
    }

    SDL_PauseAudioDevice(s_sdl_audio_dev, 0); /* Start playback */
    return 0;
}

static void audio_backend_shutdown(void)
{
    if (s_sdl_audio_dev) {
        SDL_CloseAudioDevice(s_sdl_audio_dev);
        s_sdl_audio_dev = 0;
    }
}

static int audio_backend_query(int* out_room, int* out_queued)
{
    if (!s_sdl_audio_dev) {
        if (out_room)   *out_room   = -1;
        if (out_queued) *out_queued = -1;
        return -1;
    }
    int q = (int)(SDL_GetQueuedAudioSize(s_sdl_audio_dev) / (2 * sizeof(float)));
    if (out_queued) *out_queued = q;
    if (out_room)   *out_room   = q < CELL_AUDIO_BLOCK_SAMPLES * 4 ? CELL_AUDIO_BLOCK_SAMPLES : 0;
    return 0;
}

static u32 audio_backend_submit_direct(const float* stereo_samples, u32 num_samples, int avail_frames)
{
    (void)avail_frames;
    if (!s_sdl_audio_dev || num_samples == 0) return 0;
    if (SDL_QueueAudio(s_sdl_audio_dev, stereo_samples,
                       num_samples * 2 * sizeof(float)) != 0)
        return 0;
    return num_samples;
}

static void audio_backend_submit(const float* stereo_samples, u32 num_samples)
{
    (void)audio_backend_submit_direct(stereo_samples, num_samples, (int)num_samples);
}

/* SDL queues without bound: keep about four blocks ahead of the device. */
static u32 audio_backend_queued_samples(void)
{
    int q = -1;
    (void)audio_backend_query(NULL, &q);
    return q > 0 ? (u32)q : 0u;
}

static int audio_backend_queued(void)
{
    int q = -1;
    (void)audio_backend_query(NULL, &q);
    return q;
}

#endif /* AUDIO_BACKEND_SDL2 */

#if AUDIO_BACKEND_WASAPI

static IAudioClient*        s_wasapi_client = NULL;
static IAudioRenderClient*  s_wasapi_render = NULL;
static HANDLE               s_wasapi_event  = NULL;
static UINT32               s_wasapi_buf_frames = 0;

/* v247 no-audio fix.
 *
 * Before: the stream was opened shared-mode as 48 kHz stereo float WITHOUT
 * AUTOCONVERTPCM, so Initialize() returned AUDCLNT_E_UNSUPPORTED_FORMAT
 * (0x88890008) whenever the Windows mix format was anything else (44.1 / 96 /
 * 192 kHz, 5.1 / 7.1), cellAudioInit "continued silently" and the game had no
 * sound at all. Users fixed it by setting the speaker to 24 bit / 48000 Hz.
 * Now the audio engine converts (AUTOCONVERTPCM | SRC_DEFAULT_QUALITY); with
 * those flags GetBufferSize/GetCurrentPadding stay in OUR frames, so the
 * feeder code below is unchanged.
 *
 * Device loss (AUDCLNT_E_DEVICE_INVALIDATED: default device changed, headset
 * plugged, sleep): every backend call (submit/room/queued/wait) runs on the
 * mixer thread, so audio_backend_room() reopens the default device there,
 * at most once every 2 s. cellAudioQuit stops that thread before
 * audio_backend_shutdown(), so the two never race. */
static volatile LONG s_wasapi_lost = 0;
static DWORD         s_wasapi_last_reinit = 0;
static int           s_wasapi_reinit_tries = 0;
static int           s_wasapi_quiet = 0;   /* mute init logs on repeated retries */

#define WASAPI_LOG(...) do { if (!s_wasapi_quiet) fprintf(stderr, __VA_ARGS__); } while (0)

static void wasapi_note_hr(HRESULT hr)
{
    if (hr == AUDCLNT_E_DEVICE_INVALIDATED || hr == AUDCLNT_E_SERVICE_NOT_RUNNING) {
        if (InterlockedExchange(&s_wasapi_lost, 1) == 0)
            fprintf(stderr, "[cellAudio] audio device lost (0x%08lX) -- reopening the default device\n",
                    (unsigned long)hr);
    }
}

/* Fresh IAudioClient on the current default render endpoint. */
static HRESULT wasapi_activate_default(IAudioClient** out)
{
    *out = NULL;
    IMMDeviceEnumerator* enumerator = NULL;
    HRESULT hr = CoCreateInstance(&CLSID_MMDeviceEnumerator, NULL, CLSCTX_ALL,
                                  &IID_IMMDeviceEnumerator, (void**)&enumerator);
    if (FAILED(hr)) {
        WASAPI_LOG("[cellAudio] Failed to create device enumerator: 0x%08lX\n", (unsigned long)hr);
        return hr;
    }

    IMMDevice* device = NULL;
    hr = enumerator->lpVtbl->GetDefaultAudioEndpoint(enumerator, eRender, eConsole, &device);
    enumerator->lpVtbl->Release(enumerator);
    if (FAILED(hr)) {
        WASAPI_LOG("[cellAudio] Failed to get default audio endpoint: 0x%08lX%s\n", (unsigned long)hr,
                   hr == (HRESULT)0x80070490 ? " (no playback device)" : "");
        return hr;
    }

    hr = device->lpVtbl->Activate(device, &IID_IAudioClient, CLSCTX_ALL, NULL, (void**)out);
    device->lpVtbl->Release(device);
    if (FAILED(hr)) {
        WASAPI_LOG("[cellAudio] Failed to activate audio client: 0x%08lX\n", (unsigned long)hr);
        *out = NULL;
    }
    return hr;
}

static void wasapi_log_mix_format(IAudioClient* c)
{
    WAVEFORMATEX* mix = NULL;
    if (FAILED(c->lpVtbl->GetMixFormat(c, &mix)) || !mix) return;
    unsigned valid = mix->wBitsPerSample;
    unsigned long mask = 0;
    const char* kind = mix->wFormatTag == WAVE_FORMAT_IEEE_FLOAT ? "float"
                     : mix->wFormatTag == WAVE_FORMAT_PCM        ? "pcm" : "?";
    if (mix->wFormatTag == WAVE_FORMAT_EXTENSIBLE && mix->cbSize >= 22) {
        const WAVEFORMATEXTENSIBLE* x = (const WAVEFORMATEXTENSIBLE*)mix;
        valid = x->Samples.wValidBitsPerSample;
        mask  = (unsigned long)x->dwChannelMask;
        kind  = x->SubFormat.Data1 == WAVE_FORMAT_IEEE_FLOAT ? "ext-float"
              : x->SubFormat.Data1 == WAVE_FORMAT_PCM        ? "ext-pcm" : "ext-?";
    }
    WASAPI_LOG("[cellAudio] device mix format: %lu Hz, %u ch (mask 0x%lX), %u-bit (%u valid) %s\n",
               (unsigned long)mix->nSamplesPerSec, (unsigned)mix->nChannels, mask,
               (unsigned)mix->wBitsPerSample, valid, kind);
    CoTaskMemFree(mix);
}

static int audio_backend_init(void)
{
    HRESULT hr;

    hr = CoInitializeEx(NULL, COINIT_MULTITHREADED);
    if (FAILED(hr) && hr != RPC_E_CHANGED_MODE) {
        WASAPI_LOG("[cellAudio] CoInitializeEx failed: 0x%08lX\n", (unsigned long)hr);
        return -1;
    }

    if (FAILED(wasapi_activate_default(&s_wasapi_client)))
        return -1;
    wasapi_log_mix_format(s_wasapi_client);

    WAVEFORMATEX wfx;
    wfx.wFormatTag      = WAVE_FORMAT_IEEE_FLOAT;
    wfx.nChannels       = 2;
    wfx.nSamplesPerSec  = CELL_AUDIO_SAMPLE_RATE;
    wfx.wBitsPerSample  = 32;
    wfx.nBlockAlign     = wfx.nChannels * (wfx.wBitsPerSample / 8);
    wfx.nAvgBytesPerSec = wfx.nSamplesPerSec * wfx.nBlockAlign;
    wfx.cbSize          = 0;

    /* 60 ms. The device reads its buffer in period-sized chunks (~10 ms); with
     * only 20 ms of room the clock-paced feeder below had to drop blocks. */
    REFERENCE_TIME buf_duration = 600000; /* 60ms in 100ns units */
    s_wasapi_event = CreateEventW(NULL, FALSE, FALSE, NULL);

    /* Most to least preferred. The no-convert entries keep the old behaviour
     * for a system that rejects the convert flags (works at a 48 kHz mix). A
     * failed Initialize leaves the client unusable, so each retry gets a fresh
     * one from wasapi_activate_default(). */
    #define WASAPI_CONV_FLAGS (AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY)
    static const DWORD k_flags[4] = {
        AUDCLNT_STREAMFLAGS_EVENTCALLBACK | WASAPI_CONV_FLAGS,
        WASAPI_CONV_FLAGS,
        AUDCLNT_STREAMFLAGS_EVENTCALLBACK,
        0
    };
    DWORD used = 0;
    hr = E_FAIL;
    for (int i = 0; i < 4; i++) {
        if (i > 0) {
            if (s_wasapi_client) { s_wasapi_client->lpVtbl->Release(s_wasapi_client); s_wasapi_client = NULL; }
            if (FAILED(wasapi_activate_default(&s_wasapi_client))) { hr = E_FAIL; break; }
        }
        used = k_flags[i];
        if (!s_wasapi_event) used &= ~(DWORD)AUDCLNT_STREAMFLAGS_EVENTCALLBACK;
        hr = s_wasapi_client->lpVtbl->Initialize(s_wasapi_client, AUDCLNT_SHAREMODE_SHARED,
                                                 used, buf_duration, 0, &wfx, NULL);
        if (SUCCEEDED(hr)) break;
        WASAPI_LOG("[cellAudio] WASAPI Initialize(flags 0x%08lX) failed: 0x%08lX%s\n",
                   (unsigned long)used, (unsigned long)hr,
                   hr == AUDCLNT_E_UNSUPPORTED_FORMAT ? " (unsupported format)" : "");
    }

    if (FAILED(hr) || !s_wasapi_client) {
        WASAPI_LOG("[cellAudio] WASAPI Initialize failed: 0x%08lX -- NO AUDIO. Workaround: set the Windows "
                   "speaker Default Format to 24 bit, 48000 Hz\n", (unsigned long)hr);
        if (s_wasapi_client) { s_wasapi_client->lpVtbl->Release(s_wasapi_client); s_wasapi_client = NULL; }
        if (s_wasapi_event)  { CloseHandle(s_wasapi_event); s_wasapi_event = NULL; }
        return -1;
    }

    if (used & AUDCLNT_STREAMFLAGS_EVENTCALLBACK) {
        s_wasapi_client->lpVtbl->SetEventHandle(s_wasapi_client, s_wasapi_event);
    } else if (s_wasapi_event) {
        CloseHandle(s_wasapi_event);
        s_wasapi_event = NULL;
    }

    s_wasapi_client->lpVtbl->GetBufferSize(s_wasapi_client, &s_wasapi_buf_frames);

    hr = s_wasapi_client->lpVtbl->GetService(
        s_wasapi_client, &IID_IAudioRenderClient, (void**)&s_wasapi_render);
    if (FAILED(hr)) {
        WASAPI_LOG("[cellAudio] Failed to get render client: 0x%08lX\n", (unsigned long)hr);
        s_wasapi_client->lpVtbl->Release(s_wasapi_client);
        s_wasapi_client = NULL;
        if (s_wasapi_event) { CloseHandle(s_wasapi_event); s_wasapi_event = NULL; }
        return -1;
    }

    s_wasapi_client->lpVtbl->Start(s_wasapi_client);
    WASAPI_LOG("[cellAudio] WASAPI open: %u Hz stereo f32, shared, %s, %s, buffer %u frames\n",
               (unsigned)CELL_AUDIO_SAMPLE_RATE,
               (used & AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM) ? "autoconvert" : "no-convert",
               (used & AUDCLNT_STREAMFLAGS_EVENTCALLBACK) ? "event" : "polled",
               (unsigned)s_wasapi_buf_frames);
    return 0;
}

static void audio_backend_shutdown(void)
{
    if (s_wasapi_client) {
        s_wasapi_client->lpVtbl->Stop(s_wasapi_client);
    }
    if (s_wasapi_render) {
        s_wasapi_render->lpVtbl->Release(s_wasapi_render);
        s_wasapi_render = NULL;
    }
    if (s_wasapi_client) {
        s_wasapi_client->lpVtbl->Release(s_wasapi_client);
        s_wasapi_client = NULL;
    }
    if (s_wasapi_event) {
        CloseHandle(s_wasapi_event);
        s_wasapi_event = NULL;
    }
    s_wasapi_buf_frames = 0;
}

/* Mixer thread only. Reopen the default device after a loss, rate-limited
 * to one attempt every 2 s; logs are muted after the third failed attempt. */
static void wasapi_maybe_recover(void)
{
    if (!s_wasapi_lost) return;
    const DWORD now = GetTickCount();
    if (s_wasapi_reinit_tries > 0 && (DWORD)(now - s_wasapi_last_reinit) < 2000) return;
    s_wasapi_last_reinit = now;
    s_wasapi_reinit_tries++;

    audio_backend_shutdown();
    s_wasapi_quiet = s_wasapi_reinit_tries > 3;
    const int ok = audio_backend_init() == 0;
    s_wasapi_quiet = 0;

    if (ok) {
        fprintf(stderr, "[cellAudio] audio device reopened (attempt %d)\n", s_wasapi_reinit_tries);
        s_wasapi_reinit_tries = 0;
        InterlockedExchange(&s_wasapi_lost, 0);
    } else if (s_wasapi_reinit_tries <= 3) {
        fprintf(stderr, "[cellAudio] reopen attempt %d failed -- retrying every 2 s\n", s_wasapi_reinit_tries);
    }
}

static u32 audio_backend_submit_direct(const float* stereo_samples, u32 num_samples, int avail_frames)
{
    if (!s_wasapi_render || !s_wasapi_client || avail_frames <= 0 || num_samples == 0) return 0;

    UINT32 available = (UINT32)avail_frames;
    if (num_samples > available) {
        g_audio_dropped += num_samples - available;
        num_samples = available;
    }
    if (num_samples == 0) return 0;

    BYTE* buf = NULL;
    HRESULT hr = s_wasapi_render->lpVtbl->GetBuffer(s_wasapi_render, num_samples, &buf);
    if (SUCCEEDED(hr) && buf) {
        /* v219 AUDIO_MUTE=1 (unattended bench): same copy + timing, device told the buffer is silent. */
        static int s_mute = -1;
        if (__builtin_expect(s_mute < 0, 0)) { const char* e = getenv("AUDIO_MUTE"); s_mute = (e && *e == '1') ? 1 : 0; }
        memcpy(buf, stereo_samples, num_samples * 2 * sizeof(float));
        hr = s_wasapi_render->lpVtbl->ReleaseBuffer(s_wasapi_render, num_samples, s_mute ? AUDCLNT_BUFFERFLAGS_SILENT : 0);
        if (FAILED(hr)) { wasapi_note_hr(hr); return 0; }
        return num_samples;
    } else if (FAILED(hr)) {
        wasapi_note_hr(hr);
    }
    return 0;
}

static int audio_backend_query(int* out_room, int* out_queued)
{
    wasapi_maybe_recover();
    if (!s_wasapi_client) {
        if (out_room)   *out_room   = -1;
        if (out_queued) *out_queued = -1;
        return -1;
    }
    UINT32 padding = 0;
    const HRESULT hr = s_wasapi_client->lpVtbl->GetCurrentPadding(s_wasapi_client, &padding);
    if (FAILED(hr)) {
        /* Device gone (AUDCLNT_E_DEVICE_INVALIDATED on a default-device
         * change, sleep, ...): pace on the clock rather than spin; the next
         * call reopens the device (wasapi_maybe_recover). */
        wasapi_note_hr(hr);
        static int _n = 0; if ((_n < 4 && _n++ < 4))
            fprintf(stderr, "[cellAudio] GetCurrentPadding failed 0x%08lX -- clock pacing%c", (unsigned long)hr, 10);
        if (out_room)   *out_room   = -1;
        if (out_queued) *out_queued = -1;
        return -1;
    }
    if (out_queued) *out_queued = (int)padding;
    if (out_room)   *out_room   = padding < s_wasapi_buf_frames ? (int)(s_wasapi_buf_frames - padding) : 0;
    return 0;
}

static void audio_backend_submit(const float* stereo_samples, u32 num_samples)
{
    int room = -1;
    if (audio_backend_query(&room, NULL) < 0 || room <= 0) return;
    (void)audio_backend_submit_direct(stereo_samples, num_samples, room);
}

/* Frames the device can take right now; -1 with no device open. */
static int audio_backend_room(void)
{
    int room = -1;
    (void)audio_backend_query(&room, NULL);
    return room;
}

/* Block until the device has consumed some of its buffer. */
static void audio_backend_wait(void)
{
    if (s_wasapi_event) WaitForSingleObject(s_wasapi_event, 10);
    else Sleep(1);
}

/* Frames queued in the device and not yet played; -1 with no device. */
static int audio_backend_queued(void)
{
    int q = -1;
    (void)audio_backend_query(NULL, &q);
    return q;
}


#endif /* AUDIO_BACKEND_WASAPI */

/* ---------------------------------------------------------------------------
 * Mixing
 * -----------------------------------------------------------------------*/

/* Guest PCM is BIG-ENDIAN float32; the port buffer is a raw vm_base view, so
 * every sample must be byte-swapped before use. Reading it as a host float
 * turned the whole mix into denormal noise -- silence after clipping (LBP
 * had a verified end-to-end pipeline with no audible output). */
static inline float ld_be_f32(const float* p)
{
    u32 v;
    memcpy(&v, p, 4);
#if defined(__GNUC__) || defined(__clang__)
    v = __builtin_bswap32(v);
#else
    v = (v >> 24) | ((v >> 8) & 0xFF00u) | ((v << 8) & 0xFF0000u) | (v << 24);
#endif
    float f;
    memcpy(&f, &v, 4);
    return f;
}

/* Portable cross-vendor SIMD helpers (AVX2 / SSE4.1 / scalar).
 * Keep exact IEEE-754 operation order (matching -ffp-contract=off). */
#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
  #define AUDIO_BE_NEG_ZERO_U32 0x80000000u
#else
  #define AUDIO_BE_NEG_ZERO_U32 0x00000080u
#endif

#if AUDIO_NEON
static inline float32x4_t audio_neon_ld_be_f32x4(const float* p)
{
    uint8x16_t raw = vld1q_u8((const uint8_t*)(const void*)p);
    return vreinterpretq_f32_u32(vreinterpretq_u32_u8(vrev32q_u8(raw)));
}
static inline void audio_neon_st_fill_u32x4(void* p, uint32x4_t v)
{
    vst1q_u32((uint32_t*)(void*)p, v);
}
#endif

#if defined(__SSE2__) && !defined(__SSSE3__)
/* SSE2-only fallback: byte-swap four BE floats (two 16-bit word swaps plus
 * swap of each 16-bit word's bytes). */
static inline __m128 audio_sse2_ld_be_f32x4(const float* p)
{
    __m128i raw = _mm_loadu_si128((const __m128i*)(const void*)p);
    raw = _mm_or_si128(_mm_slli_epi16(raw, 8), _mm_srli_epi16(raw, 8));
    raw = _mm_shufflelo_epi16(raw, (short)_MM_SHUFFLE(2,3,0,1));
    raw = _mm_shufflehi_epi16(raw, (short)_MM_SHUFFLE(2,3,0,1));
    return _mm_castsi128_ps(raw);
}
#endif

static AUDIO_UNUSED void audio_mix_port_be_f32_fast(const float* src, u32 nch, float level,
                                                    float* dst, u32 nsamples)
{
#if defined(__AVX2__)
    if (nch == 8 && (nsamples & 3u) == 0) {
        const __m256i shuf = _mm256_setr_epi8(
            3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12,
            3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12);
        const __m256 v_lvl = _mm256_set1_ps(level);
        const __m256 v_c   = _mm256_set1_ps(0.707f);
        const __m256 v_hf  = _mm256_set1_ps(0.5f);
        const __m256 v_sd  = _mm256_set1_ps(0.3f);
        for (u32 s = 0; s < nsamples; s += 4) {
            const float* p = src + s * 8u;
            __m256 f0 = _mm256_mul_ps(_mm256_castsi256_ps(_mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i*)(p +  0)), shuf)), v_lvl);
            __m256 f1 = _mm256_mul_ps(_mm256_castsi256_ps(_mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i*)(p +  8)), shuf)), v_lvl);
            __m256 f2 = _mm256_mul_ps(_mm256_castsi256_ps(_mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i*)(p + 16)), shuf)), v_lvl);
            __m256 f3 = _mm256_mul_ps(_mm256_castsi256_ps(_mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i*)(p + 24)), shuf)), v_lvl);
            /* Group (frame0, frame2) and (frame1, frame3) so unpack_pd yields [0,1,2,3]. */
            __m256 lo02 = _mm256_permute2f128_ps(f0, f2, 0x20);
            __m256 hi02 = _mm256_permute2f128_ps(f0, f2, 0x31);
            __m256 lo13 = _mm256_permute2f128_ps(f1, f3, 0x20);
            __m256 hi13 = _mm256_permute2f128_ps(f1, f3, 0x31);
            __m256 lr   = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(lo02), _mm256_castps_pd(lo13)));
            __m256 cc   = _mm256_mul_ps(_mm256_shuffle_ps(lo02, lo13, _MM_SHUFFLE(2,2,2,2)), v_c);
            __m256 lfe  = _mm256_mul_ps(_mm256_shuffle_ps(lo02, lo13, _MM_SHUFFLE(3,3,3,3)), v_hf);
            __m256 rl   = _mm256_mul_ps(_mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(hi02), _mm256_castps_pd(hi13))), v_hf);
            __m256 sl   = _mm256_mul_ps(_mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(hi02), _mm256_castps_pd(hi13))), v_sd);
            __m256 sum  = _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(cc, lfe), rl), sl);
            _mm256_storeu_ps(dst + s * 2u, _mm256_add_ps(lr, sum));
        }
        return;
    }
    if (nch == 2 && (nsamples & 3u) == 0) {
        const __m256i shuf = _mm256_setr_epi8(
            3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12,
            3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12);
        const __m256 v_lvl = _mm256_set1_ps(level);
        const u32 nfloats = nsamples * 2u;
        u32 i = 0;
        for (; i + 16 <= nfloats; i += 16) {
            __m256 v0 = _mm256_castsi256_ps(_mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i*)(src + i)), shuf));
            __m256 v1 = _mm256_castsi256_ps(_mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i*)(src + i + 8)), shuf));
            _mm256_storeu_ps(dst + i,     _mm256_mul_ps(v0, v_lvl));
            _mm256_storeu_ps(dst + i + 8, _mm256_mul_ps(v1, v_lvl));
        }
        for (; i + 8 <= nfloats; i += 8) {
            __m256 v = _mm256_castsi256_ps(_mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i*)(src + i)), shuf));
            _mm256_storeu_ps(dst + i, _mm256_mul_ps(v, v_lvl));
        }
        return;
    }
    if (nch <= 1 && (nsamples & 3u) == 0) {
        const __m256i shuf = _mm256_setr_epi8(
            3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12,
            3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12);
        const __m128i shuf4 = _mm_setr_epi8(3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12);
        const __m256 v_lvl = _mm256_set1_ps(level);
        const __m128 v_lvl4 = _mm_set1_ps(level);
        u32 s = 0;
        for (; s + 8 <= nsamples; s += 8) {
            __m256 v = _mm256_mul_ps(
                _mm256_castsi256_ps(_mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i*)(src + s)), shuf)),
                v_lvl);
            __m256 lo = _mm256_unpacklo_ps(v, v);
            __m256 hi = _mm256_unpackhi_ps(v, v);
            _mm256_storeu_ps(dst + s * 2u + 0, _mm256_permute2f128_ps(lo, hi, 0x20));
            _mm256_storeu_ps(dst + s * 2u + 8, _mm256_permute2f128_ps(lo, hi, 0x31));
        }
        for (; s < nsamples; s += 4) {
            __m128 v = _mm_mul_ps(_mm_castsi128_ps(_mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(src + s)), shuf4)), v_lvl4);
            _mm_storeu_ps(dst + s * 2u + 0, _mm_unpacklo_ps(v, v));
            _mm_storeu_ps(dst + s * 2u + 4, _mm_unpackhi_ps(v, v));
        }
        return;
    }
#elif defined(__SSSE3__)
    if (nch == 8 && (nsamples & 1u) == 0) {
        const __m128i shuf = _mm_setr_epi8(3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12);
        const __m128 v_lvl = _mm_set1_ps(level);
        const __m128 v_c   = _mm_set1_ps(0.707f);
        const __m128 v_hf  = _mm_set1_ps(0.5f);
        const __m128 v_sd  = _mm_set1_ps(0.3f);
        for (u32 s = 0; s < nsamples; s += 2) {
            const float* p = src + s * 8u;
            __m128 lo0 = _mm_mul_ps(_mm_castsi128_ps(_mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(p +  0)), shuf)), v_lvl);
            __m128 hi0 = _mm_mul_ps(_mm_castsi128_ps(_mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(p +  4)), shuf)), v_lvl);
            __m128 lo1 = _mm_mul_ps(_mm_castsi128_ps(_mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(p +  8)), shuf)), v_lvl);
            __m128 hi1 = _mm_mul_ps(_mm_castsi128_ps(_mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(p + 12)), shuf)), v_lvl);
            __m128 lr  = _mm_movelh_ps(lo0, lo1);
            __m128 cc  = _mm_mul_ps(_mm_shuffle_ps(lo0, lo1, _MM_SHUFFLE(2,2,2,2)), v_c);
            __m128 lfe = _mm_mul_ps(_mm_shuffle_ps(lo0, lo1, _MM_SHUFFLE(3,3,3,3)), v_hf);
            __m128 rl  = _mm_mul_ps(_mm_movelh_ps(hi0, hi1), v_hf);
            __m128 sl  = _mm_mul_ps(_mm_movehl_ps(hi1, hi0), v_sd);
            __m128 sum = _mm_add_ps(_mm_add_ps(_mm_add_ps(cc, lfe), rl), sl);
            _mm_storeu_ps(dst + s * 2u, _mm_add_ps(lr, sum));
        }
        return;
    }
    if (nch == 2 && (nsamples & 1u) == 0) {
        const __m128i shuf = _mm_setr_epi8(3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12);
        const __m128 v_lvl = _mm_set1_ps(level);
        const u32 nfloats = nsamples * 2u;
        u32 i = 0;
        for (; i + 8 <= nfloats; i += 8) {
            __m128 v0 = _mm_castsi128_ps(_mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(src + i)), shuf));
            __m128 v1 = _mm_castsi128_ps(_mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(src + i + 4)), shuf));
            _mm_storeu_ps(dst + i,     _mm_mul_ps(v0, v_lvl));
            _mm_storeu_ps(dst + i + 4, _mm_mul_ps(v1, v_lvl));
        }
        for (; i + 4 <= nfloats; i += 4) {
            __m128 v = _mm_castsi128_ps(_mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(src + i)), shuf));
            _mm_storeu_ps(dst + i, _mm_mul_ps(v, v_lvl));
        }
        return;
    }
#elif defined(__SSE2__)
    if (nch == 8 && (nsamples & 1u) == 0) {
        const __m128 v_lvl = _mm_set1_ps(level);
        const __m128 v_c   = _mm_set1_ps(0.707f);
        const __m128 v_hf  = _mm_set1_ps(0.5f);
        const __m128 v_sd  = _mm_set1_ps(0.3f);
        for (u32 s = 0; s < nsamples; s += 2) {
            const float* p = src + s * 8u;
            __m128 lo0 = _mm_mul_ps(audio_sse2_ld_be_f32x4(p +  0), v_lvl);
            __m128 hi0 = _mm_mul_ps(audio_sse2_ld_be_f32x4(p +  4), v_lvl);
            __m128 lo1 = _mm_mul_ps(audio_sse2_ld_be_f32x4(p +  8), v_lvl);
            __m128 hi1 = _mm_mul_ps(audio_sse2_ld_be_f32x4(p + 12), v_lvl);
            __m128 lr  = _mm_movelh_ps(lo0, lo1);
            __m128 cc  = _mm_mul_ps(_mm_shuffle_ps(lo0, lo1, _MM_SHUFFLE(2,2,2,2)), v_c);
            __m128 lfe = _mm_mul_ps(_mm_shuffle_ps(lo0, lo1, _MM_SHUFFLE(3,3,3,3)), v_hf);
            __m128 rl  = _mm_mul_ps(_mm_movelh_ps(hi0, hi1), v_hf);
            __m128 sl  = _mm_mul_ps(_mm_movehl_ps(hi1, hi0), v_sd);
            __m128 sum = _mm_add_ps(_mm_add_ps(_mm_add_ps(cc, lfe), rl), sl);
            _mm_storeu_ps(dst + s * 2u, _mm_add_ps(lr, sum));
        }
        return;
    }
    if (nch == 2 && (nsamples & 1u) == 0) {
        const __m128 v_lvl = _mm_set1_ps(level);
        const u32 nfloats = nsamples * 2u;
        for (u32 i = 0; i < nfloats; i += 4) {
            __m128 v = _mm_mul_ps(audio_sse2_ld_be_f32x4(src + i), v_lvl);
            _mm_storeu_ps(dst + i, v);
        }
        return;
    }
    if (nch <= 1 && (nsamples & 3u) == 0) {
        const __m128 v_lvl = _mm_set1_ps(level);
        for (u32 s = 0; s < nsamples; s += 4) {
            __m128 v = _mm_mul_ps(audio_sse2_ld_be_f32x4(src + s), v_lvl);
            _mm_storeu_ps(dst + s * 2u + 0, _mm_unpacklo_ps(v, v));
            _mm_storeu_ps(dst + s * 2u + 4, _mm_unpackhi_ps(v, v));
        }
        return;
    }
#elif AUDIO_NEON
    if (nch == 8 && (nsamples & 1u) == 0) {
        const float32x4_t v_lvl = vdupq_n_f32(level);
        const float32x4_t v_hf  = vdupq_n_f32(0.5f);
        const float32x4_t v_sd  = vdupq_n_f32(0.3f);
        float32x4_t v_clw = vdupq_n_f32(0.5f);
        v_clw = vsetq_lane_f32(0.707f, v_clw, 0);
        v_clw = vsetq_lane_f32(0.707f, v_clw, 2);
        for (u32 s = 0; s < nsamples; s += 2) {
            const float* p = src + s * 8u;
            const float32x4_t a = vmulq_f32(audio_neon_ld_be_f32x4(p +  0), v_lvl);
            const float32x4_t b = vmulq_f32(audio_neon_ld_be_f32x4(p +  4), v_lvl);
            const float32x4_t c = vmulq_f32(audio_neon_ld_be_f32x4(p +  8), v_lvl);
            const float32x4_t d = vmulq_f32(audio_neon_ld_be_f32x4(p + 12), v_lvl);
            const float32x4_t lr  = vcombine_f32(vget_low_f32(a), vget_low_f32(c));
            const float32x4_t cl  = vmulq_f32(vcombine_f32(vget_high_f32(a), vget_high_f32(c)), v_clw);
            const float32x4_t clp = vpaddq_f32(cl, cl);
            const float32x4_t clh = vzip1q_f32(clp, clp);
            const float32x4_t rl  = vmulq_f32(vcombine_f32(vget_low_f32(b), vget_low_f32(d)), v_hf);
            const float32x4_t sl  = vmulq_f32(vcombine_f32(vget_high_f32(b), vget_high_f32(d)), v_sd);
            const float32x4_t sum = vaddq_f32(vaddq_f32(clh, rl), sl);
            vst1q_f32(dst + s * 2u, vaddq_f32(lr, sum));
        }
        return;
    }
    if (nch == 2 && (nsamples & 1u) == 0) {
        const float32x4_t v_lvl = vdupq_n_f32(level);
        u32 s = 0;
        for (; s + 4 <= nsamples; s += 4) {
            const float32x4_t v0 = vmulq_f32(audio_neon_ld_be_f32x4(src + s * 2u), v_lvl);
            const float32x4_t v1 = vmulq_f32(audio_neon_ld_be_f32x4(src + s * 2u + 4), v_lvl);
            vst1q_f32(dst + s * 2u,     v0);
            vst1q_f32(dst + s * 2u + 4, v1);
        }
        for (; s < nsamples; s += 2) {
            const float32x4_t v = vmulq_f32(audio_neon_ld_be_f32x4(src + s * 2u), v_lvl);
            vst1q_f32(dst + s * 2u, v);
        }
        return;
    }
    if (nch <= 1 && (nsamples & 3u) == 0) {
        const float32x4_t v_lvl = vdupq_n_f32(level);
        u32 s = 0;
        for (; s + 8 <= nsamples; s += 8) {
            const float32x4_t v0 = vmulq_f32(audio_neon_ld_be_f32x4(src + s), v_lvl);
            const float32x4_t v1 = vmulq_f32(audio_neon_ld_be_f32x4(src + s + 4), v_lvl);
            vst1q_f32(dst + s * 2u + 0, vzip1q_f32(v0, v0));
            vst1q_f32(dst + s * 2u + 4, vzip2q_f32(v0, v0));
            vst1q_f32(dst + s * 2u + 8, vzip1q_f32(v1, v1));
            vst1q_f32(dst + s * 2u + 12, vzip2q_f32(v1, v1));
        }
        for (; s < nsamples; s += 4) {
            const float32x4_t v = vmulq_f32(audio_neon_ld_be_f32x4(src + s), v_lvl);
            vst1q_f32(dst + s * 2u + 0, vzip1q_f32(v, v));
            vst1q_f32(dst + s * 2u + 4, vzip2q_f32(v, v));
        }
        return;
    }
#endif
#if defined(__SSSE3__)
    if (nch == 1 && (nsamples & 3u) == 0) {
        const __m128i shuf = _mm_setr_epi8(3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12);
        const __m128 v_lvl = _mm_set1_ps(level);
        u32 s = 0;
        for (; s + 8 <= nsamples; s += 8) {
            __m128 v0 = _mm_mul_ps(_mm_castsi128_ps(_mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(src + s)), shuf)), v_lvl);
            __m128 v1 = _mm_mul_ps(_mm_castsi128_ps(_mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(src + s + 4)), shuf)), v_lvl);
            _mm_storeu_ps(dst + s * 2u + 0,  _mm_unpacklo_ps(v0, v0));
            _mm_storeu_ps(dst + s * 2u + 4,  _mm_unpackhi_ps(v0, v0));
            _mm_storeu_ps(dst + s * 2u + 8,  _mm_unpacklo_ps(v1, v1));
            _mm_storeu_ps(dst + s * 2u + 12, _mm_unpackhi_ps(v1, v1));
        }
        for (; s < nsamples; s += 4) {
            __m128 v = _mm_mul_ps(_mm_castsi128_ps(_mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(src + s)), shuf)), v_lvl);
            _mm_storeu_ps(dst + s * 2u + 0, _mm_unpacklo_ps(v, v));
            _mm_storeu_ps(dst + s * 2u + 4, _mm_unpackhi_ps(v, v));
        }
        return;
    }
#endif
    /* Scalar fallback: hoist the channel-count branches out of the sample
     * loop and keep the exact per-sample multiply/add order of the old loop. */
    if (nch == 8) {
        for (u32 s = 0; s < nsamples; s++) {
            const float* p = src + s * 8u;
            float left   = ld_be_f32(p + 0) * level;
            float right  = ld_be_f32(p + 1) * level;
            float center = ld_be_f32(p + 2) * level * 0.707f;
            float lfe    = ld_be_f32(p + 3) * level * 0.5f;
            float rl     = ld_be_f32(p + 4) * level * 0.5f;
            float rr     = ld_be_f32(p + 5) * level * 0.5f;
            float sl     = ld_be_f32(p + 6) * level * 0.3f;
            float sr     = ld_be_f32(p + 7) * level * 0.3f;
            left  += center + lfe + rl + sl;
            right += center + lfe + rr + sr;
            dst[s * 2u + 0] = left;
            dst[s * 2u + 1] = right;
        }
        return;
    }
    if (nch == 2) {
        for (u32 s = 0; s < nsamples; s++) {
            const float* p = src + s * 2u;
            dst[s * 2u + 0] = ld_be_f32(p + 0) * level;
            dst[s * 2u + 1] = ld_be_f32(p + 1) * level;
        }
        return;
    }
    if (nch <= 1) {
        for (u32 s = 0; s < nsamples; s++) {
            const float v = ld_be_f32(&src[s]) * level;
            dst[s * 2u + 0] = v;
            dst[s * 2u + 1] = v;
        }
        return;
    }
    for (u32 s = 0; s < nsamples; s++) {
        const float* p = src + s * nch;
        dst[s * 2u + 0] = ld_be_f32(p + 0) * level;
        dst[s * 2u + 1] = ld_be_f32(p + 1) * level;
    }
}

/* Scalar fused fallback for unsupported channel layouts/lengths.  Out of line
 * so the fixed 256-sample 2ch/8ch mixer path stays compact. */
static AUDIO_NOINLINE void audio_mix_and_clear_port_be_f32_scalar(
    float* src, u32 nch, float level, float* dst, u32 nsamples, u32 fill_u32)
{
    u32* w = (u32*)src;
    if (nch == 8) {
        for (u32 s = 0; s < nsamples; s++) {
            float* p = src + s * 8u;
            float left   = ld_be_f32(p + 0) * level;
            float right  = ld_be_f32(p + 1) * level;
            float center = ld_be_f32(p + 2) * level * 0.707f;
            float lfe    = ld_be_f32(p + 3) * level * 0.5f;
            float rl     = ld_be_f32(p + 4) * level * 0.5f;
            float rr     = ld_be_f32(p + 5) * level * 0.5f;
            float sl     = ld_be_f32(p + 6) * level * 0.3f;
            float sr     = ld_be_f32(p + 7) * level * 0.3f;
            u32* wp = w + s * 8u;
            wp[0] = fill_u32; wp[1] = fill_u32; wp[2] = fill_u32; wp[3] = fill_u32;
            wp[4] = fill_u32; wp[5] = fill_u32; wp[6] = fill_u32; wp[7] = fill_u32;
            left  += center + lfe + rl + sl;
            right += center + lfe + rr + sr;
            dst[s * 2u + 0] = left;
            dst[s * 2u + 1] = right;
        }
        return;
    }
    if (nch == 2) {
        for (u32 s = 0; s < nsamples; s++) {
            float* p = src + s * 2u;
            const float left  = ld_be_f32(p + 0) * level;
            const float right = ld_be_f32(p + 1) * level;
            u32* wp = w + s * 2u;
            wp[0] = fill_u32; wp[1] = fill_u32;
            dst[s * 2u + 0] = left;
            dst[s * 2u + 1] = right;
        }
        return;
    }
    if (nch <= 1) {
        for (u32 s = 0; s < nsamples; s++) {
            const float v = ld_be_f32(&src[s]) * level;
            w[s] = fill_u32;
            dst[s * 2u + 0] = v;
            dst[s * 2u + 1] = v;
        }
        return;
    }
    for (u32 s = 0; s < nsamples; s++) {
        float* p = src + s * nch;
        const float left  = ld_be_f32(p + 0) * level;
        const float right = ld_be_f32(p + 1) * level;
        u32* wp = w + s * nch;
        for (u32 c = 0; c < nch; c++) wp[c] = fill_u32;
        dst[s * 2u + 0] = left;
        dst[s * 2u + 1] = right;
    }
}

/* Fused single-pass BE->LE stereo downmix + ring-buffer clear (cuts L1d traffic in half). */
static void audio_mix_and_clear_port_be_f32(float* src, u32 nch, float level,
                                            float* dst, u32 nsamples, u32 fill_u32)
{
#if defined(__AVX2__)
    if (nch == 8 && (nsamples & 3u) == 0) {
        const __m256i shuf = _mm256_setr_epi8(
            3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12,
            3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12);
        const __m256i v_fill = _mm256_set1_epi32((int)fill_u32);
        const __m256 v_lvl = _mm256_set1_ps(level);
        const __m256 v_c   = _mm256_set1_ps(0.707f);
        const __m256 v_hf  = _mm256_set1_ps(0.5f);
        const __m256 v_sd  = _mm256_set1_ps(0.3f);
        for (u32 s = 0; s < nsamples; s += 4) {
            float* p = src + s * 8u;
            const __m256i r0 = _mm256_loadu_si256((const __m256i*)(p +  0));
            const __m256i r1 = _mm256_loadu_si256((const __m256i*)(p +  8));
            const __m256i r2 = _mm256_loadu_si256((const __m256i*)(p + 16));
            const __m256i r3 = _mm256_loadu_si256((const __m256i*)(p + 24));
            _mm256_storeu_si256((__m256i*)(p +  0), v_fill);
            _mm256_storeu_si256((__m256i*)(p +  8), v_fill);
            _mm256_storeu_si256((__m256i*)(p + 16), v_fill);
            _mm256_storeu_si256((__m256i*)(p + 24), v_fill);
            __m256 f0 = _mm256_mul_ps(_mm256_castsi256_ps(_mm256_shuffle_epi8(r0, shuf)), v_lvl);
            __m256 f1 = _mm256_mul_ps(_mm256_castsi256_ps(_mm256_shuffle_epi8(r1, shuf)), v_lvl);
            __m256 f2 = _mm256_mul_ps(_mm256_castsi256_ps(_mm256_shuffle_epi8(r2, shuf)), v_lvl);
            __m256 f3 = _mm256_mul_ps(_mm256_castsi256_ps(_mm256_shuffle_epi8(r3, shuf)), v_lvl);
            __m256 lo02 = _mm256_permute2f128_ps(f0, f2, 0x20);
            __m256 hi02 = _mm256_permute2f128_ps(f0, f2, 0x31);
            __m256 lo13 = _mm256_permute2f128_ps(f1, f3, 0x20);
            __m256 hi13 = _mm256_permute2f128_ps(f1, f3, 0x31);
            __m256 lr   = _mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(lo02), _mm256_castps_pd(lo13)));
            __m256 cc   = _mm256_mul_ps(_mm256_shuffle_ps(lo02, lo13, _MM_SHUFFLE(2,2,2,2)), v_c);
            __m256 lfe  = _mm256_mul_ps(_mm256_shuffle_ps(lo02, lo13, _MM_SHUFFLE(3,3,3,3)), v_hf);
            __m256 rl   = _mm256_mul_ps(_mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(hi02), _mm256_castps_pd(hi13))), v_hf);
            __m256 sl   = _mm256_mul_ps(_mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(hi02), _mm256_castps_pd(hi13))), v_sd);
            __m256 sum  = _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(cc, lfe), rl), sl);
            _mm256_storeu_ps(dst + s * 2u, _mm256_add_ps(lr, sum));
        }
        return;
    }
    if (nch == 2 && (nsamples & 3u) == 0) {
        const __m256i shuf = _mm256_setr_epi8(
            3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12,
            3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12);
        const __m256i v_fill = _mm256_set1_epi32((int)fill_u32);
        const __m256 v_lvl = _mm256_set1_ps(level);
        const u32 nfloats = nsamples * 2u;
        u32 i = 0;
        for (; i + 32 <= nfloats; i += 32) {
            const __m256i r0 = _mm256_loadu_si256((const __m256i*)(src + i));
            const __m256i r1 = _mm256_loadu_si256((const __m256i*)(src + i + 8));
            const __m256i r2 = _mm256_loadu_si256((const __m256i*)(src + i + 16));
            const __m256i r3 = _mm256_loadu_si256((const __m256i*)(src + i + 24));
            _mm256_storeu_si256((__m256i*)(src + i),      v_fill);
            _mm256_storeu_si256((__m256i*)(src + i + 8),  v_fill);
            _mm256_storeu_si256((__m256i*)(src + i + 16), v_fill);
            _mm256_storeu_si256((__m256i*)(src + i + 24), v_fill);
            __m256 v0 = _mm256_castsi256_ps(_mm256_shuffle_epi8(r0, shuf));
            __m256 v1 = _mm256_castsi256_ps(_mm256_shuffle_epi8(r1, shuf));
            __m256 v2 = _mm256_castsi256_ps(_mm256_shuffle_epi8(r2, shuf));
            __m256 v3 = _mm256_castsi256_ps(_mm256_shuffle_epi8(r3, shuf));
            _mm256_storeu_ps(dst + i,      _mm256_mul_ps(v0, v_lvl));
            _mm256_storeu_ps(dst + i + 8,  _mm256_mul_ps(v1, v_lvl));
            _mm256_storeu_ps(dst + i + 16, _mm256_mul_ps(v2, v_lvl));
            _mm256_storeu_ps(dst + i + 24, _mm256_mul_ps(v3, v_lvl));
        }
        for (; i + 16 <= nfloats; i += 16) {
            const __m256i r0 = _mm256_loadu_si256((const __m256i*)(src + i));
            const __m256i r1 = _mm256_loadu_si256((const __m256i*)(src + i + 8));
            _mm256_storeu_si256((__m256i*)(src + i),     v_fill);
            _mm256_storeu_si256((__m256i*)(src + i + 8), v_fill);
            __m256 v0 = _mm256_castsi256_ps(_mm256_shuffle_epi8(r0, shuf));
            __m256 v1 = _mm256_castsi256_ps(_mm256_shuffle_epi8(r1, shuf));
            _mm256_storeu_ps(dst + i,     _mm256_mul_ps(v0, v_lvl));
            _mm256_storeu_ps(dst + i + 8, _mm256_mul_ps(v1, v_lvl));
        }
        for (; i + 8 <= nfloats; i += 8) {
            const __m256i r = _mm256_loadu_si256((const __m256i*)(src + i));
            _mm256_storeu_si256((__m256i*)(src + i), v_fill);
            __m256 v = _mm256_castsi256_ps(_mm256_shuffle_epi8(r, shuf));
            _mm256_storeu_ps(dst + i, _mm256_mul_ps(v, v_lvl));
        }
        return;
    }
    if (nch <= 1 && (nsamples & 3u) == 0) {
        const __m256i shuf = _mm256_setr_epi8(
            3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12,
            3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12);
        const __m128i shuf4 = _mm_setr_epi8(3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12);
        const __m256i v_fill = _mm256_set1_epi32((int)fill_u32);
        const __m128i v_fill4 = _mm_set1_epi32((int)fill_u32);
        const __m256 v_lvl = _mm256_set1_ps(level);
        const __m128 v_lvl4 = _mm_set1_ps(level);
        u32 s = 0;
        for (; s + 16 <= nsamples; s += 16) {
            const __m256i raw0 = _mm256_loadu_si256((const __m256i*)(src + s));
            const __m256i raw1 = _mm256_loadu_si256((const __m256i*)(src + s + 8));
            _mm256_storeu_si256((__m256i*)(src + s),     v_fill);
            _mm256_storeu_si256((__m256i*)(src + s + 8), v_fill);
            __m256 v0 = _mm256_mul_ps(
                _mm256_castsi256_ps(_mm256_shuffle_epi8(raw0, shuf)), v_lvl);
            __m256 v1 = _mm256_mul_ps(
                _mm256_castsi256_ps(_mm256_shuffle_epi8(raw1, shuf)), v_lvl);
            __m256 lo0 = _mm256_unpacklo_ps(v0, v0);
            __m256 hi0 = _mm256_unpackhi_ps(v0, v0);
            __m256 lo1 = _mm256_unpacklo_ps(v1, v1);
            __m256 hi1 = _mm256_unpackhi_ps(v1, v1);
            _mm256_storeu_ps(dst + s * 2u + 0,  _mm256_permute2f128_ps(lo0, hi0, 0x20));
            _mm256_storeu_ps(dst + s * 2u + 8,  _mm256_permute2f128_ps(lo0, hi0, 0x31));
            _mm256_storeu_ps(dst + s * 2u + 16, _mm256_permute2f128_ps(lo1, hi1, 0x20));
            _mm256_storeu_ps(dst + s * 2u + 24, _mm256_permute2f128_ps(lo1, hi1, 0x31));
        }
        for (; s + 8 <= nsamples; s += 8) {
            const __m256i raw = _mm256_loadu_si256((const __m256i*)(src + s));
            _mm256_storeu_si256((__m256i*)(src + s), v_fill);
            __m256 v = _mm256_mul_ps(
                _mm256_castsi256_ps(_mm256_shuffle_epi8(raw, shuf)), v_lvl);
            __m256 lo = _mm256_unpacklo_ps(v, v);
            __m256 hi = _mm256_unpackhi_ps(v, v);
            _mm256_storeu_ps(dst + s * 2u + 0, _mm256_permute2f128_ps(lo, hi, 0x20));
            _mm256_storeu_ps(dst + s * 2u + 8, _mm256_permute2f128_ps(lo, hi, 0x31));
        }
        for (; s < nsamples; s += 4) {
            const __m128i raw = _mm_loadu_si128((const __m128i*)(src + s));
            _mm_storeu_si128((__m128i*)(src + s), v_fill4);
            __m128 v = _mm_mul_ps(
                _mm_castsi128_ps(_mm_shuffle_epi8(raw, shuf4)), v_lvl4);
            _mm_storeu_ps(dst + s * 2u + 0, _mm_unpacklo_ps(v, v));
            _mm_storeu_ps(dst + s * 2u + 4, _mm_unpackhi_ps(v, v));
        }
        return;
    }
#elif defined(__SSSE3__)
    if (nch == 8 && (nsamples & 1u) == 0) {
        const __m128i shuf = _mm_setr_epi8(3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12);
        const __m128i v_fill = _mm_set1_epi32((int)fill_u32);
        const __m128 v_lvl = _mm_set1_ps(level);
        const __m128 v_c   = _mm_set1_ps(0.707f);
        const __m128 v_hf  = _mm_set1_ps(0.5f);
        const __m128 v_sd  = _mm_set1_ps(0.3f);
        for (u32 s = 0; s < nsamples; s += 2) {
            float* p = src + s * 8u;
            const __m128i r0 = _mm_loadu_si128((const __m128i*)(p +  0));
            const __m128i r1 = _mm_loadu_si128((const __m128i*)(p +  4));
            const __m128i r2 = _mm_loadu_si128((const __m128i*)(p +  8));
            const __m128i r3 = _mm_loadu_si128((const __m128i*)(p + 12));
            _mm_storeu_si128((__m128i*)(p +  0), v_fill);
            _mm_storeu_si128((__m128i*)(p +  4), v_fill);
            _mm_storeu_si128((__m128i*)(p +  8), v_fill);
            _mm_storeu_si128((__m128i*)(p + 12), v_fill);
            __m128 lo0 = _mm_mul_ps(_mm_castsi128_ps(_mm_shuffle_epi8(r0, shuf)), v_lvl);
            __m128 hi0 = _mm_mul_ps(_mm_castsi128_ps(_mm_shuffle_epi8(r1, shuf)), v_lvl);
            __m128 lo1 = _mm_mul_ps(_mm_castsi128_ps(_mm_shuffle_epi8(r2, shuf)), v_lvl);
            __m128 hi1 = _mm_mul_ps(_mm_castsi128_ps(_mm_shuffle_epi8(r3, shuf)), v_lvl);
            __m128 lr  = _mm_movelh_ps(lo0, lo1);
            __m128 cc  = _mm_mul_ps(_mm_shuffle_ps(lo0, lo1, _MM_SHUFFLE(2,2,2,2)), v_c);
            __m128 lfe = _mm_mul_ps(_mm_shuffle_ps(lo0, lo1, _MM_SHUFFLE(3,3,3,3)), v_hf);
            __m128 rl  = _mm_mul_ps(_mm_movelh_ps(hi0, hi1), v_hf);
            __m128 sl  = _mm_mul_ps(_mm_movehl_ps(hi1, hi0), v_sd);
            __m128 sum = _mm_add_ps(_mm_add_ps(_mm_add_ps(cc, lfe), rl), sl);
            _mm_storeu_ps(dst + s * 2u, _mm_add_ps(lr, sum));
        }
        return;
    }
    if (nch == 2 && (nsamples & 1u) == 0) {
        const __m128i shuf = _mm_setr_epi8(3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12);
        const __m128i v_fill = _mm_set1_epi32((int)fill_u32);
        const __m128 v_lvl = _mm_set1_ps(level);
        const u32 nfloats = nsamples * 2u;
        u32 i = 0;
        for (; i + 16 <= nfloats; i += 16) {
            const __m128i r0 = _mm_loadu_si128((const __m128i*)(src + i));
            const __m128i r1 = _mm_loadu_si128((const __m128i*)(src + i + 4));
            const __m128i r2 = _mm_loadu_si128((const __m128i*)(src + i + 8));
            const __m128i r3 = _mm_loadu_si128((const __m128i*)(src + i + 12));
            _mm_storeu_si128((__m128i*)(src + i),      v_fill);
            _mm_storeu_si128((__m128i*)(src + i + 4),  v_fill);
            _mm_storeu_si128((__m128i*)(src + i + 8),  v_fill);
            _mm_storeu_si128((__m128i*)(src + i + 12), v_fill);
            __m128 v0 = _mm_castsi128_ps(_mm_shuffle_epi8(r0, shuf));
            __m128 v1 = _mm_castsi128_ps(_mm_shuffle_epi8(r1, shuf));
            __m128 v2 = _mm_castsi128_ps(_mm_shuffle_epi8(r2, shuf));
            __m128 v3 = _mm_castsi128_ps(_mm_shuffle_epi8(r3, shuf));
            _mm_storeu_ps(dst + i,      _mm_mul_ps(v0, v_lvl));
            _mm_storeu_ps(dst + i + 4,  _mm_mul_ps(v1, v_lvl));
            _mm_storeu_ps(dst + i + 8,  _mm_mul_ps(v2, v_lvl));
            _mm_storeu_ps(dst + i + 12, _mm_mul_ps(v3, v_lvl));
        }
        for (; i + 8 <= nfloats; i += 8) {
            const __m128i r0 = _mm_loadu_si128((const __m128i*)(src + i));
            const __m128i r1 = _mm_loadu_si128((const __m128i*)(src + i + 4));
            _mm_storeu_si128((__m128i*)(src + i),     v_fill);
            _mm_storeu_si128((__m128i*)(src + i + 4), v_fill);
            __m128 v0 = _mm_castsi128_ps(_mm_shuffle_epi8(r0, shuf));
            __m128 v1 = _mm_castsi128_ps(_mm_shuffle_epi8(r1, shuf));
            _mm_storeu_ps(dst + i,     _mm_mul_ps(v0, v_lvl));
            _mm_storeu_ps(dst + i + 4, _mm_mul_ps(v1, v_lvl));
        }
        for (; i + 4 <= nfloats; i += 4) {
            const __m128i r = _mm_loadu_si128((const __m128i*)(src + i));
            _mm_storeu_si128((__m128i*)(src + i), v_fill);
            __m128 v = _mm_castsi128_ps(_mm_shuffle_epi8(r, shuf));
            _mm_storeu_ps(dst + i, _mm_mul_ps(v, v_lvl));
        }
        return;
    }
    if (nch <= 1 && (nsamples & 3u) == 0) {
        const __m128i shuf = _mm_setr_epi8(3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12);
        const __m128i v_fill = _mm_set1_epi32((int)fill_u32);
        const __m128 v_lvl = _mm_set1_ps(level);
        u32 s = 0;
        for (; s + 16 <= nsamples; s += 16) {
            const __m128i r0 = _mm_loadu_si128((const __m128i*)(src + s));
            const __m128i r1 = _mm_loadu_si128((const __m128i*)(src + s + 4));
            const __m128i r2 = _mm_loadu_si128((const __m128i*)(src + s + 8));
            const __m128i r3 = _mm_loadu_si128((const __m128i*)(src + s + 12));
            _mm_storeu_si128((__m128i*)(src + s),      v_fill);
            _mm_storeu_si128((__m128i*)(src + s + 4),  v_fill);
            _mm_storeu_si128((__m128i*)(src + s + 8),  v_fill);
            _mm_storeu_si128((__m128i*)(src + s + 12), v_fill);
            __m128 v0 = _mm_mul_ps(_mm_castsi128_ps(_mm_shuffle_epi8(r0, shuf)), v_lvl);
            __m128 v1 = _mm_mul_ps(_mm_castsi128_ps(_mm_shuffle_epi8(r1, shuf)), v_lvl);
            __m128 v2 = _mm_mul_ps(_mm_castsi128_ps(_mm_shuffle_epi8(r2, shuf)), v_lvl);
            __m128 v3 = _mm_mul_ps(_mm_castsi128_ps(_mm_shuffle_epi8(r3, shuf)), v_lvl);
            _mm_storeu_ps(dst + s * 2u + 0,  _mm_unpacklo_ps(v0, v0));
            _mm_storeu_ps(dst + s * 2u + 4,  _mm_unpackhi_ps(v0, v0));
            _mm_storeu_ps(dst + s * 2u + 8,  _mm_unpacklo_ps(v1, v1));
            _mm_storeu_ps(dst + s * 2u + 12, _mm_unpackhi_ps(v1, v1));
            _mm_storeu_ps(dst + s * 2u + 16, _mm_unpacklo_ps(v2, v2));
            _mm_storeu_ps(dst + s * 2u + 20, _mm_unpackhi_ps(v2, v2));
            _mm_storeu_ps(dst + s * 2u + 24, _mm_unpacklo_ps(v3, v3));
            _mm_storeu_ps(dst + s * 2u + 28, _mm_unpackhi_ps(v3, v3));
        }
        for (; s + 8 <= nsamples; s += 8) {
            const __m128i r0 = _mm_loadu_si128((const __m128i*)(src + s));
            const __m128i r1 = _mm_loadu_si128((const __m128i*)(src + s + 4));
            _mm_storeu_si128((__m128i*)(src + s),     v_fill);
            _mm_storeu_si128((__m128i*)(src + s + 4), v_fill);
            __m128 v0 = _mm_mul_ps(_mm_castsi128_ps(_mm_shuffle_epi8(r0, shuf)), v_lvl);
            __m128 v1 = _mm_mul_ps(_mm_castsi128_ps(_mm_shuffle_epi8(r1, shuf)), v_lvl);
            _mm_storeu_ps(dst + s * 2u + 0,  _mm_unpacklo_ps(v0, v0));
            _mm_storeu_ps(dst + s * 2u + 4,  _mm_unpackhi_ps(v0, v0));
            _mm_storeu_ps(dst + s * 2u + 8,  _mm_unpacklo_ps(v1, v1));
            _mm_storeu_ps(dst + s * 2u + 12, _mm_unpackhi_ps(v1, v1));
        }
        for (; s < nsamples; s += 4) {
            const __m128i r = _mm_loadu_si128((const __m128i*)(src + s));
            _mm_storeu_si128((__m128i*)(src + s), v_fill);
            __m128 v = _mm_mul_ps(_mm_castsi128_ps(_mm_shuffle_epi8(r, shuf)), v_lvl);
            _mm_storeu_ps(dst + s * 2u + 0, _mm_unpacklo_ps(v, v));
            _mm_storeu_ps(dst + s * 2u + 4, _mm_unpackhi_ps(v, v));
        }
        return;
    }
#elif defined(__SSE2__)
    if (nch == 8 && (nsamples & 1u) == 0) {
        const __m128i v_fill = _mm_set1_epi32((int)fill_u32);
        const __m128 v_lvl = _mm_set1_ps(level);
        const __m128 v_c   = _mm_set1_ps(0.707f);
        const __m128 v_hf  = _mm_set1_ps(0.5f);
        const __m128 v_sd  = _mm_set1_ps(0.3f);
        for (u32 s = 0; s < nsamples; s += 2) {
            float* p = src + s * 8u;
            __m128 lo0 = audio_sse2_ld_be_f32x4(p +  0);
            __m128 hi0 = audio_sse2_ld_be_f32x4(p +  4);
            __m128 lo1 = audio_sse2_ld_be_f32x4(p +  8);
            __m128 hi1 = audio_sse2_ld_be_f32x4(p + 12);
            _mm_storeu_si128((__m128i*)(p +  0), v_fill);
            _mm_storeu_si128((__m128i*)(p +  4), v_fill);
            _mm_storeu_si128((__m128i*)(p +  8), v_fill);
            _mm_storeu_si128((__m128i*)(p + 12), v_fill);
            lo0 = _mm_mul_ps(lo0, v_lvl);
            hi0 = _mm_mul_ps(hi0, v_lvl);
            lo1 = _mm_mul_ps(lo1, v_lvl);
            hi1 = _mm_mul_ps(hi1, v_lvl);
            __m128 lr  = _mm_movelh_ps(lo0, lo1);
            __m128 cc  = _mm_mul_ps(_mm_shuffle_ps(lo0, lo1, _MM_SHUFFLE(2,2,2,2)), v_c);
            __m128 lfe = _mm_mul_ps(_mm_shuffle_ps(lo0, lo1, _MM_SHUFFLE(3,3,3,3)), v_hf);
            __m128 rl  = _mm_mul_ps(_mm_movelh_ps(hi0, hi1), v_hf);
            __m128 sl  = _mm_mul_ps(_mm_movehl_ps(hi1, hi0), v_sd);
            __m128 sum = _mm_add_ps(_mm_add_ps(_mm_add_ps(cc, lfe), rl), sl);
            _mm_storeu_ps(dst + s * 2u, _mm_add_ps(lr, sum));
        }
        return;
    }
    if (nch == 2 && (nsamples & 1u) == 0) {
        const __m128i v_fill = _mm_set1_epi32((int)fill_u32);
        const __m128 v_lvl = _mm_set1_ps(level);
        const u32 nfloats = nsamples * 2u;
        u32 i = 0;
        for (; i + 16 <= nfloats; i += 16) {
            __m128 v0 = _mm_mul_ps(audio_sse2_ld_be_f32x4(src + i),      v_lvl);
            __m128 v1 = _mm_mul_ps(audio_sse2_ld_be_f32x4(src + i + 4),  v_lvl);
            __m128 v2 = _mm_mul_ps(audio_sse2_ld_be_f32x4(src + i + 8),  v_lvl);
            __m128 v3 = _mm_mul_ps(audio_sse2_ld_be_f32x4(src + i + 12), v_lvl);
            _mm_storeu_si128((__m128i*)(src + i),      v_fill);
            _mm_storeu_si128((__m128i*)(src + i + 4),  v_fill);
            _mm_storeu_si128((__m128i*)(src + i + 8),  v_fill);
            _mm_storeu_si128((__m128i*)(src + i + 12), v_fill);
            _mm_storeu_ps(dst + i,      v0);
            _mm_storeu_ps(dst + i + 4,  v1);
            _mm_storeu_ps(dst + i + 8,  v2);
            _mm_storeu_ps(dst + i + 12, v3);
        }
        for (; i + 8 <= nfloats; i += 8) {
            __m128 v0 = _mm_mul_ps(audio_sse2_ld_be_f32x4(src + i),     v_lvl);
            __m128 v1 = _mm_mul_ps(audio_sse2_ld_be_f32x4(src + i + 4), v_lvl);
            _mm_storeu_si128((__m128i*)(src + i),     v_fill);
            _mm_storeu_si128((__m128i*)(src + i + 4), v_fill);
            _mm_storeu_ps(dst + i,     v0);
            _mm_storeu_ps(dst + i + 4, v1);
        }
        for (; i + 4 <= nfloats; i += 4) {
            __m128 v = _mm_mul_ps(audio_sse2_ld_be_f32x4(src + i), v_lvl);
            _mm_storeu_si128((__m128i*)(src + i), v_fill);
            _mm_storeu_ps(dst + i, v);
        }
        return;
    }
    if (nch <= 1 && (nsamples & 3u) == 0) {
        const __m128i v_fill = _mm_set1_epi32((int)fill_u32);
        const __m128 v_lvl = _mm_set1_ps(level);
        u32 s = 0;
        for (; s + 16 <= nsamples; s += 16) {
            __m128 v0 = _mm_mul_ps(audio_sse2_ld_be_f32x4(src + s),      v_lvl);
            __m128 v1 = _mm_mul_ps(audio_sse2_ld_be_f32x4(src + s + 4),  v_lvl);
            __m128 v2 = _mm_mul_ps(audio_sse2_ld_be_f32x4(src + s + 8),  v_lvl);
            __m128 v3 = _mm_mul_ps(audio_sse2_ld_be_f32x4(src + s + 12), v_lvl);
            _mm_storeu_si128((__m128i*)(src + s),      v_fill);
            _mm_storeu_si128((__m128i*)(src + s + 4),  v_fill);
            _mm_storeu_si128((__m128i*)(src + s + 8),  v_fill);
            _mm_storeu_si128((__m128i*)(src + s + 12), v_fill);
            _mm_storeu_ps(dst + s * 2u + 0,  _mm_unpacklo_ps(v0, v0));
            _mm_storeu_ps(dst + s * 2u + 4,  _mm_unpackhi_ps(v0, v0));
            _mm_storeu_ps(dst + s * 2u + 8,  _mm_unpacklo_ps(v1, v1));
            _mm_storeu_ps(dst + s * 2u + 12, _mm_unpackhi_ps(v1, v1));
            _mm_storeu_ps(dst + s * 2u + 16, _mm_unpacklo_ps(v2, v2));
            _mm_storeu_ps(dst + s * 2u + 20, _mm_unpackhi_ps(v2, v2));
            _mm_storeu_ps(dst + s * 2u + 24, _mm_unpacklo_ps(v3, v3));
            _mm_storeu_ps(dst + s * 2u + 28, _mm_unpackhi_ps(v3, v3));
        }
        for (; s + 8 <= nsamples; s += 8) {
            __m128 v0 = _mm_mul_ps(audio_sse2_ld_be_f32x4(src + s),     v_lvl);
            __m128 v1 = _mm_mul_ps(audio_sse2_ld_be_f32x4(src + s + 4), v_lvl);
            _mm_storeu_si128((__m128i*)(src + s),     v_fill);
            _mm_storeu_si128((__m128i*)(src + s + 4), v_fill);
            _mm_storeu_ps(dst + s * 2u + 0,  _mm_unpacklo_ps(v0, v0));
            _mm_storeu_ps(dst + s * 2u + 4,  _mm_unpackhi_ps(v0, v0));
            _mm_storeu_ps(dst + s * 2u + 8,  _mm_unpacklo_ps(v1, v1));
            _mm_storeu_ps(dst + s * 2u + 12, _mm_unpackhi_ps(v1, v1));
        }
        for (; s < nsamples; s += 4) {
            __m128 v = _mm_mul_ps(audio_sse2_ld_be_f32x4(src + s), v_lvl);
            _mm_storeu_si128((__m128i*)(src + s), v_fill);
            _mm_storeu_ps(dst + s * 2u + 0, _mm_unpacklo_ps(v, v));
            _mm_storeu_ps(dst + s * 2u + 4, _mm_unpackhi_ps(v, v));
        }
        return;
    }
#elif AUDIO_NEON
    if (nch == 8 && (nsamples & 1u) == 0) {
        const uint32x4_t v_fill = vdupq_n_u32(fill_u32);
        const float32x4_t v_lvl = vdupq_n_f32(level);
        const float32x4_t v_hf  = vdupq_n_f32(0.5f);
        const float32x4_t v_sd  = vdupq_n_f32(0.3f);
        float32x4_t v_clw = vdupq_n_f32(0.5f);
        v_clw = vsetq_lane_f32(0.707f, v_clw, 0);
        v_clw = vsetq_lane_f32(0.707f, v_clw, 2);
        for (u32 s = 0; s < nsamples; s += 2) {
            float* p = src + s * 8u;
            const float32x4_t ra = audio_neon_ld_be_f32x4(p +  0);
            const float32x4_t rb = audio_neon_ld_be_f32x4(p +  4);
            const float32x4_t rc = audio_neon_ld_be_f32x4(p +  8);
            const float32x4_t rd = audio_neon_ld_be_f32x4(p + 12);
            audio_neon_st_fill_u32x4(p +  0, v_fill);
            audio_neon_st_fill_u32x4(p +  4, v_fill);
            audio_neon_st_fill_u32x4(p +  8, v_fill);
            audio_neon_st_fill_u32x4(p + 12, v_fill);
            const float32x4_t a = vmulq_f32(ra, v_lvl);
            const float32x4_t b = vmulq_f32(rb, v_lvl);
            const float32x4_t c = vmulq_f32(rc, v_lvl);
            const float32x4_t d = vmulq_f32(rd, v_lvl);
            const float32x4_t lr  = vcombine_f32(vget_low_f32(a), vget_low_f32(c));
            const float32x4_t cl  = vmulq_f32(vcombine_f32(vget_high_f32(a), vget_high_f32(c)), v_clw);
            const float32x4_t clp = vpaddq_f32(cl, cl);
            const float32x4_t clh = vzip1q_f32(clp, clp);
            const float32x4_t rl  = vmulq_f32(vcombine_f32(vget_low_f32(b), vget_low_f32(d)), v_hf);
            const float32x4_t sl  = vmulq_f32(vcombine_f32(vget_high_f32(b), vget_high_f32(d)), v_sd);
            const float32x4_t sum = vaddq_f32(vaddq_f32(clh, rl), sl);
            vst1q_f32(dst + s * 2u, vaddq_f32(lr, sum));
        }
        return;
    }
    if (nch == 2 && (nsamples & 1u) == 0) {
        const uint32x4_t v_fill = vdupq_n_u32(fill_u32);
        const float32x4_t v_lvl = vdupq_n_f32(level);
        const u32 nfloats = nsamples * 2u;
        u32 i = 0;
        for (; i + 8 <= nfloats; i += 8) {
            const float32x4_t v0 = audio_neon_ld_be_f32x4(src + i);
            const float32x4_t v1 = audio_neon_ld_be_f32x4(src + i + 4);
            audio_neon_st_fill_u32x4(src + i,     v_fill);
            audio_neon_st_fill_u32x4(src + i + 4, v_fill);
            vst1q_f32(dst + i,     vmulq_f32(v0, v_lvl));
            vst1q_f32(dst + i + 4, vmulq_f32(v1, v_lvl));
        }
        for (; i + 4 <= nfloats; i += 4) {
            const float32x4_t v = audio_neon_ld_be_f32x4(src + i);
            audio_neon_st_fill_u32x4(src + i, v_fill);
            vst1q_f32(dst + i, vmulq_f32(v, v_lvl));
        }
        return;
    }
    if (nch <= 1 && (nsamples & 3u) == 0) {
        const uint32x4_t v_fill = vdupq_n_u32(fill_u32);
        const float32x4_t v_lvl = vdupq_n_f32(level);
        u32 s = 0;
        for (; s + 8 <= nsamples; s += 8) {
            const float32x4_t v0 = vmulq_f32(audio_neon_ld_be_f32x4(src + s), v_lvl);
            const float32x4_t v1 = vmulq_f32(audio_neon_ld_be_f32x4(src + s + 4), v_lvl);
            audio_neon_st_fill_u32x4(src + s,     v_fill);
            audio_neon_st_fill_u32x4(src + s + 4, v_fill);
            vst1q_f32(dst + s * 2u + 0,  vzip1q_f32(v0, v0));
            vst1q_f32(dst + s * 2u + 4,  vzip2q_f32(v0, v0));
            vst1q_f32(dst + s * 2u + 8,  vzip1q_f32(v1, v1));
            vst1q_f32(dst + s * 2u + 12, vzip2q_f32(v1, v1));
        }
        for (; s < nsamples; s += 4) {
            const float32x4_t v = vmulq_f32(audio_neon_ld_be_f32x4(src + s), v_lvl);
            audio_neon_st_fill_u32x4(src + s, v_fill);
            vst1q_f32(dst + s * 2u + 0, vzip1q_f32(v, v));
            vst1q_f32(dst + s * 2u + 4, vzip2q_f32(v, v));
        }
        return;
    }
#endif
    /* Scalar fused fallback: load/convert, fill the consumed ring block and
     * write the stereo downmix in one pass instead of mixing then clearing. */
    audio_mix_and_clear_port_be_f32_scalar(src, nch, level, dst, nsamples, fill_u32);
}

static void audio_accumulate_f32_fast(float* acc, const float* src, u32 count)
{
    u32 i = 0;
#if defined(__AVX2__)
    for (; i + 32 <= count; i += 32) {
        __m256 a0 = _mm256_loadu_ps(acc + i);
        __m256 b0 = _mm256_loadu_ps(src + i);
        __m256 a1 = _mm256_loadu_ps(acc + i + 8);
        __m256 b1 = _mm256_loadu_ps(src + i + 8);
        __m256 a2 = _mm256_loadu_ps(acc + i + 16);
        __m256 b2 = _mm256_loadu_ps(src + i + 16);
        __m256 a3 = _mm256_loadu_ps(acc + i + 24);
        __m256 b3 = _mm256_loadu_ps(src + i + 24);
        _mm256_storeu_ps(acc + i,      _mm256_add_ps(a0, b0));
        _mm256_storeu_ps(acc + i + 8,  _mm256_add_ps(a1, b1));
        _mm256_storeu_ps(acc + i + 16, _mm256_add_ps(a2, b2));
        _mm256_storeu_ps(acc + i + 24, _mm256_add_ps(a3, b3));
    }
    for (; i + 16 <= count; i += 16) {
        __m256 a0 = _mm256_loadu_ps(acc + i);
        __m256 b0 = _mm256_loadu_ps(src + i);
        __m256 a1 = _mm256_loadu_ps(acc + i + 8);
        __m256 b1 = _mm256_loadu_ps(src + i + 8);
        _mm256_storeu_ps(acc + i, _mm256_add_ps(a0, b0));
        _mm256_storeu_ps(acc + i + 8, _mm256_add_ps(a1, b1));
    }
    for (; i + 8 <= count; i += 8) {
        __m256 a = _mm256_loadu_ps(acc + i);
        __m256 b = _mm256_loadu_ps(src + i);
        _mm256_storeu_ps(acc + i, _mm256_add_ps(a, b));
    }
#elif defined(__SSE2__)
    for (; i + 16 <= count; i += 16) {
        __m128 a0 = _mm_loadu_ps(acc + i);
        __m128 b0 = _mm_loadu_ps(src + i);
        __m128 a1 = _mm_loadu_ps(acc + i + 4);
        __m128 b1 = _mm_loadu_ps(src + i + 4);
        __m128 a2 = _mm_loadu_ps(acc + i + 8);
        __m128 b2 = _mm_loadu_ps(src + i + 8);
        __m128 a3 = _mm_loadu_ps(acc + i + 12);
        __m128 b3 = _mm_loadu_ps(src + i + 12);
        _mm_storeu_ps(acc + i,      _mm_add_ps(a0, b0));
        _mm_storeu_ps(acc + i + 4,  _mm_add_ps(a1, b1));
        _mm_storeu_ps(acc + i + 8,  _mm_add_ps(a2, b2));
        _mm_storeu_ps(acc + i + 12, _mm_add_ps(a3, b3));
    }
    for (; i + 8 <= count; i += 8) {
        __m128 a0 = _mm_loadu_ps(acc + i);
        __m128 b0 = _mm_loadu_ps(src + i);
        __m128 a1 = _mm_loadu_ps(acc + i + 4);
        __m128 b1 = _mm_loadu_ps(src + i + 4);
        _mm_storeu_ps(acc + i, _mm_add_ps(a0, b0));
        _mm_storeu_ps(acc + i + 4, _mm_add_ps(a1, b1));
    }
    for (; i + 4 <= count; i += 4) {
        __m128 a = _mm_loadu_ps(acc + i);
        __m128 b = _mm_loadu_ps(src + i);
        _mm_storeu_ps(acc + i, _mm_add_ps(a, b));
    }
#elif AUDIO_NEON
    for (; i + 16 <= count; i += 16) {
        const float32x4_t a0 = vld1q_f32(acc + i);
        const float32x4_t b0 = vld1q_f32(src + i);
        const float32x4_t a1 = vld1q_f32(acc + i + 4);
        const float32x4_t b1 = vld1q_f32(src + i + 4);
        const float32x4_t a2 = vld1q_f32(acc + i + 8);
        const float32x4_t b2 = vld1q_f32(src + i + 8);
        const float32x4_t a3 = vld1q_f32(acc + i + 12);
        const float32x4_t b3 = vld1q_f32(src + i + 12);
        vst1q_f32(acc + i,      vaddq_f32(a0, b0));
        vst1q_f32(acc + i + 4,  vaddq_f32(a1, b1));
        vst1q_f32(acc + i + 8,  vaddq_f32(a2, b2));
        vst1q_f32(acc + i + 12, vaddq_f32(a3, b3));
    }
    for (; i + 8 <= count; i += 8) {
        const float32x4_t a0 = vld1q_f32(acc + i);
        const float32x4_t b0 = vld1q_f32(src + i);
        const float32x4_t a1 = vld1q_f32(acc + i + 4);
        const float32x4_t b1 = vld1q_f32(src + i + 4);
        vst1q_f32(acc + i,     vaddq_f32(a0, b0));
        vst1q_f32(acc + i + 4, vaddq_f32(a1, b1));
    }
    for (; i + 4 <= count; i += 4) {
        const float32x4_t a = vld1q_f32(acc + i);
        const float32x4_t b = vld1q_f32(src + i);
        vst1q_f32(acc + i, vaddq_f32(a, b));
    }
#endif
    for (; i < count; i++) acc[i] += src[i];
}

/* First mixed port: write (0.0f + src[i]) without first zeroing/polluting
 * s_mix_buffer, preserving the exact IEEE result (incl. -0.0 -> +0.0) of
 * accumulating into a freshly cleared +0.0 buffer. */
static void audio_store_from_zero_f32_fast(float* dst, const float* src, u32 count)
{
    u32 i = 0;
#if defined(__AVX2__)
    const __m256 z = _mm256_setzero_ps();
    for (; i + 32 <= count; i += 32) {
        __m256 v0 = _mm256_loadu_ps(src + i);
        __m256 v1 = _mm256_loadu_ps(src + i + 8);
        __m256 v2 = _mm256_loadu_ps(src + i + 16);
        __m256 v3 = _mm256_loadu_ps(src + i + 24);
        _mm256_storeu_ps(dst + i,      _mm256_add_ps(z, v0));
        _mm256_storeu_ps(dst + i + 8,  _mm256_add_ps(z, v1));
        _mm256_storeu_ps(dst + i + 16, _mm256_add_ps(z, v2));
        _mm256_storeu_ps(dst + i + 24, _mm256_add_ps(z, v3));
    }
    for (; i + 16 <= count; i += 16) {
        __m256 v0 = _mm256_loadu_ps(src + i);
        __m256 v1 = _mm256_loadu_ps(src + i + 8);
        _mm256_storeu_ps(dst + i,     _mm256_add_ps(z, v0));
        _mm256_storeu_ps(dst + i + 8, _mm256_add_ps(z, v1));
    }
    for (; i + 8 <= count; i += 8) {
        __m256 v = _mm256_loadu_ps(src + i);
        _mm256_storeu_ps(dst + i, _mm256_add_ps(z, v));
    }
#elif defined(__SSE2__)
    const __m128 z = _mm_setzero_ps();
    for (; i + 16 <= count; i += 16) {
        __m128 v0 = _mm_loadu_ps(src + i);
        __m128 v1 = _mm_loadu_ps(src + i + 4);
        __m128 v2 = _mm_loadu_ps(src + i + 8);
        __m128 v3 = _mm_loadu_ps(src + i + 12);
        _mm_storeu_ps(dst + i,      _mm_add_ps(z, v0));
        _mm_storeu_ps(dst + i + 4,  _mm_add_ps(z, v1));
        _mm_storeu_ps(dst + i + 8,  _mm_add_ps(z, v2));
        _mm_storeu_ps(dst + i + 12, _mm_add_ps(z, v3));
    }
    for (; i + 8 <= count; i += 8) {
        __m128 v0 = _mm_loadu_ps(src + i);
        __m128 v1 = _mm_loadu_ps(src + i + 4);
        _mm_storeu_ps(dst + i,     _mm_add_ps(z, v0));
        _mm_storeu_ps(dst + i + 4, _mm_add_ps(z, v1));
    }
    for (; i + 4 <= count; i += 4) {
        __m128 v = _mm_loadu_ps(src + i);
        _mm_storeu_ps(dst + i, _mm_add_ps(z, v));
    }
#elif AUDIO_NEON
    const float32x4_t z = vdupq_n_f32(0.0f);
    for (; i + 16 <= count; i += 16) {
        float32x4_t v0 = vld1q_f32(src + i);
        float32x4_t v1 = vld1q_f32(src + i + 4);
        float32x4_t v2 = vld1q_f32(src + i + 8);
        float32x4_t v3 = vld1q_f32(src + i + 12);
        vst1q_f32(dst + i,      vaddq_f32(z, v0));
        vst1q_f32(dst + i + 4,  vaddq_f32(z, v1));
        vst1q_f32(dst + i + 8,  vaddq_f32(z, v2));
        vst1q_f32(dst + i + 12, vaddq_f32(z, v3));
    }
    for (; i + 8 <= count; i += 8) {
        float32x4_t v0 = vld1q_f32(src + i);
        float32x4_t v1 = vld1q_f32(src + i + 4);
        vst1q_f32(dst + i,     vaddq_f32(z, v0));
        vst1q_f32(dst + i + 4, vaddq_f32(z, v1));
    }
    for (; i + 4 <= count; i += 4) {
        float32x4_t v = vld1q_f32(src + i);
        vst1q_f32(dst + i, vaddq_f32(z, v));
    }
#endif
    for (; i < count; i++) dst[i] = 0.0f + src[i];
}

static void audio_clamp_f32_fast(float* buf, u32 count)
{
    u32 i = 0;
#if defined(__AVX2__)
    const __m256 v_hi = _mm256_set1_ps(1.0f);
    const __m256 v_lo = _mm256_set1_ps(-1.0f);
    for (; i + 32 <= count; i += 32) {
        __m256 v0 = _mm256_loadu_ps(buf + i);
        __m256 v1 = _mm256_loadu_ps(buf + i + 8);
        __m256 v2 = _mm256_loadu_ps(buf + i + 16);
        __m256 v3 = _mm256_loadu_ps(buf + i + 24);
        v0 = _mm256_min_ps(v_hi, v0);
        v1 = _mm256_min_ps(v_hi, v1);
        v2 = _mm256_min_ps(v_hi, v2);
        v3 = _mm256_min_ps(v_hi, v3);
        v0 = _mm256_max_ps(v_lo, v0);
        v1 = _mm256_max_ps(v_lo, v1);
        v2 = _mm256_max_ps(v_lo, v2);
        v3 = _mm256_max_ps(v_lo, v3);
        _mm256_storeu_ps(buf + i,      v0);
        _mm256_storeu_ps(buf + i + 8,  v1);
        _mm256_storeu_ps(buf + i + 16, v2);
        _mm256_storeu_ps(buf + i + 24, v3);
    }
    for (; i + 16 <= count; i += 16) {
        __m256 v0 = _mm256_loadu_ps(buf + i);
        __m256 v1 = _mm256_loadu_ps(buf + i + 8);
        /* Operand order (limit, v) preserves NaN and -0.0 identically to scalar if-checks. */
        v0 = _mm256_min_ps(v_hi, v0);
        v1 = _mm256_min_ps(v_hi, v1);
        v0 = _mm256_max_ps(v_lo, v0);
        v1 = _mm256_max_ps(v_lo, v1);
        _mm256_storeu_ps(buf + i, v0);
        _mm256_storeu_ps(buf + i + 8, v1);
    }
    for (; i + 8 <= count; i += 8) {
        __m256 v = _mm256_loadu_ps(buf + i);
        v = _mm256_min_ps(v_hi, v);
        v = _mm256_max_ps(v_lo, v);
        _mm256_storeu_ps(buf + i, v);
    }
#elif defined(__SSE2__)
    const __m128 v_hi = _mm_set1_ps(1.0f);
    const __m128 v_lo = _mm_set1_ps(-1.0f);
    for (; i + 16 <= count; i += 16) {
        __m128 v0 = _mm_loadu_ps(buf + i);
        __m128 v1 = _mm_loadu_ps(buf + i + 4);
        __m128 v2 = _mm_loadu_ps(buf + i + 8);
        __m128 v3 = _mm_loadu_ps(buf + i + 12);
        v0 = _mm_min_ps(v_hi, v0);
        v1 = _mm_min_ps(v_hi, v1);
        v2 = _mm_min_ps(v_hi, v2);
        v3 = _mm_min_ps(v_hi, v3);
        v0 = _mm_max_ps(v_lo, v0);
        v1 = _mm_max_ps(v_lo, v1);
        v2 = _mm_max_ps(v_lo, v2);
        v3 = _mm_max_ps(v_lo, v3);
        _mm_storeu_ps(buf + i,      v0);
        _mm_storeu_ps(buf + i + 4,  v1);
        _mm_storeu_ps(buf + i + 8,  v2);
        _mm_storeu_ps(buf + i + 12, v3);
    }
    for (; i + 8 <= count; i += 8) {
        __m128 v0 = _mm_loadu_ps(buf + i);
        __m128 v1 = _mm_loadu_ps(buf + i + 4);
        v0 = _mm_min_ps(v_hi, v0);
        v1 = _mm_min_ps(v_hi, v1);
        v0 = _mm_max_ps(v_lo, v0);
        v1 = _mm_max_ps(v_lo, v1);
        _mm_storeu_ps(buf + i, v0);
        _mm_storeu_ps(buf + i + 4, v1);
    }
    for (; i + 4 <= count; i += 4) {
        __m128 v = _mm_loadu_ps(buf + i);
        v = _mm_min_ps(v_hi, v);
        v = _mm_max_ps(v_lo, v);
        _mm_storeu_ps(buf + i, v);
    }
#elif AUDIO_NEON
    const float32x4_t v_hi = vdupq_n_f32(1.0f);
    const float32x4_t v_lo = vdupq_n_f32(-1.0f);
    /* Compare+select matches the scalar if-checks exactly (NaN and -0.0 are
     * left untouched, unlike vmin/vmax which canonicalise NaN/zero signs). */
    for (; i + 16 <= count; i += 16) {
        float32x4_t v0 = vld1q_f32(buf + i);
        float32x4_t v1 = vld1q_f32(buf + i + 4);
        float32x4_t v2 = vld1q_f32(buf + i + 8);
        float32x4_t v3 = vld1q_f32(buf + i + 12);
        v0 = vbslq_f32(vcgtq_f32(v0, v_hi), v_hi, v0);
        v1 = vbslq_f32(vcgtq_f32(v1, v_hi), v_hi, v1);
        v2 = vbslq_f32(vcgtq_f32(v2, v_hi), v_hi, v2);
        v3 = vbslq_f32(vcgtq_f32(v3, v_hi), v_hi, v3);
        v0 = vbslq_f32(vcltq_f32(v0, v_lo), v_lo, v0);
        v1 = vbslq_f32(vcltq_f32(v1, v_lo), v_lo, v1);
        v2 = vbslq_f32(vcltq_f32(v2, v_lo), v_lo, v2);
        v3 = vbslq_f32(vcltq_f32(v3, v_lo), v_lo, v3);
        vst1q_f32(buf + i,      v0);
        vst1q_f32(buf + i + 4,  v1);
        vst1q_f32(buf + i + 8,  v2);
        vst1q_f32(buf + i + 12, v3);
    }
    for (; i + 8 <= count; i += 8) {
        float32x4_t v0 = vld1q_f32(buf + i);
        float32x4_t v1 = vld1q_f32(buf + i + 4);
        v0 = vbslq_f32(vcgtq_f32(v0, v_hi), v_hi, v0);
        v1 = vbslq_f32(vcgtq_f32(v1, v_hi), v_hi, v1);
        v0 = vbslq_f32(vcltq_f32(v0, v_lo), v_lo, v0);
        v1 = vbslq_f32(vcltq_f32(v1, v_lo), v_lo, v1);
        vst1q_f32(buf + i,     v0);
        vst1q_f32(buf + i + 4, v1);
    }
    for (; i + 4 <= count; i += 4) {
        float32x4_t v = vld1q_f32(buf + i);
        v = vbslq_f32(vcgtq_f32(v, v_hi), v_hi, v);
        v = vbslq_f32(vcltq_f32(v, v_lo), v_lo, v);
        vst1q_f32(buf + i, v);
    }
#endif
    for (; i < count; i++) {
        if (buf[i] > 1.0f) buf[i] = 1.0f;
        if (buf[i] < -1.0f) buf[i] = -1.0f;
    }
}

/* Fused first-port store + clamp: clamp(0.0f + src[i]) in one pass.  Exact
 * per-lane equivalent of audio_store_from_zero_f32_fast + audio_clamp_f32_fast
 * (same NaN and -0.0 handling via min(1, v) / max(-1, v) operand order). */
static void audio_store_from_zero_clamped_f32_fast(float* dst, const float* src, u32 count)
{
    u32 i = 0;
#if defined(__AVX2__)
    const __m256 z    = _mm256_setzero_ps();
    const __m256 v_hi = _mm256_set1_ps(1.0f);
    const __m256 v_lo = _mm256_set1_ps(-1.0f);
    for (; i + 32 <= count; i += 32) {
        __m256 v0 = _mm256_add_ps(z, _mm256_loadu_ps(src + i));
        __m256 v1 = _mm256_add_ps(z, _mm256_loadu_ps(src + i + 8));
        __m256 v2 = _mm256_add_ps(z, _mm256_loadu_ps(src + i + 16));
        __m256 v3 = _mm256_add_ps(z, _mm256_loadu_ps(src + i + 24));
        v0 = _mm256_max_ps(v_lo, _mm256_min_ps(v_hi, v0));
        v1 = _mm256_max_ps(v_lo, _mm256_min_ps(v_hi, v1));
        v2 = _mm256_max_ps(v_lo, _mm256_min_ps(v_hi, v2));
        v3 = _mm256_max_ps(v_lo, _mm256_min_ps(v_hi, v3));
        _mm256_storeu_ps(dst + i,      v0);
        _mm256_storeu_ps(dst + i + 8,  v1);
        _mm256_storeu_ps(dst + i + 16, v2);
        _mm256_storeu_ps(dst + i + 24, v3);
    }
    for (; i + 16 <= count; i += 16) {
        __m256 v0 = _mm256_add_ps(z, _mm256_loadu_ps(src + i));
        __m256 v1 = _mm256_add_ps(z, _mm256_loadu_ps(src + i + 8));
        v0 = _mm256_max_ps(v_lo, _mm256_min_ps(v_hi, v0));
        v1 = _mm256_max_ps(v_lo, _mm256_min_ps(v_hi, v1));
        _mm256_storeu_ps(dst + i,     v0);
        _mm256_storeu_ps(dst + i + 8, v1);
    }
    for (; i + 8 <= count; i += 8) {
        __m256 v = _mm256_add_ps(z, _mm256_loadu_ps(src + i));
        v = _mm256_max_ps(v_lo, _mm256_min_ps(v_hi, v));
        _mm256_storeu_ps(dst + i, v);
    }
#elif defined(__SSE2__)
    const __m128 z    = _mm_setzero_ps();
    const __m128 v_hi = _mm_set1_ps(1.0f);
    const __m128 v_lo = _mm_set1_ps(-1.0f);
    for (; i + 16 <= count; i += 16) {
        __m128 v0 = _mm_add_ps(z, _mm_loadu_ps(src + i));
        __m128 v1 = _mm_add_ps(z, _mm_loadu_ps(src + i + 4));
        __m128 v2 = _mm_add_ps(z, _mm_loadu_ps(src + i + 8));
        __m128 v3 = _mm_add_ps(z, _mm_loadu_ps(src + i + 12));
        v0 = _mm_max_ps(v_lo, _mm_min_ps(v_hi, v0));
        v1 = _mm_max_ps(v_lo, _mm_min_ps(v_hi, v1));
        v2 = _mm_max_ps(v_lo, _mm_min_ps(v_hi, v2));
        v3 = _mm_max_ps(v_lo, _mm_min_ps(v_hi, v3));
        _mm_storeu_ps(dst + i,      v0);
        _mm_storeu_ps(dst + i + 4,  v1);
        _mm_storeu_ps(dst + i + 8,  v2);
        _mm_storeu_ps(dst + i + 12, v3);
    }
    for (; i + 8 <= count; i += 8) {
        __m128 v0 = _mm_add_ps(z, _mm_loadu_ps(src + i));
        __m128 v1 = _mm_add_ps(z, _mm_loadu_ps(src + i + 4));
        v0 = _mm_max_ps(v_lo, _mm_min_ps(v_hi, v0));
        v1 = _mm_max_ps(v_lo, _mm_min_ps(v_hi, v1));
        _mm_storeu_ps(dst + i,     v0);
        _mm_storeu_ps(dst + i + 4, v1);
    }
    for (; i + 4 <= count; i += 4) {
        __m128 v = _mm_add_ps(z, _mm_loadu_ps(src + i));
        v = _mm_max_ps(v_lo, _mm_min_ps(v_hi, v));
        _mm_storeu_ps(dst + i, v);
    }
#elif AUDIO_NEON
    const float32x4_t z    = vdupq_n_f32(0.0f);
    const float32x4_t v_hi = vdupq_n_f32(1.0f);
    const float32x4_t v_lo = vdupq_n_f32(-1.0f);
    for (; i + 16 <= count; i += 16) {
        float32x4_t v0 = vaddq_f32(z, vld1q_f32(src + i));
        float32x4_t v1 = vaddq_f32(z, vld1q_f32(src + i + 4));
        float32x4_t v2 = vaddq_f32(z, vld1q_f32(src + i + 8));
        float32x4_t v3 = vaddq_f32(z, vld1q_f32(src + i + 12));
        v0 = vbslq_f32(vcgtq_f32(v0, v_hi), v_hi, v0);
        v1 = vbslq_f32(vcgtq_f32(v1, v_hi), v_hi, v1);
        v2 = vbslq_f32(vcgtq_f32(v2, v_hi), v_hi, v2);
        v3 = vbslq_f32(vcgtq_f32(v3, v_hi), v_hi, v3);
        v0 = vbslq_f32(vcltq_f32(v0, v_lo), v_lo, v0);
        v1 = vbslq_f32(vcltq_f32(v1, v_lo), v_lo, v1);
        v2 = vbslq_f32(vcltq_f32(v2, v_lo), v_lo, v2);
        v3 = vbslq_f32(vcltq_f32(v3, v_lo), v_lo, v3);
        vst1q_f32(dst + i,      v0);
        vst1q_f32(dst + i + 4,  v1);
        vst1q_f32(dst + i + 8,  v2);
        vst1q_f32(dst + i + 12, v3);
    }
    for (; i + 8 <= count; i += 8) {
        float32x4_t v0 = vaddq_f32(z, vld1q_f32(src + i));
        float32x4_t v1 = vaddq_f32(z, vld1q_f32(src + i + 4));
        v0 = vbslq_f32(vcgtq_f32(v0, v_hi), v_hi, v0);
        v1 = vbslq_f32(vcgtq_f32(v1, v_hi), v_hi, v1);
        v0 = vbslq_f32(vcltq_f32(v0, v_lo), v_lo, v0);
        v1 = vbslq_f32(vcltq_f32(v1, v_lo), v_lo, v1);
        vst1q_f32(dst + i,     v0);
        vst1q_f32(dst + i + 4, v1);
    }
    for (; i + 4 <= count; i += 4) {
        float32x4_t v = vaddq_f32(z, vld1q_f32(src + i));
        v = vbslq_f32(vcgtq_f32(v, v_hi), v_hi, v);
        v = vbslq_f32(vcltq_f32(v, v_lo), v_lo, v);
        vst1q_f32(dst + i, v);
    }
#endif
    for (; i < count; i++) {
        float v = 0.0f + src[i];
        if (v > 1.0f) v = 1.0f;
        if (v < -1.0f) v = -1.0f;
        dst[i] = v;
    }
}

/* Fused last-port accumulate + clamp: clamp(acc[i] + src[i]) in one pass. */
static void audio_accumulate_clamped_f32_fast(float* acc, const float* src, u32 count)
{
    u32 i = 0;
#if defined(__AVX2__)
    const __m256 v_hi = _mm256_set1_ps(1.0f);
    const __m256 v_lo = _mm256_set1_ps(-1.0f);
    for (; i + 32 <= count; i += 32) {
        __m256 v0 = _mm256_add_ps(_mm256_loadu_ps(acc + i),      _mm256_loadu_ps(src + i));
        __m256 v1 = _mm256_add_ps(_mm256_loadu_ps(acc + i + 8),  _mm256_loadu_ps(src + i + 8));
        __m256 v2 = _mm256_add_ps(_mm256_loadu_ps(acc + i + 16), _mm256_loadu_ps(src + i + 16));
        __m256 v3 = _mm256_add_ps(_mm256_loadu_ps(acc + i + 24), _mm256_loadu_ps(src + i + 24));
        v0 = _mm256_max_ps(v_lo, _mm256_min_ps(v_hi, v0));
        v1 = _mm256_max_ps(v_lo, _mm256_min_ps(v_hi, v1));
        v2 = _mm256_max_ps(v_lo, _mm256_min_ps(v_hi, v2));
        v3 = _mm256_max_ps(v_lo, _mm256_min_ps(v_hi, v3));
        _mm256_storeu_ps(acc + i,      v0);
        _mm256_storeu_ps(acc + i + 8,  v1);
        _mm256_storeu_ps(acc + i + 16, v2);
        _mm256_storeu_ps(acc + i + 24, v3);
    }
    for (; i + 16 <= count; i += 16) {
        __m256 v0 = _mm256_add_ps(_mm256_loadu_ps(acc + i),     _mm256_loadu_ps(src + i));
        __m256 v1 = _mm256_add_ps(_mm256_loadu_ps(acc + i + 8), _mm256_loadu_ps(src + i + 8));
        v0 = _mm256_max_ps(v_lo, _mm256_min_ps(v_hi, v0));
        v1 = _mm256_max_ps(v_lo, _mm256_min_ps(v_hi, v1));
        _mm256_storeu_ps(acc + i,     v0);
        _mm256_storeu_ps(acc + i + 8, v1);
    }
    for (; i + 8 <= count; i += 8) {
        __m256 v = _mm256_add_ps(_mm256_loadu_ps(acc + i), _mm256_loadu_ps(src + i));
        v = _mm256_max_ps(v_lo, _mm256_min_ps(v_hi, v));
        _mm256_storeu_ps(acc + i, v);
    }
#elif defined(__SSE2__)
    const __m128 v_hi = _mm_set1_ps(1.0f);
    const __m128 v_lo = _mm_set1_ps(-1.0f);
    for (; i + 16 <= count; i += 16) {
        __m128 v0 = _mm_add_ps(_mm_loadu_ps(acc + i),      _mm_loadu_ps(src + i));
        __m128 v1 = _mm_add_ps(_mm_loadu_ps(acc + i + 4),  _mm_loadu_ps(src + i + 4));
        __m128 v2 = _mm_add_ps(_mm_loadu_ps(acc + i + 8),  _mm_loadu_ps(src + i + 8));
        __m128 v3 = _mm_add_ps(_mm_loadu_ps(acc + i + 12), _mm_loadu_ps(src + i + 12));
        v0 = _mm_max_ps(v_lo, _mm_min_ps(v_hi, v0));
        v1 = _mm_max_ps(v_lo, _mm_min_ps(v_hi, v1));
        v2 = _mm_max_ps(v_lo, _mm_min_ps(v_hi, v2));
        v3 = _mm_max_ps(v_lo, _mm_min_ps(v_hi, v3));
        _mm_storeu_ps(acc + i,      v0);
        _mm_storeu_ps(acc + i + 4,  v1);
        _mm_storeu_ps(acc + i + 8,  v2);
        _mm_storeu_ps(acc + i + 12, v3);
    }
    for (; i + 8 <= count; i += 8) {
        __m128 v0 = _mm_add_ps(_mm_loadu_ps(acc + i),     _mm_loadu_ps(src + i));
        __m128 v1 = _mm_add_ps(_mm_loadu_ps(acc + i + 4), _mm_loadu_ps(src + i + 4));
        v0 = _mm_max_ps(v_lo, _mm_min_ps(v_hi, v0));
        v1 = _mm_max_ps(v_lo, _mm_min_ps(v_hi, v1));
        _mm_storeu_ps(acc + i,     v0);
        _mm_storeu_ps(acc + i + 4, v1);
    }
    for (; i + 4 <= count; i += 4) {
        __m128 v = _mm_add_ps(_mm_loadu_ps(acc + i), _mm_loadu_ps(src + i));
        v = _mm_max_ps(v_lo, _mm_min_ps(v_hi, v));
        _mm_storeu_ps(acc + i, v);
    }
#elif AUDIO_NEON
    const float32x4_t v_hi = vdupq_n_f32(1.0f);
    const float32x4_t v_lo = vdupq_n_f32(-1.0f);
    for (; i + 16 <= count; i += 16) {
        float32x4_t v0 = vaddq_f32(vld1q_f32(acc + i),      vld1q_f32(src + i));
        float32x4_t v1 = vaddq_f32(vld1q_f32(acc + i + 4),  vld1q_f32(src + i + 4));
        float32x4_t v2 = vaddq_f32(vld1q_f32(acc + i + 8),  vld1q_f32(src + i + 8));
        float32x4_t v3 = vaddq_f32(vld1q_f32(acc + i + 12), vld1q_f32(src + i + 12));
        v0 = vbslq_f32(vcgtq_f32(v0, v_hi), v_hi, v0);
        v1 = vbslq_f32(vcgtq_f32(v1, v_hi), v_hi, v1);
        v2 = vbslq_f32(vcgtq_f32(v2, v_hi), v_hi, v2);
        v3 = vbslq_f32(vcgtq_f32(v3, v_hi), v_hi, v3);
        v0 = vbslq_f32(vcltq_f32(v0, v_lo), v_lo, v0);
        v1 = vbslq_f32(vcltq_f32(v1, v_lo), v_lo, v1);
        v2 = vbslq_f32(vcltq_f32(v2, v_lo), v_lo, v2);
        v3 = vbslq_f32(vcltq_f32(v3, v_lo), v_lo, v3);
        vst1q_f32(acc + i,      v0);
        vst1q_f32(acc + i + 4,  v1);
        vst1q_f32(acc + i + 8,  v2);
        vst1q_f32(acc + i + 12, v3);
    }
    for (; i + 8 <= count; i += 8) {
        float32x4_t v0 = vaddq_f32(vld1q_f32(acc + i),     vld1q_f32(src + i));
        float32x4_t v1 = vaddq_f32(vld1q_f32(acc + i + 4), vld1q_f32(src + i + 4));
        v0 = vbslq_f32(vcgtq_f32(v0, v_hi), v_hi, v0);
        v1 = vbslq_f32(vcgtq_f32(v1, v_hi), v_hi, v1);
        v0 = vbslq_f32(vcltq_f32(v0, v_lo), v_lo, v0);
        v1 = vbslq_f32(vcltq_f32(v1, v_lo), v_lo, v1);
        vst1q_f32(acc + i,     v0);
        vst1q_f32(acc + i + 4, v1);
    }
    for (; i + 4 <= count; i += 4) {
        float32x4_t v = vaddq_f32(vld1q_f32(acc + i), vld1q_f32(src + i));
        v = vbslq_f32(vcgtq_f32(v, v_hi), v_hi, v);
        v = vbslq_f32(vcltq_f32(v, v_lo), v_lo, v);
        vst1q_f32(acc + i, v);
    }
#endif
    for (; i < count; i++) {
        float v = acc[i] + src[i];
        if (v > 1.0f) v = 1.0f;
        if (v < -1.0f) v = -1.0f;
        acc[i] = v;
    }
}

typedef struct { double dot; double eb; } AudioDotEnergy;

static inline AudioDotEnergy audio_dot_energy_f32_d_ret(const float* a, const float* b, u32 n)
{
    u32 i = 0;
#if defined(__AVX2__)
    __m256d vc = _mm256_setzero_pd();
    __m256d ve = _mm256_setzero_pd();
    for (; i + 8 <= n; i += 8) {
        __m256 fa = _mm256_loadu_ps(a + i);
        __m256 fb = _mm256_loadu_ps(b + i);
        __m256d da0 = _mm256_cvtps_pd(_mm256_castps256_ps128(fa));
        __m256d db0 = _mm256_cvtps_pd(_mm256_castps256_ps128(fb));
        __m256d da1 = _mm256_cvtps_pd(_mm256_extractf128_ps(fa, 1));
        __m256d db1 = _mm256_cvtps_pd(_mm256_extractf128_ps(fb, 1));
        vc = _mm256_add_pd(vc, _mm256_mul_pd(da0, db0));
        ve = _mm256_add_pd(ve, _mm256_mul_pd(db0, db0));
        vc = _mm256_add_pd(vc, _mm256_mul_pd(da1, db1));
        ve = _mm256_add_pd(ve, _mm256_mul_pd(db1, db1));
    }
    __m128d c128 = _mm_add_pd(_mm256_castpd256_pd128(vc), _mm256_extractf128_pd(vc, 1));
    __m128d e128 = _mm_add_pd(_mm256_castpd256_pd128(ve), _mm256_extractf128_pd(ve, 1));
    c128 = _mm_add_sd(c128, _mm_unpackhi_pd(c128, c128));
    e128 = _mm_add_sd(e128, _mm_unpackhi_pd(e128, e128));
    double c = _mm_cvtsd_f64(c128);
    double e = _mm_cvtsd_f64(e128);
#elif defined(__SSE2__)
    __m128d vc0 = _mm_setzero_pd(), vc1 = _mm_setzero_pd();
    __m128d ve0 = _mm_setzero_pd(), ve1 = _mm_setzero_pd();
    for (; i + 4 <= n; i += 4) {
        __m128 fa = _mm_loadu_ps(a + i);
        __m128 fb = _mm_loadu_ps(b + i);
        __m128d da0 = _mm_cvtps_pd(fa);
        __m128d db0 = _mm_cvtps_pd(fb);
        __m128d da1 = _mm_cvtps_pd(_mm_movehl_ps(fa, fa));
        __m128d db1 = _mm_cvtps_pd(_mm_movehl_ps(fb, fb));
        vc0 = _mm_add_pd(vc0, _mm_mul_pd(da0, db0));
        ve0 = _mm_add_pd(ve0, _mm_mul_pd(db0, db0));
        vc1 = _mm_add_pd(vc1, _mm_mul_pd(da1, db1));
        ve1 = _mm_add_pd(ve1, _mm_mul_pd(db1, db1));
    }
    vc0 = _mm_add_pd(vc0, vc1);
    ve0 = _mm_add_pd(ve0, ve1);
    vc0 = _mm_add_sd(vc0, _mm_unpackhi_pd(vc0, vc0));
    ve0 = _mm_add_sd(ve0, _mm_unpackhi_pd(ve0, ve0));
    double c = _mm_cvtsd_f64(vc0);
    double e = _mm_cvtsd_f64(ve0);
#elif AUDIO_NEON
    float64x2_t vc = vdupq_n_f64(0.0);
    float64x2_t ve = vdupq_n_f64(0.0);
    for (; i + 4 <= n; i += 4) {
        const float32x4_t fa = vld1q_f32(a + i);
        const float32x4_t fb = vld1q_f32(b + i);
        const float64x2_t da0 = vcvt_f64_f32(vget_low_f32(fa));
        const float64x2_t db0 = vcvt_f64_f32(vget_low_f32(fb));
        const float64x2_t da1 = vcvt_f64_f32(vget_high_f32(fa));
        const float64x2_t db1 = vcvt_f64_f32(vget_high_f32(fb));
        vc = vaddq_f64(vc, vmulq_f64(da0, db0));
        ve = vaddq_f64(ve, vmulq_f64(db0, db0));
        vc = vaddq_f64(vc, vmulq_f64(da1, db1));
        ve = vaddq_f64(ve, vmulq_f64(db1, db1));
    }
    double c = vaddvq_f64(vc);
    double e = vaddvq_f64(ve);
#else
    double c = 0.0, e = 0.0;
#endif
    for (; i < n; i++) {
        c += (double)a[i] * (double)b[i];
        e += (double)b[i] * (double)b[i];
    }
    AudioDotEnergy r = { c, e };
    return r;
}

static AUDIO_UNUSED inline void audio_dot_energy_f32_d(const float* a, const float* b, u32 n,
                                                       double* out_dot, double* out_eb)
{
    const AudioDotEnergy r = audio_dot_energy_f32_d_ret(a, b, n);
    *out_dot = r.dot;
    *out_eb  = r.eb;
}

static inline AudioDotEnergy audio_dot_energy_stride2_stereo_d_ret(const float* a, const float* b,
                                                                   int n_pairs)
{
    int i = 0;
#if defined(__AVX2__)
    __m256d vc = _mm256_setzero_pd();
    __m256d ve = _mm256_setzero_pd();
    for (; i + 2 <= n_pairs; i += 2) {
        /* Select every second stereo frame (stride 2): frames at i*4 and
         * i*4 + 4, matching the SSE2/scalar pass exactly. */
        const __m128 fa = _mm_castpd_ps(_mm_unpacklo_pd(
            _mm_load_sd((const double*)(const void*)(a + i * 4)),
            _mm_load_sd((const double*)(const void*)(a + i * 4 + 4))));
        const __m128 fb = _mm_castpd_ps(_mm_unpacklo_pd(
            _mm_load_sd((const double*)(const void*)(b + i * 4)),
            _mm_load_sd((const double*)(const void*)(b + i * 4 + 4))));
        __m256d da = _mm256_cvtps_pd(fa);
        __m256d db = _mm256_cvtps_pd(fb);
        vc = _mm256_add_pd(vc, _mm256_mul_pd(da, db));
        ve = _mm256_add_pd(ve, _mm256_mul_pd(db, db));
    }
    __m128d c128 = _mm_add_pd(_mm256_castpd256_pd128(vc), _mm256_extractf128_pd(vc, 1));
    __m128d e128 = _mm_add_pd(_mm256_castpd256_pd128(ve), _mm256_extractf128_pd(ve, 1));
    c128 = _mm_add_sd(c128, _mm_unpackhi_pd(c128, c128));
    e128 = _mm_add_sd(e128, _mm_unpackhi_pd(e128, e128));
    double c = _mm_cvtsd_f64(c128);
    double e = _mm_cvtsd_f64(e128);
#elif defined(__SSE2__)
    __m128d vc = _mm_setzero_pd();
    __m128d ve = _mm_setzero_pd();
    for (; i < n_pairs; i++) {
        __m128d da = _mm_cvtps_pd(_mm_castpd_ps(_mm_load_sd((const double*)(const void*)(a + i * 4))));
        __m128d db = _mm_cvtps_pd(_mm_castpd_ps(_mm_load_sd((const double*)(const void*)(b + i * 4))));
        vc = _mm_add_pd(vc, _mm_mul_pd(da, db));
        ve = _mm_add_pd(ve, _mm_mul_pd(db, db));
    }
    vc = _mm_add_sd(vc, _mm_unpackhi_pd(vc, vc));
    ve = _mm_add_sd(ve, _mm_unpackhi_pd(ve, ve));
    double c = _mm_cvtsd_f64(vc);
    double e = _mm_cvtsd_f64(ve);
#elif AUDIO_NEON
    float64x2_t vc = vdupq_n_f64(0.0);
    float64x2_t ve = vdupq_n_f64(0.0);
    for (; i + 2 <= n_pairs; i += 2) {
        /* Select every second stereo frame (stride 2): frames at i*4 and
         * i*4 + 4, matching the SSE2/scalar pass exactly. */
        const float32x2_t a0 = vld1_f32(a + i * 4);
        const float32x2_t b0 = vld1_f32(b + i * 4);
        const float32x2_t a1 = vld1_f32(a + i * 4 + 4);
        const float32x2_t b1 = vld1_f32(b + i * 4 + 4);
        const float64x2_t da0 = vcvt_f64_f32(a0);
        const float64x2_t db0 = vcvt_f64_f32(b0);
        const float64x2_t da1 = vcvt_f64_f32(a1);
        const float64x2_t db1 = vcvt_f64_f32(b1);
        vc = vaddq_f64(vc, vmulq_f64(da0, db0));
        ve = vaddq_f64(ve, vmulq_f64(db0, db0));
        vc = vaddq_f64(vc, vmulq_f64(da1, db1));
        ve = vaddq_f64(ve, vmulq_f64(db1, db1));
    }
    double c = vaddvq_f64(vc);
    double e = vaddvq_f64(ve);
#else
    double c = 0.0, e = 0.0;
#endif
    for (; i < n_pairs; i++) {
        c += (double)a[i * 4] * (double)b[i * 4] + (double)a[i * 4 + 1] * (double)b[i * 4 + 1];
        e += (double)b[i * 4] * (double)b[i * 4] + (double)b[i * 4 + 1] * (double)b[i * 4 + 1];
    }
    AudioDotEnergy r = { c, e };
    return r;
}

static AUDIO_UNUSED inline void audio_dot_energy_stride2_stereo_d(const float* a, const float* b,
                                                                  int n_pairs,
                                                                  double* out_dot, double* out_eb)
{
    const AudioDotEnergy r = audio_dot_energy_stride2_stereo_d_ret(a, b, n_pairs);
    *out_dot = r.dot;
    *out_eb  = r.eb;
}

/* Only candidates that survive the squared-correlation filter need the
 * expensive normalised score (and sqrt); keep that tail out of line so the
 * reject path inlines cheaply into every search loop. */
static AUDIO_NOINLINE float audio_nc_score(double c, double e, double et, float bestc)
{
    const float nc = (float)(c / sqrt(e * et));
    return nc > bestc ? nc : bestc;
}
/* Returns the improved correlation (strictly > bestc) or bestc unchanged.
 * Returning the value avoids an address-taken local at every search step. */
static inline float audio_nc_better(double c, double e, double et, float bestc)
{
    if (e <= 1e-12) return (0.0f > bestc) ? 0.0f : bestc;
    const double b = (double)bestc;
    if (b > 0.0) {
        if (c <= 0.0) return bestc;
        const double bm = b > 1e-6 ? b - 1e-6 : 0.0;
        if (c * c < bm * bm * (e * et)) return bestc;
    } else if (b == 0.0 && c < 0.0) {
        return bestc;
    }
    return audio_nc_score(c, e, et, bestc);
}

/* v60 elastic consumption: a port that was playing (non-zero blocks recently) whose
 * block at the read index is still all-zero means the guest producer (brbDriver +
 * its SPURS mix workload) has not written it yet. On a PS3 that never happens; here
 * a busy frame can delay the producer a few ms, and the firmware-style clear made
 * the late block play as a hole = the "stuttering" audio. The mixer now waits for
 * it (bounded, only while the device has slack queued). */
static int s_port_recent[CELL_AUDIO_PORT_MAX];
static unsigned long long s_n_late_waits, s_n_late_gaps, s_late_wait_us;

/* v145 AUDIO_PLC (default 1; 0 = off): hole concealment. play144's [FREEZE] dumps at every hole streak show the
 * PPU side of the sound engine idle/waiting and the SPU mixer (inst1 w3) busy: in the heaviest moments the mixer
 * simply runs below real time (up to 27% silent per 5 s), so some holes cannot be avoided yet. A hole used to be a
 * hard cut to silence and a hard restart = the crackle. Now the first missing block of a port replays its last
 * good block TIME-REVERSED (starts on the exact last sample -> no step) with a fade to zero, further missing blocks
 * are silent, and the first good block after a hole fades in over 64 samples. Holes become soft dips. */
/* v147: PLC history = last 4 delivered blocks (stereo). AUDIO_PLC_MODE selects the concealment:
 *   3 (default) block repeat: ONE long stretch (>= 384 frames, 8..20 ms) of already-played audio, picked by
 *     waveform match at the join, is played again in place of the missing block (WSOLA-style time stretch);
 *     full level for 2 missing blocks, faded out over the 3rd, silence after; raised-cosine 128-frame
 *     crossfade into the next delivered block. No short periods are ever looped.
 *   2 v146 pitch-period loop (40..480 frames looped). play146: ROOT CAUSE of the "8-bit/arcade" sound -- in
 *     fights 20-30 holes/s, each filled by a 1..10 ms period looped at full level = a buzzy square-ish tone
 *     over ~10-16% of the output. Kept only for A/B.
 *   1 v145 time-reversed fade + 64-frame fade-in.
 * AUDIO_PLC=0 still turns concealment off entirely. */
#define PLC_HB 4
static AUDIO_ALIGN64 float s_plc_hist[CELL_AUDIO_PORT_MAX][CELL_AUDIO_BLOCK_SAMPLES * 2 * PLC_HB];
static u8  s_plc_head[CELL_AUDIO_PORT_MAX];  /* next history ring slot to write */
static AUDIO_ALIGN64 float s_plc_lin[CELL_AUDIO_BLOCK_SAMPLES * 2 * PLC_HB];
static u32 s_plc_L[CELL_AUDIO_PORT_MAX], s_plc_pos[CELL_AUDIO_PORT_MAX];
static float s_plc_dc[CELL_AUDIO_PORT_MAX][2];
static AUDIO_ALIGN64 float s_port_tmp[CELL_AUDIO_PORT_MAX][CELL_AUDIO_BLOCK_SAMPLES * 2];
static int s_plc_run[CELL_AUDIO_PORT_MAX], s_plc_have[CELL_AUDIO_PORT_MAX];
static unsigned long long s_n_plc_conceal, s_n_plc_fadein;
static AUDIO_ALIGN64 float s_plc3_xf_lut[128];
static int   s_plc3_xf_init = 0;

/* PLC history is a 4-block ring so delivering a normal block only copies the
 * new 2 KB block instead of memmoving the whole 8 KB history window.  The
 * linear view is materialized only on the rare concealment/fade-in paths. */
#define PLC_RING_MASK (PLC_HB - 1u)
static inline float* audio_plc_tail_slot(int p)
{
    return s_plc_hist[p] + (size_t)(s_plc_head[p] & PLC_RING_MASK) *
                            (CELL_AUDIO_BLOCK_SAMPLES * 2u);
}
static inline void audio_plc_commit_slot(int p)
{
    s_plc_head[p] = (u8)((s_plc_head[p] + 1u) & PLC_RING_MASK);
}
static inline void audio_plc_append_block(int p, const float* blk)
{
    memcpy(audio_plc_tail_slot(p), blk,
           CELL_AUDIO_BLOCK_SAMPLES * 2u * sizeof(float));
    audio_plc_commit_slot(p);
}
static inline float* audio_plc_linear(int p)
{
    const u32 per = CELL_AUDIO_BLOCK_SAMPLES * 2u;
    const u32 h = s_plc_head[p] & PLC_RING_MASK;
    const float* ring = s_plc_hist[p];
    if (h == 0u) {
        memcpy(s_plc_lin, ring, (size_t)(PLC_HB * per) * sizeof(float));
    } else {
        const u32 tail_blocks = PLC_HB - h;
        memcpy(s_plc_lin, ring + (size_t)h * per,
               (size_t)(tail_blocks * per) * sizeof(float));
        memcpy(s_plc_lin + (size_t)tail_blocks * per, ring,
               (size_t)(h * per) * sizeof(float));
    }
    return s_plc_lin;
}

static PPU_MEM_NOINLINE const float* audio_plc3_xf_lut(void)
{
    if (__builtin_expect(!s_plc3_xf_init, 0)) {
        for (u32 s = 0; s < 128; s++)
            s_plc3_xf_lut[s] = 0.5f - 0.5f * (float)cos(3.14159265358979 * ((double)s + 0.5) / 128.0);
        s_plc3_xf_init = 1;
    }
    return s_plc3_xf_lut;
}
static PPU_MEM_NOINLINE int audio_plc_on_resolve(int* cache)
{
    const char* e = getenv("AUDIO_PLC");
    const int on = (e && *e == '0') ? 0 : 1;
    *cache = on;
    return on;
}
static inline int audio_plc_on(void)
{
    static int on = -1;
    if (__builtin_expect(on < 0, 0)) return audio_plc_on_resolve(&on);
    return on;
}
static PPU_MEM_NOINLINE int audio_plc_mode_resolve(int* cache)
{
    const char* e = getenv("AUDIO_PLC_MODE"); int m = e ? atoi(e) : 3; if (m < 1 || m > 3) m = 3;
    *cache = m;
    fprintf(stderr, "[audio] v147 PLC %s, mode %d (%s)\n", audio_plc_on() ? "on" : "OFF", m,
            m == 3 ? "block repeat + crossfade" : m == 2 ? "v146 pitch loop" : "v145 reverse fade");
    return m;
}
static inline int audio_plc_mode(void)
{
    static int m = -1;
    if (__builtin_expect(m < 0, 0)) return audio_plc_mode_resolve(&m);
    return m;
}
/* Diagnostics opt-in; cached once on the mixer thread (no getenv in hot loops). */
static PPU_MEM_NOINLINE int audio_peak_diag_resolve(int* cache)
{
    const int on = getenv("AUDIO_PEAK") ? 1 : 0;
    *cache = on;
    return on;
}
static inline int audio_peak_diag_on(void)
{
    static int on = -1;
    if (__builtin_expect(on < 0, 0)) return audio_peak_diag_resolve(&on);
    return on;
}
static PPU_MEM_NOINLINE int audio_rate_resolve(int* cache)
{
    const int on = getenv("AUDIO_RATE") ? 1 : 0;
    *cache = on;
    return on;
}
static inline int audio_rate_on(void)
{
    static int on = -1;
    if (__builtin_expect(on < 0, 0)) return audio_rate_resolve(&on);
    return on;
}
/* mode 3 gain at t blocks into a gap: 1 for the first 2 blocks, linear fade over the 3rd */
static inline float plc3_gain(float t) { return t < 2.0f ? 1.0f : (t >= 3.0f ? 0.0f : 3.0f - t); }

/* v138 consumption lag (ABX 0x20; AUDIO_LAG_BLOCKS, default 2): the read index published to the guest advances
 * exactly as before, but the mixer consumes (reads, clears) the block that is LAG blocks BEHIND it. The guest
 * keeps writing relative to the published index, so every block gets LAG more periods (5.33 ms each) before it
 * is played. play137: in heavy scenes the producer delivered ~187 blocks/s (= real time) but often a few ms late
 * at the moment of consumption -> up to 268 "late holes" per 5 s. Costs LAG x 5.33 ms of latency. */
static PPU_MEM_NOINLINE int audio_lag_resolve(int* cache)
{
    const char* e = getenv("AUDIO_LAG_BLOCKS");
    int lag = e ? atoi(e) : 2;
    if (lag < 0) lag = 0;
    if (lag > 4) lag = 4;
    e = getenv("AUDIO_LAG_ON");
    const int v = (e && *e == '1') ? lag : 0;   /* v139: off by default; ABX 0x20 is eager mode now */
    *cache = v;
    return v;
}
static inline u32 audio_lag_blocks(void)
{
    extern volatile int g_abx;
    static int cached = -1;
    if (__builtin_expect(cached < 0, 0)) return (u32)audio_lag_resolve(&cached);
    (void)g_abx;
    return (u32)cached;
}
/* All valid PS3 port ring sizes (8/16/32 blocks) are powers of two, so the
 * hot-path modulo becomes a mask; keep the general modulo as a safe fallback. */
static inline u32 audio_idx_mod(u64 v, u32 nblock)
{
    if (__builtin_expect(nblock && (nblock & (nblock - 1u)) == 0u, 1))
        return (u32)(v & (u64)(nblock - 1u));
    return (u32)(v % nblock);
}
static inline u32 audio_cons_block_lag(const AudioPortSlot* port, u32 nblock, u32 lag)
{
    if (__builtin_expect(nblock && (nblock & (nblock - 1u)) == 0u, 1)) {
        const u32 mask = nblock - 1u;
        return (u32)((port->read_index + (u64)(nblock - (lag & mask))) & (u64)mask);
    }
    const u32 l = lag % nblock;
    return (u32)((port->read_index + nblock - l) % nblock);
}

/* Single-pass SIMD classification, packed result: bit 0 = all floats are
 * +0.0 or -0.0 (empty/consumed), bit 1 = all words equal the unwritten BE
 * sentinel (0x80u). Early-outs on the first nonzero sample. */
static int audio_block_classify_bits_scan(const float* src, u32 nfloats)
{
    const u32* w = (const u32*)src;
    u32 i = 0;
    u32 not_sent = 0;
#if defined(__AVX2__)
    const __m256i v_sent     = _mm256_set1_epi32((int)AUDIO_BE_NEG_ZERO_U32);
    const __m256i v_nz_mask  = _mm256_set1_epi32((int)~AUDIO_BE_NEG_ZERO_U32);
    /* Valid words only carry the sentinel bit, so AND-ing all vectors keeps
     * that bit in every lane iff every word is the sentinel (-0.0) value. */
    __m256i v_and = v_sent;
    /* Typical blocks are non-silent: probe one vector first so the common
     * early-out costs a single load instead of a 16-float pair. */
    if (i + 8 <= nfloats) {
        __m256i v = _mm256_loadu_si256((const __m256i*)(w + i));
        if (!_mm256_testz_si256(v, v_nz_mask))
            return 0;
        v_and = _mm256_and_si256(v_and, v);
        i += 8;
    }
    for (; i + 32 <= nfloats; i += 32) {
        __m256i v0 = _mm256_loadu_si256((const __m256i*)(w + i));
        __m256i v1 = _mm256_loadu_si256((const __m256i*)(w + i + 8));
        __m256i v2 = _mm256_loadu_si256((const __m256i*)(w + i + 16));
        __m256i v3 = _mm256_loadu_si256((const __m256i*)(w + i + 24));
        if (!_mm256_testz_si256(_mm256_or_si256(_mm256_or_si256(v0, v1),
                                                _mm256_or_si256(v2, v3)), v_nz_mask))
            return 0;
        v_and = _mm256_and_si256(v_and,
                    _mm256_and_si256(_mm256_and_si256(v0, v1),
                                     _mm256_and_si256(v2, v3)));
    }
    for (; i + 8 <= nfloats; i += 8) {
        __m256i v = _mm256_loadu_si256((const __m256i*)(w + i));
        if (!_mm256_testz_si256(v, v_nz_mask))
            return 0;
        v_and = _mm256_and_si256(v_and, v);
    }
    not_sent = (u32)(_mm256_movemask_epi8(_mm256_cmpeq_epi32(v_and, v_sent)) != -1);
#elif defined(__SSE4_1__)
    const __m128i v_sent     = _mm_set1_epi32((int)AUDIO_BE_NEG_ZERO_U32);
    const __m128i v_nz_mask  = _mm_set1_epi32((int)~AUDIO_BE_NEG_ZERO_U32);
    __m128i v_and = v_sent;
    if (i + 4 <= nfloats) {
        __m128i v = _mm_loadu_si128((const __m128i*)(w + i));
        if (!_mm_testz_si128(v, v_nz_mask))
            return 0;
        v_and = _mm_and_si128(v_and, v);
        i += 4;
    }
    for (; i + 16 <= nfloats; i += 16) {
        __m128i v0 = _mm_loadu_si128((const __m128i*)(w + i));
        __m128i v1 = _mm_loadu_si128((const __m128i*)(w + i + 4));
        __m128i v2 = _mm_loadu_si128((const __m128i*)(w + i + 8));
        __m128i v3 = _mm_loadu_si128((const __m128i*)(w + i + 12));
        if (!_mm_testz_si128(_mm_or_si128(_mm_or_si128(v0, v1),
                                          _mm_or_si128(v2, v3)), v_nz_mask))
            return 0;
        v_and = _mm_and_si128(v_and,
                    _mm_and_si128(_mm_and_si128(v0, v1),
                                  _mm_and_si128(v2, v3)));
    }
    for (; i + 4 <= nfloats; i += 4) {
        __m128i v = _mm_loadu_si128((const __m128i*)(w + i));
        if (!_mm_testz_si128(v, v_nz_mask))
            return 0;
        v_and = _mm_and_si128(v_and, v);
    }
    not_sent = (u32)(_mm_movemask_epi8(_mm_cmpeq_epi32(v_and, v_sent)) != 0xFFFF);
#elif defined(__SSE2__)
    const __m128i v_sent     = _mm_set1_epi32((int)AUDIO_BE_NEG_ZERO_U32);
    const __m128i v_nz_mask  = _mm_set1_epi32((int)~AUDIO_BE_NEG_ZERO_U32);
    const __m128i v_zero     = _mm_setzero_si128();
    __m128i v_and = v_sent;
    if (i + 4 <= nfloats) {
        __m128i v = _mm_loadu_si128((const __m128i*)(w + i));
        if (_mm_movemask_epi8(_mm_cmpeq_epi32(_mm_and_si128(v, v_nz_mask), v_zero)) != 0xFFFF)
            return 0;
        v_and = _mm_and_si128(v_and, v);
        i += 4;
    }
    for (; i + 16 <= nfloats; i += 16) {
        __m128i v0 = _mm_loadu_si128((const __m128i*)(w + i));
        __m128i v1 = _mm_loadu_si128((const __m128i*)(w + i + 4));
        __m128i v2 = _mm_loadu_si128((const __m128i*)(w + i + 8));
        __m128i v3 = _mm_loadu_si128((const __m128i*)(w + i + 12));
        if (_mm_movemask_epi8(_mm_cmpeq_epi32(
                _mm_and_si128(_mm_or_si128(_mm_or_si128(v0, v1),
                                           _mm_or_si128(v2, v3)), v_nz_mask), v_zero)) != 0xFFFF)
            return 0;
        v_and = _mm_and_si128(v_and,
                    _mm_and_si128(_mm_and_si128(v0, v1),
                                  _mm_and_si128(v2, v3)));
    }
    for (; i + 4 <= nfloats; i += 4) {
        __m128i v = _mm_loadu_si128((const __m128i*)(w + i));
        if (_mm_movemask_epi8(_mm_cmpeq_epi32(_mm_and_si128(v, v_nz_mask), v_zero)) != 0xFFFF)
            return 0;
        v_and = _mm_and_si128(v_and, v);
    }
    not_sent = (u32)(_mm_movemask_epi8(_mm_cmpeq_epi32(v_and, v_sent)) != 0xFFFF);
#elif AUDIO_NEON
    const uint32x4_t v_sent    = vdupq_n_u32(AUDIO_BE_NEG_ZERO_U32);
    const uint32x4_t v_nz_mask = vdupq_n_u32(~AUDIO_BE_NEG_ZERO_U32);
    uint32x4_t v_and = v_sent;
    if (i + 4 <= nfloats) {
        const uint32x4_t v = vld1q_u32(w + i);
        if (vmaxvq_u32(vandq_u32(v, v_nz_mask)) != 0) return 0;
        v_and = vandq_u32(v_and, v);
        i += 4;
    }
    for (; i + 16 <= nfloats; i += 16) {
        const uint32x4_t v0 = vld1q_u32(w + i);
        const uint32x4_t v1 = vld1q_u32(w + i + 4);
        const uint32x4_t v2 = vld1q_u32(w + i + 8);
        const uint32x4_t v3 = vld1q_u32(w + i + 12);
        if (vmaxvq_u32(vandq_u32(vorrq_u32(vorrq_u32(v0, v1),
                                           vorrq_u32(v2, v3)), v_nz_mask)) != 0)
            return 0;
        v_and = vandq_u32(v_and,
                    vandq_u32(vandq_u32(v0, v1), vandq_u32(v2, v3)));
    }
    for (; i + 4 <= nfloats; i += 4) {
        const uint32x4_t v = vld1q_u32(w + i);
        if (vmaxvq_u32(vandq_u32(v, v_nz_mask)) != 0) return 0;
        v_and = vandq_u32(v_and, v);
    }
    not_sent = (vminvq_u32(v_and) == 0);
#endif
    for (; i < nfloats; i++) {
        const u32 val = w[i];
        if (val & ~AUDIO_BE_NEG_ZERO_U32) return 0;
        not_sent |= (val ^ AUDIO_BE_NEG_ZERO_U32);
    }
    return (not_sent == 0) ? 3 : 1;
}

/* Common delivered blocks start with a real sample that carries bits outside
 * the sentinel bit; reject those with one scalar load before any SIMD scan.
 * Empty input classifies as both empty and unwritten, matching the loop. */
static AUDIO_ALWAYS_INLINE int audio_block_classify_bits(const float* src, u32 nfloats)
{
    if (__builtin_expect(nfloats &&
            (((const u32*)src)[0] & ~AUDIO_BE_NEG_ZERO_U32) != 0u, 1))
        return 0;
    return audio_block_classify_bits_scan(src, nfloats);
}

/* Compatibility wrapper for callers that only need the empty flag and the
 * optional all-sentinel flag. */
static AUDIO_UNUSED int audio_block_classify(const float* src, u32 nfloats, int* out_unwritten)
{
    const int bits = audio_block_classify_bits(src, nfloats);
    if (out_unwritten) *out_unwritten = (bits >> 1) & 1;
    return bits & 1;
}

static int audio_block_empty(const float* src, u32 nfloats)
{
    return audio_block_classify_bits(src, nfloats) & 1;
}

/* v145 AUDIO_SENTINEL (default 1; 0 = off): consumed blocks are cleared to -0.0f (BE 80 00 00 00) instead of +0.
 * Numerically silence (and -0 + x == x for a producer that accumulates), but it lets the mixer tell a block the
 * producer has NOT written yet (still all -0) from one it wrote as silence (+0). play144: holes came in runs of
 * exactly 8 blocks (= the whole port ring, 43 ms) -- once the consumer overtakes a late producer, a full ring is
 * lost. Now a missing block STALLS that port instead (read index not advanced, nothing cleared; the output is
 * concealed), so a late producer loses only the time it is late. Bounded by AUDIO_STALL_MAX blocks (default 24 =
 * 128 ms): after that the producer is taken as stopped and the port advances as before. Self-protection: 3 such
 * give-ups within 5 s (a producer that waits for +0 clears would stop dead) -> sentinel off for the session. */
static int s_sent = -1;
static int s_stall_run[CELL_AUDIO_PORT_MAX];
static unsigned long long s_n_stall, s_n_stall_giveup;
static PPU_MEM_NOINLINE int audio_sent_resolve(void)
{
    const char* e = getenv("AUDIO_SENTINEL");
    s_sent = (e && *e == '0') ? 0 : 1;
    return s_sent;
}
static inline int audio_sent_on(void)
{
    if (__builtin_expect(s_sent < 0, 0)) return audio_sent_resolve();
    return s_sent;
}
static PPU_MEM_NOINLINE int audio_stall_max(void)
{
    static int m = -1;
    if (__builtin_expect(m < 0, 0)) { const char* e = getenv("AUDIO_STALL_MAX"); m = e ? atoi(e) : 24; if (m < 0) m = 0; }
    return m;
}
static int audio_block_unwritten_scan(const float* src, u32 nfloats)
{
    const u32* w = (const u32*)src;
    u32 i = 0;
#if defined(__AVX2__)
    const __m256i v_sent = _mm256_set1_epi32((int)AUDIO_BE_NEG_ZERO_U32);
    if (i + 8 <= nfloats) {
        __m256i d = _mm256_xor_si256(_mm256_loadu_si256((const __m256i*)(w + i)), v_sent);
        if (!_mm256_testz_si256(d, d)) return 0;
        i += 8;
    }
    for (; i + 32 <= nfloats; i += 32) {
        __m256i d0 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i*)(w + i)), v_sent);
        __m256i d1 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i*)(w + i + 8)), v_sent);
        __m256i d2 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i*)(w + i + 16)), v_sent);
        __m256i d3 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i*)(w + i + 24)), v_sent);
        __m256i any = _mm256_or_si256(_mm256_or_si256(d0, d1), _mm256_or_si256(d2, d3));
        if (!_mm256_testz_si256(any, any)) return 0;
    }
    for (; i + 16 <= nfloats; i += 16) {
        __m256i d0 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i*)(w + i)), v_sent);
        __m256i d1 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i*)(w + i + 8)), v_sent);
        __m256i any = _mm256_or_si256(d0, d1);
        if (!_mm256_testz_si256(any, any)) return 0;
    }
    for (; i + 8 <= nfloats; i += 8) {
        __m256i d = _mm256_xor_si256(_mm256_loadu_si256((const __m256i*)(w + i)), v_sent);
        if (!_mm256_testz_si256(d, d)) return 0;
    }
#elif defined(__SSE4_1__)
    const __m128i v_sent = _mm_set1_epi32((int)AUDIO_BE_NEG_ZERO_U32);
    if (i + 4 <= nfloats) {
        __m128i d = _mm_xor_si128(_mm_loadu_si128((const __m128i*)(w + i)), v_sent);
        if (!_mm_testz_si128(d, d)) return 0;
        i += 4;
    }
    for (; i + 16 <= nfloats; i += 16) {
        __m128i d0 = _mm_xor_si128(_mm_loadu_si128((const __m128i*)(w + i)), v_sent);
        __m128i d1 = _mm_xor_si128(_mm_loadu_si128((const __m128i*)(w + i + 4)), v_sent);
        __m128i d2 = _mm_xor_si128(_mm_loadu_si128((const __m128i*)(w + i + 8)), v_sent);
        __m128i d3 = _mm_xor_si128(_mm_loadu_si128((const __m128i*)(w + i + 12)), v_sent);
        __m128i any = _mm_or_si128(_mm_or_si128(d0, d1), _mm_or_si128(d2, d3));
        if (!_mm_testz_si128(any, any)) return 0;
    }
    for (; i + 8 <= nfloats; i += 8) {
        __m128i d0 = _mm_xor_si128(_mm_loadu_si128((const __m128i*)(w + i)), v_sent);
        __m128i d1 = _mm_xor_si128(_mm_loadu_si128((const __m128i*)(w + i + 4)), v_sent);
        __m128i any = _mm_or_si128(d0, d1);
        if (!_mm_testz_si128(any, any)) return 0;
    }
    for (; i + 4 <= nfloats; i += 4) {
        __m128i d = _mm_xor_si128(_mm_loadu_si128((const __m128i*)(w + i)), v_sent);
        if (!_mm_testz_si128(d, d)) return 0;
    }
#elif defined(__SSE2__)
    const __m128i v_sent = _mm_set1_epi32((int)AUDIO_BE_NEG_ZERO_U32);
    const __m128i v_zero = _mm_setzero_si128();
    if (i + 4 <= nfloats) {
        __m128i v = _mm_loadu_si128((const __m128i*)(w + i));
        if (_mm_movemask_epi8(_mm_cmpeq_epi32(v, v_sent)) != 0xFFFF) return 0;
        i += 4;
    }
    for (; i + 16 <= nfloats; i += 16) {
        __m128i d0 = _mm_xor_si128(_mm_loadu_si128((const __m128i*)(w + i)), v_sent);
        __m128i d1 = _mm_xor_si128(_mm_loadu_si128((const __m128i*)(w + i + 4)), v_sent);
        __m128i d2 = _mm_xor_si128(_mm_loadu_si128((const __m128i*)(w + i + 8)), v_sent);
        __m128i d3 = _mm_xor_si128(_mm_loadu_si128((const __m128i*)(w + i + 12)), v_sent);
        __m128i any = _mm_or_si128(_mm_or_si128(d0, d1), _mm_or_si128(d2, d3));
        if (_mm_movemask_epi8(_mm_cmpeq_epi32(any, v_zero)) != 0xFFFF) return 0;
    }
    for (; i + 8 <= nfloats; i += 8) {
        __m128i d0 = _mm_xor_si128(_mm_loadu_si128((const __m128i*)(w + i)), v_sent);
        __m128i d1 = _mm_xor_si128(_mm_loadu_si128((const __m128i*)(w + i + 4)), v_sent);
        __m128i any = _mm_or_si128(d0, d1);
        if (_mm_movemask_epi8(_mm_cmpeq_epi32(any, v_zero)) != 0xFFFF) return 0;
    }
    for (; i + 4 <= nfloats; i += 4) {
        __m128i v = _mm_loadu_si128((const __m128i*)(w + i));
        if (_mm_movemask_epi8(_mm_cmpeq_epi32(v, v_sent)) != 0xFFFF) return 0;
    }
#elif AUDIO_NEON
    const uint32x4_t v_sent = vdupq_n_u32(AUDIO_BE_NEG_ZERO_U32);
    if (i + 4 <= nfloats) {
        if (vmaxvq_u32(veorq_u32(vld1q_u32(w + i), v_sent)) != 0) return 0;
        i += 4;
    }
    for (; i + 16 <= nfloats; i += 16) {
        uint32x4_t d0 = veorq_u32(vld1q_u32(w + i), v_sent);
        uint32x4_t d1 = veorq_u32(vld1q_u32(w + i + 4), v_sent);
        uint32x4_t d2 = veorq_u32(vld1q_u32(w + i + 8), v_sent);
        uint32x4_t d3 = veorq_u32(vld1q_u32(w + i + 12), v_sent);
        if (vmaxvq_u32(vorrq_u32(vorrq_u32(d0, d1), vorrq_u32(d2, d3))) != 0) return 0;
    }
    for (; i + 8 <= nfloats; i += 8) {
        uint32x4_t d0 = veorq_u32(vld1q_u32(w + i), v_sent);
        uint32x4_t d1 = veorq_u32(vld1q_u32(w + i + 4), v_sent);
        if (vmaxvq_u32(vorrq_u32(d0, d1)) != 0) return 0;
    }
    for (; i + 4 <= nfloats; i += 4) {
        if (vmaxvq_u32(veorq_u32(vld1q_u32(w + i), v_sent)) != 0) return 0;
    }
#endif
    for (; i < nfloats; i++) if (w[i] != AUDIO_BE_NEG_ZERO_U32) return 0;
    return 1;
}

/* Delivered blocks almost always differ from the sentinel in the first word;
 * avoid an out-of-line SIMD scan on the sentinel-on hot path. */
static AUDIO_ALWAYS_INLINE int audio_block_unwritten(const float* src, u32 nfloats)
{
    if (__builtin_expect(nfloats &&
            ((const u32*)src)[0] != AUDIO_BE_NEG_ZERO_U32, 1))
        return 0;
    return audio_block_unwritten_scan(src, nfloats);
}
/* "the producer has not delivered this block": exact with the sentinel, else the old all-zero heuristic */
static inline int audio_block_missing_sent(const float* src, u32 nfloats, int sent_on)
{
    return sent_on ? audio_block_unwritten(src, nfloats) : audio_block_empty(src, nfloats);
}
static void audio_block_clear(float* src, u32 nfloats, int sent_on)
{
    if (sent_on) {
        u32* w = (u32*)src;
        u32 i = 0;
#if defined(__AVX2__)
        const __m256i v_sent = _mm256_set1_epi32((int)AUDIO_BE_NEG_ZERO_U32);
        for (; i + 32 <= nfloats; i += 32) {
            _mm256_storeu_si256((__m256i*)(w + i),      v_sent);
            _mm256_storeu_si256((__m256i*)(w + i + 8),  v_sent);
            _mm256_storeu_si256((__m256i*)(w + i + 16), v_sent);
            _mm256_storeu_si256((__m256i*)(w + i + 24), v_sent);
        }
        for (; i + 16 <= nfloats; i += 16) {
            _mm256_storeu_si256((__m256i*)(w + i), v_sent);
            _mm256_storeu_si256((__m256i*)(w + i + 8), v_sent);
        }
        for (; i + 8 <= nfloats; i += 8)
            _mm256_storeu_si256((__m256i*)(w + i), v_sent);
#elif defined(__SSE2__)
        const __m128i v_sent = _mm_set1_epi32((int)AUDIO_BE_NEG_ZERO_U32);
        for (; i + 16 <= nfloats; i += 16) {
            _mm_storeu_si128((__m128i*)(w + i), v_sent);
            _mm_storeu_si128((__m128i*)(w + i + 4), v_sent);
            _mm_storeu_si128((__m128i*)(w + i + 8), v_sent);
            _mm_storeu_si128((__m128i*)(w + i + 12), v_sent);
        }
        for (; i + 4 <= nfloats; i += 4)
            _mm_storeu_si128((__m128i*)(w + i), v_sent);
#elif AUDIO_NEON
        const uint32x4_t v_sent = vdupq_n_u32(AUDIO_BE_NEG_ZERO_U32);
        for (; i + 16 <= nfloats; i += 16) {
            vst1q_u32(w + i,      v_sent);
            vst1q_u32(w + i + 4,  v_sent);
            vst1q_u32(w + i + 8,  v_sent);
            vst1q_u32(w + i + 12, v_sent);
        }
        for (; i + 4 <= nfloats; i += 4)
            vst1q_u32(w + i, v_sent);
#endif
        for (; i < nfloats; i++) w[i] = AUDIO_BE_NEG_ZERO_U32;
    } else {
        memset(src, 0, nfloats * sizeof(float));
    }
}

/* ---------------------------------------------------------------------------
 * Cold mixer diagnostics (outlined so the per-block mixer loop stays tight)
 * -----------------------------------------------------------------------*/
typedef struct {
    int          port;
    const float* buffer;
    u32          probe;
} AudioStoppedProbe;

static u8 s_stopped_warned[CELL_AUDIO_PORT_MAX];

static PPU_MEM_NOINLINE void audio_diag_stopped_probe(const AudioStoppedProbe* probes, int n)
{
    for (int k = 0; k < n; k++) {
        const int p = probes[k].port;
        if (s_stopped_warned[p]) continue;
        const float* buffer = probes[k].buffer;
        const u32 probe = probes[k].probe;
        int nz = 0;
        for (u32 s = 0; s < probe; s += 64) if (buffer[s] != 0.0f) { nz = 1; break; }
        if (nz) {
            s_stopped_warned[p] = 1;
            fprintf(stderr, "[cellAudio] port %d HAS DATA but never started"
                    " -- game withheld PortStart\n", p);
        }
    }
}

typedef struct {
    int          port;
    const float* buffer;
    u32          nch;
    u32          nblock;
    u64          read_index;
    u32          block_idx;
} AudioRingDiag;

/* Rare diagnostic snapshots live in static mixer-thread-only storage instead of
 * on every audio_mix_one_block stack frame. */
static AudioStoppedProbe s_probe_buf[CELL_AUDIO_PORT_MAX];
static AudioRingDiag    s_ring_diag_buf[CELL_AUDIO_PORT_MAX];

static PPU_MEM_NOINLINE void audio_diag_ring_map(const AudioRingDiag* d)
{
    char map[36];
    u32 b;
    for (b = 0; b < d->nblock && b < 32; b++) {
        const float* bp = d->buffer + b * CELL_AUDIO_BLOCK_SAMPLES * d->nch;
        int nz = 0;
        for (u32 s2 = 0; s2 < CELL_AUDIO_BLOCK_SAMPLES * d->nch; s2 += 16)
            if (bp[s2] != 0.0f) { nz = 1; break; }
        map[b] = nz ? '#' : '.';
    }
    map[b] = 0;
    fprintf(stderr, "[audio-ring] port %d ridx=%llu blk=%u ring=[%s]\n",
            d->port, (unsigned long long)d->read_index, d->block_idx, map);
}

/* Rare sentinel give-up path: log and, on the third give-up in 5 s, turn the
 * sentinel off and scrub every port ring. Returns 1 when the sentinel was
 * disabled (caller clears its local sent_on). */
static PPU_MEM_NOINLINE int audio_cold_stall_giveup(int p, int stall_max)
{
    static unsigned long long s_gu_t0;
    static int s_gu_n;
    const unsigned long long now = (unsigned long long)time(NULL);
    if (now - s_gu_t0 > 5) { s_gu_t0 = now; s_gu_n = 0; }
    fprintf(stderr, "[audio] v145 port %d: producer silent for %d blocks -> advancing\n", p, stall_max);
    if (++s_gu_n < 3) return 0;
    s_sent = 0;
    for (int q = 0; q < CELL_AUDIO_PORT_MAX; q++) {
        AudioPortSlot* pq = &s_ports[q];
        if (!pq->in_use || !pq->buffer) continue;
        u32* w = (u32*)pq->buffer;
        const u32 nw = (u32)pq->param.nBlock * CELL_AUDIO_BLOCK_SAMPLES * (u32)pq->param.nChannel;
        for (u32 i = 0; i < nw; i++) if (w[i] == AUDIO_BE_NEG_ZERO_U32) w[i] = 0;
    }
    fprintf(stderr, "[audio] v145 sentinel OFF (3 producer give-ups in 5 s)\n");
    return 1;
}

/* Snapshot a port's consumption block under the mutex, then classify outside
 * it: the full-block silent scans no longer extend the lock hold.  The guest
 * buffer arena is stable for the process lifetime, so the pointer stays valid;
 * a concurrent close/reopen can only make this heuristic read fresh bytes. */
typedef struct {
    const float* src;
    u32          nfloats;
    u8           recent;
} AudioPortBlockRef;

/* Mixer-thread only scratch list (the two probes run sequentially on the
 * mixer thread), kept static so the paced loop needs no stack array/canary. */
static AudioPortBlockRef s_port_refs[CELL_AUDIO_PORT_MAX];

static int audio_ports_late(void)
{
    int late = 0;
    AudioPortBlockRef* const refs = s_port_refs;
    int n_refs = 0;
    const int sent_on = audio_sent_on();
    const u32 lag = audio_lag_blocks();
    mutex_lock(&s_audio_mutex);
    for (int p = 0; p < CELL_AUDIO_PORT_MAX; p++) {
        AudioPortSlot* port = &s_ports[p];
        if (!port->in_use || !port->running || !port->buffer || s_port_recent[p] <= 0) continue;
        u32 nch = (u32)port->param.nChannel, nblock = (u32)port->param.nBlock;
        if (!nblock) continue;
        refs[n_refs].src = port->buffer + (u64)audio_cons_block_lag(port, nblock, lag) * CELL_AUDIO_BLOCK_SAMPLES * nch;   /* v138 lag */
        refs[n_refs].nfloats = CELL_AUDIO_BLOCK_SAMPLES * nch;
        refs[n_refs].recent = 1;
        n_refs++;
    }
    mutex_unlock(&s_audio_mutex);
    for (int k = 0; k < n_refs && !late; k++) {
        if (audio_block_missing_sent(refs[k].src, refs[k].nfloats, sent_on)) late = 1;
    }
    return late;
}

/* v139: every recently-playing port already holds the block at its consumption index, and at least one
 * port has data -> the mixer may consume it ahead of the clock (eager mode). */
static int audio_ports_ready(void)
{
    int have = 0;
    AudioPortBlockRef* const refs = s_port_refs;
    int n_refs = 0;
    const int sent_on = audio_sent_on();
    const u32 lag = audio_lag_blocks();
    mutex_lock(&s_audio_mutex);
    for (int p = 0; p < CELL_AUDIO_PORT_MAX; p++) {
        AudioPortSlot* port = &s_ports[p];
        if (!port->in_use || !port->running || !port->buffer) continue;
        u32 nch = (u32)port->param.nChannel, nblock = (u32)port->param.nBlock;
        if (!nblock) continue;
        refs[n_refs].src = port->buffer + (u64)audio_cons_block_lag(port, nblock, lag) * CELL_AUDIO_BLOCK_SAMPLES * nch;
        refs[n_refs].nfloats = CELL_AUDIO_BLOCK_SAMPLES * nch;
        refs[n_refs].recent = (u8)(s_port_recent[p] > 0);
        n_refs++;
    }
    mutex_unlock(&s_audio_mutex);
    for (int k = 0; k < n_refs; k++) {
        const int bits = audio_block_classify_bits(refs[k].src, refs[k].nfloats);
        const int blk_empty = bits & 1;
        const int missing = sent_on ? ((bits >> 1) & 1) : blk_empty;
        if (missing) { if (refs[k].recent) { have = 0; break; } }
        else if (!blk_empty) have = 1;
    }
    return have;
}

/* Non-direct PLC work (concealment, fade-in, history materialization).  Kept
 * out of line so the normal per-block mixer path stays compact. */
static PPU_MEM_NOINLINE void audio_plc_process_non_direct(int p, int hole, int blk_empty,
                                                          float* port_out, int mode)
{
    const u32 NS = CELL_AUDIO_BLOCK_SAMPLES, HN = PLC_HB * NS;
    /* H[0..HN) frames, H[HN-1] = last frame played, materialized in
     * chronological order from the history ring. */
    float* H = audio_plc_linear(p);
    if (hole) {
        const int k = s_plc_run[p];
        if (mode == 3) {
            /* v147 block repeat (see s_plc_hist). */
            const u32 TW = 64, XF = 128;
            if (k == 0 && s_plc_have[p]) {
                const float* tpl = &H[(HN - TW) * 2];
                const AudioDotEnergy self = audio_dot_energy_f32_d_ret(tpl, tpl, TW * 2);
                const double et = self.eb;
                float bestc = -2.0f; u32 bestL = HN - TW;
                if (et <= 1e-12) {
                    bestL = NS + XF;
                } else {
                    for (u32 Lp = NS + XF; Lp + TW <= HN; Lp++) {
                        const AudioDotEnergy d = audio_dot_energy_f32_d_ret(
                            tpl, &H[(HN - TW - Lp) * 2], TW * 2);
                        const float nc = audio_nc_better(d.dot, d.eb, et, bestc);
                        if (nc > bestc) { bestc = nc; bestL = Lp; }
                    }
                }
                s_plc_L[p] = bestL; s_plc_pos[p] = 0;
                /* residual step at the join (last played frame vs the frame before the copy): removed
                 * with a 32-frame decaying offset, so the splice starts without a click */
                s_plc_dc[p][0] = H[(HN - 1) * 2 + 0] - H[(HN - bestL - 1) * 2 + 0];
                s_plc_dc[p][1] = H[(HN - 1) * 2 + 1] - H[(HN - bestL - 1) * 2 + 1];
                s_n_plc_conceal++;
            }
            if (s_plc_have[p] && s_plc_L[p]) {
                const u32 Lp = s_plc_L[p];
                const u32 pos0 = s_plc_pos[p];
                /* Advance the wrapped ring index once per frame instead of
                 * re-wrapping a growing offset on every sample. */
                u32 src_i = HN - Lp + pos0;
                while (src_i >= HN) src_i -= Lp;
                for (u32 s = 0; s < NS; s++) {
                    const u32 pos = pos0 + s;
                    const float g = plc3_gain((float)k + (float)s / (float)NS);
                    float d0 = 0, d1 = 0;
                    if (pos < 32) { const float w = 1.0f - (float)pos / 32.0f; d0 = s_plc_dc[p][0] * w; d1 = s_plc_dc[p][1] * w; }
                    port_out[s * 2 + 0] = (H[src_i * 2 + 0] + d0) * g;
                    port_out[s * 2 + 1] = (H[src_i * 2 + 1] + d1) * g;
                    if (++src_i >= HN) src_i -= Lp;
                }
                s_plc_pos[p] = pos0 + NS;
            }
        } else if (mode == 2) {
            /* v146 pitch-period loop over the last 2 blocks (A/B only; see s_plc_hist) */
            if (k == 0 && s_plc_have[p]) {
                const u32 TW = 64;
                float bestc = -1e30f; u32 bestL = 0;
                const float* tpl = &H[(HN - TW) * 2];
                const AudioDotEnergy self = audio_dot_energy_f32_d_ret(tpl, tpl, TW * 2);
                const double et = self.eb;
                if (et <= 1e-12) {
                    bestL = 40;
                } else {
                    for (u32 Lp = 40; Lp <= 448; Lp++) {
                        const AudioDotEnergy d = audio_dot_energy_f32_d_ret(
                            tpl, &H[(HN - TW - Lp) * 2], TW * 2);
                        const float nc = audio_nc_better(d.dot, d.eb, et, bestc);
                        if (nc > bestc) { bestc = nc; bestL = Lp; }
                    }
                }
                if (bestL == 0) bestL = NS;
                s_plc_L[p] = bestL; s_plc_pos[p] = 0;
                s_n_plc_conceal++;
            }
            if (s_plc_have[p] && s_plc_L[p]) {
                const u32 Lp = s_plc_L[p];
                /* Keep the loop position modulo Lp; one compare per frame
                 * instead of an integer modulo, exact same sample order. */
                u32 pos_mod = s_plc_pos[p] % Lp;
                for (u32 s = 0; s < NS; s++) {
                    const float t = (float)k + (float)s / (float)NS;
                    const float g = t < 2.0f ? 1.0f : (t >= 6.0f ? 0.0f : 1.0f - (t - 2.0f) / 4.0f);
                    const u32 src_i = HN - Lp + pos_mod;
                    port_out[s * 2 + 0] = H[src_i * 2 + 0] * g;
                    port_out[s * 2 + 1] = H[src_i * 2 + 1] * g;
                    if (++pos_mod == Lp) pos_mod = 0;
                }
                s_plc_pos[p] += NS;
            }
        } else {
            /* v145: last block time-reversed with a fade to zero, further missing blocks silent */
            if (k == 0 && s_plc_have[p]) {
                const float* L = &H[(HN - NS) * 2];
                for (u32 s = 0; s < NS; s++) {
                    const float g = 1.0f - (float)(s + 1) / (float)NS;
                    port_out[s * 2 + 0] = L[(NS - 1 - s) * 2 + 0] * g;
                    port_out[s * 2 + 1] = L[(NS - 1 - s) * 2 + 1] * g;
                }
                s_n_plc_conceal++;
            }
        }
        s_plc_run[p]++;
    } else if (!blk_empty || s_plc_run[p] > 0) {
        if (s_plc_run[p] > 0) {
            const u32 Lp = s_plc_L[p];
            const float t0 = (float)s_plc_run[p];
            if (mode == 3) {
                const u32 XF = 128;
                const float* lut = audio_plc3_xf_lut();
                const int have = (s_plc_have[p] && Lp) != 0;
                u32 src_i = 0;
                if (have) {
                    src_i = HN - Lp + s_plc_pos[p];
                    while (src_i >= HN) src_i -= Lp;
                }
                for (u32 s = 0; s < XF; s++) {
                    const float a = lut[s];
                    float c0 = 0, c1 = 0;
                    if (have) {
                        const float g = plc3_gain(t0 + (float)s / (float)NS);
                        c0 = H[src_i * 2 + 0] * g; c1 = H[src_i * 2 + 1] * g;
                        if (++src_i >= HN) src_i -= Lp;
                    }
                    port_out[s * 2 + 0] = port_out[s * 2 + 0] * a + c0 * (1.0f - a);
                    port_out[s * 2 + 1] = port_out[s * 2 + 1] * a + c1 * (1.0f - a);
                }
            } else if (mode == 2) {
                const u32 XF = 96;
                const int have = (s_plc_have[p] && Lp) != 0;
                u32 pos_mod = 0;
                if (have) pos_mod = s_plc_pos[p] % Lp;
                for (u32 s = 0; s < XF; s++) {
                    const float a = (float)(s + 1) / (float)(XF + 1);
                    float c0 = 0, c1 = 0;
                    if (have) {
                        const float t = t0 + (float)s / (float)NS;
                        const float g = t < 2.0f ? 1.0f : (t >= 6.0f ? 0.0f : 1.0f - (t - 2.0f) / 4.0f);
                        const u32 src_i = HN - Lp + pos_mod;
                        c0 = H[src_i * 2 + 0] * g; c1 = H[src_i * 2 + 1] * g;
                        if (++pos_mod == Lp) pos_mod = 0;
                    }
                    port_out[s * 2 + 0] = port_out[s * 2 + 0] * a + c0 * (1.0f - a);
                    port_out[s * 2 + 1] = port_out[s * 2 + 1] * a + c1 * (1.0f - a);
                }
            } else {
                for (u32 s = 0; s < 64; s++) {
                    const float g = (float)(s + 1) / 64.0f;
                    port_out[s * 2 + 0] *= g; port_out[s * 2 + 1] *= g;
                }
            }
            s_n_plc_fadein++;
        }
        s_plc_run[p] = 0;
        audio_plc_append_block(p, port_out);   /* history: last PLC_HB delivered blocks */
        s_plc_have[p] = 1;
    }
}

/* Mix one block from all active ports into s_mix_buffer (stereo float).
 * Snapshot/mix/clear runs under s_audio_mutex; PLC correlation, crossfade,
 * accumulation, and clamping run unlocked to minimize mutex hold time. */
typedef struct {
    u8 port;
    u8 blk_empty;
    u8 hole;
    u8 zero_tmp;
    u8 direct;      /* downmix was stored straight into the PLC history ring slot */
} AudioMixItem;

/* Mixer-thread only: true while s_mix_buffer may hold non-zero samples.
 * Lets fully idle/silent periods skip the per-block 2 KB clear. */
static int s_mix_buffer_dirty = 0;

/* Per-block mix list lives in static mixer-thread storage rather than on the
 * hot stack frame (removes a stack-protector canary and 40 bytes of frame). */
static AudioMixItem s_mix_items[CELL_AUDIO_PORT_MAX];

static void audio_mix_one_block(void)
{
    AudioMixItem* const items = s_mix_items;
    int n_items = 0;
    const int plc_on = audio_plc_on();
    int sent_on = audio_sent_on();
    const u32 lag = audio_lag_blocks();
    const int peak_diag = audio_peak_diag_on();
    int plc_mode = -1;
    int stall_max = -1;
    /* Stopped-port diagnostic: scan the ring sparsely (every 32nd block) so an
     * opened-but-never-started port does not cost a probe on every mix tick. */
    static unsigned long long probe_tick = 0;
    const int do_probe = ((probe_tick++ & 31ull) == 0ull);
    AudioStoppedProbe* const probes = s_probe_buf;
    AudioRingDiag* const ring_diags = s_ring_diag_buf;
    int n_probes = 0;
    int n_ring_diags = 0;

    mutex_lock(&s_audio_mutex);

    /* Diagnostic: a port that HOLDS PCM but was never started is inaudible
     * by design -- flag it once so "no PortStart" vs "no data" is decidable
     * from the log (LBP's Bink movie audio port sat exactly there). Snapshot
     * the candidate ports here, scan/log after unlocking. */
    if (PPU_MEM_UNLIKELY(do_probe)) {
        for (int p = 0; p < CELL_AUDIO_PORT_MAX; p++) {
            const AudioPortSlot* port = &s_ports[p];
            if (port->in_use && !port->running && port->buffer && !s_stopped_warned[p]) {
                probes[n_probes].port   = p;
                probes[n_probes].buffer = port->buffer;
                probes[n_probes].probe  = (u32)(port->param.nBlock * CELL_AUDIO_BLOCK_SAMPLES *
                                                port->param.nChannel);
                n_probes++;
            }
        }
    }

    for (int p = 0; p < CELL_AUDIO_PORT_MAX; p++) {
        AudioPortSlot* port = &s_ports[p];
        if (!port->in_use || !port->running || !port->buffer)
            continue;

        u32 nch    = (u32)port->param.nChannel;
        u32 nblock = (u32)port->param.nBlock;
        float level = port->param.level;
        if (level <= 0.0f) level = 1.0f;
        if (level > 1.0f) level = 1.0f;

        /* Read one block at the current read_index */
        u32 block_idx = audio_cons_block_lag(port, nblock, lag);   /* v138: read_index % nblock unless ABX 0x20 lag */
        u32 block_offset = block_idx * CELL_AUDIO_BLOCK_SAMPLES * nch;
        float* src = port->buffer + block_offset;
        const u32 nfloats = CELL_AUDIO_BLOCK_SAMPLES * nch;
        const int blk_bits = audio_block_classify_bits(src, nfloats);   /* v145 PLC */
        const int blk_empty = blk_bits & 1;
        const int is_unwritten = sent_on && (blk_bits & 2);
        const int missing = sent_on ? is_unwritten : blk_empty;
        const int hole = s_port_recent[p] > 0 && missing;
        int stall = 0;
        if (hole && sent_on) {
            if (stall_max < 0) stall_max = audio_stall_max();
            if (s_stall_run[p] < stall_max) { stall = 1; s_stall_run[p]++; s_n_stall++; }
            else {
                s_stall_run[p] = 0; s_port_recent[p] = 0; s_n_stall_giveup++;
                if (audio_cold_stall_giveup(p, stall_max)) sent_on = 0;
            }
        } else if (!hole) s_stall_run[p] = 0;

        /* AUDIO_PEAK diag: which blocks of this port's WHOLE ring hold data,
         * vs which block the read cursor is on -- distinguishes "writer never
         * writes" from "writer and reader cycle out of phase". Snapshot the
         * metadata here and scan/log after the mutex is released. */
        if (PPU_MEM_UNLIKELY(peak_diag)) {
            static _Thread_local unsigned _c;
            if ((++_c % 400) == 0 && n_ring_diags < CELL_AUDIO_PORT_MAX) {
                AudioRingDiag* d = &ring_diags[n_ring_diags++];
                d->port       = p;
                d->buffer     = port->buffer;
                d->nch        = nch;
                d->nblock     = nblock;
                d->read_index = port->read_index;
                d->block_idx  = block_idx;
            }
        }

        int cleared = 0;
        int zero_tmp = 0;
        int direct = 0;
        if (!blk_empty) {
            /* Normal delivered block with no pending concealment fade-in:
             * write the downmix directly into the next PLC history ring slot
             * instead of staging in s_port_tmp and copying it again later. */
            float* mix_dst = s_port_tmp[p];
            if (plc_on && s_plc_run[p] == 0) {
                mix_dst = audio_plc_tail_slot(p);
                direct = 1;
            }
            if (!blood_hybrid_audio_mix_port_be_f32(src, nch, level, mix_dst, CELL_AUDIO_BLOCK_SAMPLES)) {
                audio_mix_and_clear_port_be_f32(src, nch, level, mix_dst,
                                                CELL_AUDIO_BLOCK_SAMPLES,
                                                sent_on ? AUDIO_BE_NEG_ZERO_U32 : 0u);
                cleared = 1;
            }
        } else if (plc_on && (hole || s_plc_run[p] > 0)) {
            /* Deferred until after the mutex: s_port_tmp is mixer-thread private. */
            zero_tmp = 1;
        }
        /* Items that will be skipped by the post-unlock mix pass never enter
         * the compact list, so n_items is also the exact mix count. */
        if (!blk_empty || (plc_on && (hole || s_plc_run[p] > 0))) {
            items[n_items].port      = (u8)p;
            items[n_items].blk_empty = (u8)blk_empty;
            items[n_items].hole      = (u8)hole;
            items[n_items].zero_tmp  = (u8)zero_tmp;
            items[n_items].direct    = (u8)direct;
            n_items++;
        }

        /* Firmware clears a ring-buffer block after consuming it. Besides
         * preventing stale PCM from replaying when a producer stalls, the
         * cleared block is an observable consumption signal for producers. */
        if (hole) s_n_late_gaps++;
        if (stall) continue;   /* v145: keep the block slot and the read index -- the producer is only late */
        if (!blk_empty) s_port_recent[p] = 64;
        else if (s_port_recent[p] > 0) s_port_recent[p]--;
        /* A sentinel block is already all AUDIO_BE_NEG_ZERO_U32: clearing it
         * would write the same bytes back, so skip the ring write entirely. */
        if (!cleared && !(sent_on && is_unwritten)) audio_block_clear(src, nfloats, sent_on);

        /* Keep the monotonic counter for tags/timestamps, but publish the
         * ring slot to the guest. SurMixer multiplies this value by the block
         * size directly; an unbounded counter walks beyond the audio buffer. */
        const u64 next_index = __atomic_load_n(&port->read_index, __ATOMIC_RELAXED) + 1;
        __atomic_store_n(&port->read_index, next_index, __ATOMIC_RELAXED);
        if (port->read_idx_addr)
            vm_write64((u32)port->read_idx_addr, audio_idx_mod(next_index, nblock));
    }

    mutex_unlock(&s_audio_mutex);

    if (PPU_MEM_UNLIKELY(n_probes > 0))
        audio_diag_stopped_probe(probes, n_probes);
    if (PPU_MEM_UNLIKELY(n_ring_diags > 0))
        for (int k = 0; k < n_ring_diags; k++) audio_diag_ring_map(&ring_diags[k]);

    int mix_remaining = n_items;
    int mixed_any = 0;
    int need_clamp = 0;

    for (int k = 0; k < n_items; k++) {
        const int p         = items[k].port;
        const int blk_empty = items[k].blk_empty;
        const int hole      = items[k].hole;
        const int is_last = (mix_remaining == 1);
        mix_remaining--;
        float* port_out = items[k].direct ? audio_plc_tail_slot(p) : s_port_tmp[p];
        if (items[k].zero_tmp) memset(port_out, 0, sizeof(s_port_tmp[p]));

        if (plc_on) {
            if (plc_mode < 0) plc_mode = audio_plc_mode();
            const int mode = plc_mode;
            if (items[k].direct) {
                /* Downmix already landed in the history tail slot. */
                s_plc_run[p] = 0;
                audio_plc_commit_slot(p);
                s_plc_have[p] = 1;
            } else {
                audio_plc_process_non_direct(p, hole, blk_empty, port_out, mode);
            }
        }
        if (!mixed_any) {
            /* First mixed port: store 0.0f + port_out directly, skipping the
             * 2 KB mix-buffer clear and the read-modify-write accumulate pass.
             * When it is also the last port, fuse the clamp into the store. */
            if (is_last) {
                audio_store_from_zero_clamped_f32_fast(s_mix_buffer, port_out, CELL_AUDIO_BLOCK_SAMPLES * 2);
                need_clamp = 0;
            } else {
                audio_store_from_zero_f32_fast(s_mix_buffer, port_out, CELL_AUDIO_BLOCK_SAMPLES * 2);
                need_clamp = 1;
            }
            s_mix_buffer_dirty = 1;
            mixed_any = 1;
            continue;
        }
        if (is_last) {
            /* Last port: clamp during the final accumulate when using the C
             * SIMD path; the Native Blood path is followed by the clamp pass. */
            if (blood_hybrid_audio_accumulate_f32x4(s_mix_buffer, port_out, CELL_AUDIO_BLOCK_SAMPLES * 2)) {
                need_clamp = 1;
            } else {
                audio_accumulate_clamped_f32_fast(s_mix_buffer, port_out, CELL_AUDIO_BLOCK_SAMPLES * 2);
                need_clamp = 0;
            }
        } else {
            if (!blood_hybrid_audio_accumulate_f32x4(s_mix_buffer, port_out, CELL_AUDIO_BLOCK_SAMPLES * 2)) {
                audio_accumulate_f32_fast(s_mix_buffer, port_out, CELL_AUDIO_BLOCK_SAMPLES * 2);
            }
            need_clamp = 1;
        }
    }

    if (!mixed_any) {
        if (s_mix_buffer_dirty) {
            memset(s_mix_buffer, 0, sizeof(s_mix_buffer));
            s_mix_buffer_dirty = 0;
        }
        return;
    }

    if (need_clamp) {
        /* Clip to [-1.0, 1.0] via Native Blood SIMD when enabled */
        if (!blood_hybrid_audio_clamp_f32x4(s_mix_buffer, CELL_AUDIO_BLOCK_SAMPLES * 2)) {
            audio_clamp_f32_fast(s_mix_buffer, CELL_AUDIO_BLOCK_SAMPLES * 2);
        }
    }
}

/* ---------------------------------------------------------------------------
 * Mixing thread
 * -----------------------------------------------------------------------*/

int cellAudio_is_notify_key(uint64_t key)
{
    if (!key || __atomic_load_n(&s_notify_count, __ATOMIC_ACQUIRE) == 0) return 0;
    for (int i = 0; i < CELL_AUDIO_MAX_NOTIFY_EVENT_QUEUES; i++)
        if (__atomic_load_n(&s_notify_queues[i].in_use, __ATOMIC_ACQUIRE) &&
            __atomic_load_n(&s_notify_queues[i].key, __ATOMIC_RELAXED) == key)
            return 1;
    return 0;
}
static void audio_notify_event_queues(void)
{
    int remaining = __atomic_load_n(&s_notify_count, __ATOMIC_ACQUIRE);
    if (remaining <= 0) return;
    /* Push the audio-period event (data1 = CELL_AUDIO_EVENT_MIX = 0) to each
     * registered notify queue, so the game's audio loop (blocked on
     * sys_event_queue_receive) wakes once per block and writes the next one.
     * Resolve the queue by its ipc_key (set via cellAudioSetNotifyEventQueue). */
    for (int i = 0; i < CELL_AUDIO_MAX_NOTIFY_EVENT_QUEUES && remaining > 0; i++) {
        if (!__atomic_load_n(&s_notify_queues[i].in_use, __ATOMIC_ACQUIRE)) continue;
        remaining--;
        u64 key = __atomic_load_n(&s_notify_queues[i].key, __ATOMIC_RELAXED);
        uint32_t qid = sys_event_find_queue_by_key(key);
        if (qid)
            sys_event_queue_push_by_id(qid, key,
                                       0 /*CELL_AUDIO_EVENT_MIX*/, 0, 0);
    }
}

/* ---------------------------------------------------------------------------
 * Clock-paced mixing (2026-10-03, default; AUDIO_PACE=0 restores the old loops)
 *
 * The PS3 consumes exactly one 256-sample block from every port each 5.33 ms,
 * and a game's producer is written against that: it is woken by the audio
 * event and refills the block(s) just ahead of the read index. The old Windows
 * loop mixed whenever WASAPI had room, i.e. in bursts of 2-4 blocks every
 * device period (~10 ms) -- the read index jumped past blocks the producer had
 * not been woken to write yet, they played as silence, and audio came out
 * choppy. The old POSIX loop was not paced to real time at all.
 *
 * Now the guest-visible consumption runs on a steady clock, one block per
 * period, and the device is fed from that with a little silence pre-padding
 * whenever its queue runs dry (the jitter buffer). If the thread is held up for
 * more than AUDIO_MAX_CATCHUP_MS it skips time instead of bursting.
 * AUDIO_RATE=1 reports blocks/s, silent blocks, pads and device drops.
 * -----------------------------------------------------------------------*/
static uint64_t audio_now_ns(void)
{
#ifdef _WIN32
    static LARGE_INTEGER f; LARGE_INTEGER c;
    if (__builtin_expect(!f.QuadPart, 0)) QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    if (__builtin_expect((uint64_t)f.QuadPart == 10000000ULL, 1))
        return (uint64_t)c.QuadPart * 100ULL;
    return (uint64_t)((double)c.QuadPart * 1e9 / (double)f.QuadPart);
#else
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
#endif
}
static void audio_sleep_short(uint64_t ns_left)
{
#ifdef _WIN32
    /* Wave 21: at THREAD_PRIORITY_TIME_CRITICAL, SwitchToThread() returns immediately in <0.1us
     * when no peer TIME_CRITICAL thread is ready, turning the last 1.5ms of every 5.33ms block
     * into a 100%-CPU hot spin (2.01B iterations/min in PGO!). The 64-block FIFO absorbs 1ms sleep
     * jitter effortlessly while freeing an entire CPU core for main/SPU/RSX threads. */
    if (ns_left > 250000ull) Sleep(1); else { YieldProcessor(); SwitchToThread(); }
#else
    usleep(ns_left > 1500000ull ? 1000 : 200);
#endif
}

#define AUDIO_MAX_CATCHUP_MS 20
/* Host FIFO between the clock-paced mixer and the device. The device drains in
 * period-sized chunks; the FIFO absorbs that. Target fill: ~3 blocks. */
#define AUDIO_FIFO_BLOCKS 64          /* v148: 32 -> 64 (deeper AUDIO_AHEAD_BLOCKS allowed, up to 40) */
#define AUDIO_FIFO_DROP   48u         /* v148: drift-drop threshold 24 -> 48 blocks */
static AUDIO_ALIGN64 float s_fifo[AUDIO_FIFO_BLOCKS][CELL_AUDIO_BLOCK_SAMPLES * 2];
static unsigned s_fifo_r, s_fifo_w;          /* block counters, mixer thread only */
static unsigned long long s_n_pads, s_n_drops;

#define AUDIO_FIFO_MASK (AUDIO_FIFO_BLOCKS - 1u)

static void audio_fifo_push(const float* blk)
{
    if (s_fifo_w - s_fifo_r >= AUDIO_FIFO_DROP) { s_fifo_r++; s_n_drops++; }
    memcpy(s_fifo[s_fifo_w & AUDIO_FIFO_MASK], blk, CELL_AUDIO_BLOCK_SAMPLES * 2 * sizeof(float));
    s_fifo_w++;
}

/* ---------------------------------------------------------------------------
 * v148 AUDIO_STRETCH (default 1; 0 = off): queue-driven WSOLA time stretch between the guest mix and the FIFO.
 * play147: in heavy fights the guest SPU mixer (inst1 w3, on its own reserved core, busy ~90% of wall) delivers
 * only 71-86% of real time for 5-15 s at a time (e.g. 937 output blocks, 260 of them holes = 677 real blocks in
 * 5 s). No buffer can ride that out; every missing block became a 5 ms concealment = "messed up" sound. Now, when
 * the host queue (FIFO + device) falls below AUDIO_STRETCH_LO_BLOCKS, the delivered audio is played slower
 * (pitch kept) by up to AUDIO_STRETCH_MAX (default 1.5x): WSOLA with 16 ms segments, 5.3 ms raised-cosine
 * overlaps and a +-5.3 ms waveform-similarity search. The queue then stays above zero and the hole path
 * (mode-3 concealment) is only the last resort. With the queue healthy the ratio is exactly 1 and the output is
 * bit-identical to the input (fixed lookahead of ST_HS+ST_OV = 1024 frames = 21 ms extra latency).
 * Log: "[audio-stretch]" next to every [audio-rate] line.
 * -----------------------------------------------------------------------*/
#define ST_HS   768                   /* synthesis hop = output frames per step */
#define ST_OV   256                   /* crossfade length */
#define ST_SEEK 256                   /* search radius */
#define ST_INCAP 8192                 /* input frames held (history + lookahead) */
static AUDIO_ALIGN64 float s_st_in[ST_INCAP * 2];
static long long s_st_base;           /* absolute input frame index of s_st_in[0] */
static int       s_st_len;            /* frames held */
static long long s_st_tail;           /* absolute input frame where the pending natural continuation starts */
static AUDIO_ALIGN64 float s_st_out[CELL_AUDIO_BLOCK_SAMPLES * 2];
static int       s_st_outn;
static AUDIO_ALIGN64 float s_st_tmp[ST_HS * 2];
/* Stereo-paired raised-cosine weights: each frame weight is stored twice so
 * every SIMD crossfade path loads already-expanded pairs instead of shuffling
 * scalars into lanes on every stretched step. */
static AUDIO_ALIGN64 float s_st_ov_lut[ST_OV * 2];
static int       s_st_ov_init = 0;
static unsigned long long s_st_steps, s_st_sx_steps, s_st_added;
static PPU_MEM_NOINLINE const float* audio_st_ov_lut_init(void)
{
    for (int i = 0; i < ST_OV; i++) {
        const float w = 0.5f - 0.5f * (float)cos(3.14159265358979 * ((double)i + 0.5) / (double)ST_OV);
        s_st_ov_lut[i * 2 + 0] = w;
        s_st_ov_lut[i * 2 + 1] = w;
    }
    s_st_ov_init = 1;
    return s_st_ov_lut;
}
static AUDIO_ALWAYS_INLINE const float* audio_st_ov_lut(void)
{
    if (__builtin_expect(!s_st_ov_init, 0)) return audio_st_ov_lut_init();
    return s_st_ov_lut;
}
/* Raised-cosine overlap-add of ST_OV stereo frames: dst = T*(1-w) + S*w.
 * 2x/4x unrolled per ISA with an exact scalar tail; bit-identical to scalar. */
static AUDIO_NOINLINE void audio_stretch_crossfade(const float* T, const float* S,
                                                   const float* lut, float* dst)
{
    int i = 0;
#if defined(__AVX2__)
    const __m256 v_one = _mm256_set1_ps(1.0f);
    for (; i + 16 <= ST_OV; i += 16) {
        __m256 wa0 = _mm256_loadu_ps(lut + i * 2);
        __m256 wb0 = _mm256_loadu_ps(lut + i * 2 + 8);
        __m256 wa1 = _mm256_loadu_ps(lut + i * 2 + 16);
        __m256 wb1 = _mm256_loadu_ps(lut + i * 2 + 24);
        __m256 oma0 = _mm256_sub_ps(v_one, wa0);
        __m256 omb0 = _mm256_sub_ps(v_one, wb0);
        __m256 oma1 = _mm256_sub_ps(v_one, wa1);
        __m256 omb1 = _mm256_sub_ps(v_one, wb1);
        __m256 vta0 = _mm256_loadu_ps(T + i * 2);
        __m256 vsa0 = _mm256_loadu_ps(S + i * 2);
        __m256 vtb0 = _mm256_loadu_ps(T + i * 2 + 8);
        __m256 vsb0 = _mm256_loadu_ps(S + i * 2 + 8);
        __m256 vta1 = _mm256_loadu_ps(T + i * 2 + 16);
        __m256 vsa1 = _mm256_loadu_ps(S + i * 2 + 16);
        __m256 vtb1 = _mm256_loadu_ps(T + i * 2 + 24);
        __m256 vsb1 = _mm256_loadu_ps(S + i * 2 + 24);
        _mm256_storeu_ps(dst + i * 2,
            _mm256_add_ps(_mm256_mul_ps(vta0, oma0), _mm256_mul_ps(vsa0, wa0)));
        _mm256_storeu_ps(dst + i * 2 + 8,
            _mm256_add_ps(_mm256_mul_ps(vtb0, omb0), _mm256_mul_ps(vsb0, wb0)));
        _mm256_storeu_ps(dst + i * 2 + 16,
            _mm256_add_ps(_mm256_mul_ps(vta1, oma1), _mm256_mul_ps(vsa1, wa1)));
        _mm256_storeu_ps(dst + i * 2 + 24,
            _mm256_add_ps(_mm256_mul_ps(vtb1, omb1), _mm256_mul_ps(vsb1, wb1)));
    }
    for (; i + 8 <= ST_OV; i += 8) {
        __m256 wa = _mm256_loadu_ps(lut + i * 2);
        __m256 wb = _mm256_loadu_ps(lut + i * 2 + 8);
        __m256 oma = _mm256_sub_ps(v_one, wa);
        __m256 omb = _mm256_sub_ps(v_one, wb);
        __m256 vta = _mm256_loadu_ps(T + i * 2);
        __m256 vsa = _mm256_loadu_ps(S + i * 2);
        __m256 vtb = _mm256_loadu_ps(T + i * 2 + 8);
        __m256 vsb = _mm256_loadu_ps(S + i * 2 + 8);
        _mm256_storeu_ps(dst + i * 2,
            _mm256_add_ps(_mm256_mul_ps(vta, oma), _mm256_mul_ps(vsa, wa)));
        _mm256_storeu_ps(dst + i * 2 + 8,
            _mm256_add_ps(_mm256_mul_ps(vtb, omb), _mm256_mul_ps(vsb, wb)));
    }
    for (; i + 4 <= ST_OV; i += 4) {
        __m256 w  = _mm256_loadu_ps(lut + i * 2);
        __m256 om = _mm256_sub_ps(v_one, w);
        __m256 vt = _mm256_loadu_ps(T + i * 2);
        __m256 vs = _mm256_loadu_ps(S + i * 2);
        _mm256_storeu_ps(dst + i * 2, _mm256_add_ps(_mm256_mul_ps(vt, om), _mm256_mul_ps(vs, w)));
    }
#elif defined(__SSE2__)
    const __m128 v_one = _mm_set1_ps(1.0f);
    for (; i + 8 <= ST_OV; i += 8) {
        __m128 wa0 = _mm_loadu_ps(lut + i * 2);
        __m128 wb0 = _mm_loadu_ps(lut + i * 2 + 4);
        __m128 wa1 = _mm_loadu_ps(lut + i * 2 + 8);
        __m128 wb1 = _mm_loadu_ps(lut + i * 2 + 12);
        __m128 oma0 = _mm_sub_ps(v_one, wa0);
        __m128 omb0 = _mm_sub_ps(v_one, wb0);
        __m128 oma1 = _mm_sub_ps(v_one, wa1);
        __m128 omb1 = _mm_sub_ps(v_one, wb1);
        __m128 vta0 = _mm_loadu_ps(T + i * 2);
        __m128 vsa0 = _mm_loadu_ps(S + i * 2);
        __m128 vtb0 = _mm_loadu_ps(T + i * 2 + 4);
        __m128 vsb0 = _mm_loadu_ps(S + i * 2 + 4);
        __m128 vta1 = _mm_loadu_ps(T + i * 2 + 8);
        __m128 vsa1 = _mm_loadu_ps(S + i * 2 + 8);
        __m128 vtb1 = _mm_loadu_ps(T + i * 2 + 12);
        __m128 vsb1 = _mm_loadu_ps(S + i * 2 + 12);
        _mm_storeu_ps(dst + i * 2,
            _mm_add_ps(_mm_mul_ps(vta0, oma0), _mm_mul_ps(vsa0, wa0)));
        _mm_storeu_ps(dst + i * 2 + 4,
            _mm_add_ps(_mm_mul_ps(vtb0, omb0), _mm_mul_ps(vsb0, wb0)));
        _mm_storeu_ps(dst + i * 2 + 8,
            _mm_add_ps(_mm_mul_ps(vta1, oma1), _mm_mul_ps(vsa1, wa1)));
        _mm_storeu_ps(dst + i * 2 + 12,
            _mm_add_ps(_mm_mul_ps(vtb1, omb1), _mm_mul_ps(vsb1, wb1)));
    }
    for (; i + 4 <= ST_OV; i += 4) {
        __m128 wa = _mm_loadu_ps(lut + i * 2);
        __m128 wb = _mm_loadu_ps(lut + i * 2 + 4);
        __m128 oma = _mm_sub_ps(v_one, wa);
        __m128 omb = _mm_sub_ps(v_one, wb);
        __m128 vta = _mm_loadu_ps(T + i * 2);
        __m128 vsa = _mm_loadu_ps(S + i * 2);
        __m128 vtb = _mm_loadu_ps(T + i * 2 + 4);
        __m128 vsb = _mm_loadu_ps(S + i * 2 + 4);
        _mm_storeu_ps(dst + i * 2,
            _mm_add_ps(_mm_mul_ps(vta, oma), _mm_mul_ps(vsa, wa)));
        _mm_storeu_ps(dst + i * 2 + 4,
            _mm_add_ps(_mm_mul_ps(vtb, omb), _mm_mul_ps(vsb, wb)));
    }
    for (; i + 2 <= ST_OV; i += 2) {
        __m128 w  = _mm_loadu_ps(lut + i * 2);
        __m128 om = _mm_sub_ps(v_one, w);
        __m128 vt = _mm_loadu_ps(T + i * 2);
        __m128 vs = _mm_loadu_ps(S + i * 2);
        _mm_storeu_ps(dst + i * 2, _mm_add_ps(_mm_mul_ps(vt, om), _mm_mul_ps(vs, w)));
    }
#elif AUDIO_NEON
    const float32x4_t v_one = vdupq_n_f32(1.0f);
    for (; i + 8 <= ST_OV; i += 8) {
        const float32x4_t wa0 = vld1q_f32(lut + i * 2);
        const float32x4_t wb0 = vld1q_f32(lut + i * 2 + 4);
        const float32x4_t wa1 = vld1q_f32(lut + i * 2 + 8);
        const float32x4_t wb1 = vld1q_f32(lut + i * 2 + 12);
        const float32x4_t oma0 = vsubq_f32(v_one, wa0);
        const float32x4_t omb0 = vsubq_f32(v_one, wb0);
        const float32x4_t oma1 = vsubq_f32(v_one, wa1);
        const float32x4_t omb1 = vsubq_f32(v_one, wb1);
        const float32x4_t vta0 = vld1q_f32(T + i * 2);
        const float32x4_t vsa0 = vld1q_f32(S + i * 2);
        const float32x4_t vtb0 = vld1q_f32(T + i * 2 + 4);
        const float32x4_t vsb0 = vld1q_f32(S + i * 2 + 4);
        const float32x4_t vta1 = vld1q_f32(T + i * 2 + 8);
        const float32x4_t vsa1 = vld1q_f32(S + i * 2 + 8);
        const float32x4_t vtb1 = vld1q_f32(T + i * 2 + 12);
        const float32x4_t vsb1 = vld1q_f32(S + i * 2 + 12);
        vst1q_f32(dst + i * 2,
            vaddq_f32(vmulq_f32(vta0, oma0), vmulq_f32(vsa0, wa0)));
        vst1q_f32(dst + i * 2 + 4,
            vaddq_f32(vmulq_f32(vtb0, omb0), vmulq_f32(vsb0, wb0)));
        vst1q_f32(dst + i * 2 + 8,
            vaddq_f32(vmulq_f32(vta1, oma1), vmulq_f32(vsa1, wa1)));
        vst1q_f32(dst + i * 2 + 12,
            vaddq_f32(vmulq_f32(vtb1, omb1), vmulq_f32(vsb1, wb1)));
    }
    for (; i + 4 <= ST_OV; i += 4) {
        const float32x4_t wa  = vld1q_f32(lut + i * 2);
        const float32x4_t wb  = vld1q_f32(lut + i * 2 + 4);
        const float32x4_t oma = vsubq_f32(v_one, wa);
        const float32x4_t omb = vsubq_f32(v_one, wb);
        const float32x4_t vta = vld1q_f32(T + i * 2);
        const float32x4_t vsa = vld1q_f32(S + i * 2);
        const float32x4_t vtb = vld1q_f32(T + i * 2 + 4);
        const float32x4_t vsb = vld1q_f32(S + i * 2 + 4);
        vst1q_f32(dst + i * 2,
            vaddq_f32(vmulq_f32(vta, oma), vmulq_f32(vsa, wa)));
        vst1q_f32(dst + i * 2 + 4,
            vaddq_f32(vmulq_f32(vtb, omb), vmulq_f32(vsb, wb)));
    }
    for (; i + 2 <= ST_OV; i += 2) {
        const float32x4_t w  = vld1q_f32(lut + i * 2);
        const float32x4_t om = vsubq_f32(v_one, w);
        const float32x4_t vt = vld1q_f32(T + i * 2);
        const float32x4_t vs = vld1q_f32(S + i * 2);
        vst1q_f32(dst + i * 2, vaddq_f32(vmulq_f32(vt, om), vmulq_f32(vs, w)));
    }
#endif
    for (; i < ST_OV; i++) {
        const float w = lut[i * 2];
        dst[i * 2 + 0] = T[i * 2 + 0] * (1.0f - w) + S[i * 2 + 0] * w;
        dst[i * 2 + 1] = T[i * 2 + 1] * (1.0f - w) + S[i * 2 + 1] * w;
    }
}

static double    s_st_rsum;
static float     s_st_rmax;
static inline int audio_stretch_on(void)
{
    static int on = -1;
    if (__builtin_expect(on < 0, 0)) { const char* e = getenv("AUDIO_STRETCH"); on = (e && *e == '0') ? 0 : 1; }
    return on;
}
static PPU_MEM_NOINLINE float audio_stretch_max(void)
{
    static float m = -1.0f;
    if (__builtin_expect(m < 0.0f, 0)) {
        const char* e = getenv("AUDIO_STRETCH_MAX"); m = e ? (float)atof(e) : 1.5f;
        if (m < 1.0f) m = 1.0f;
        if (m > 1.5f) m = 1.5f;   /* 1.5 = ST_HS/(ST_HS-ST_SEEK): search geometry */
    }
    return m;
}
static void st_emit(const float* fr, int n)
{
    while (n > 0) {
        /* Full block while the staging buffer is empty: queue straight from
         * the source (bit-identical to memcpy into s_st_out then push). */
        if (s_st_outn == 0 && n >= (int)CELL_AUDIO_BLOCK_SAMPLES) {
            audio_fifo_push(fr);
            fr += CELL_AUDIO_BLOCK_SAMPLES * 2;
            n -= (int)CELL_AUDIO_BLOCK_SAMPLES;
            continue;
        }
        int c = (int)CELL_AUDIO_BLOCK_SAMPLES - s_st_outn; if (c > n) c = n;
        memcpy(&s_st_out[s_st_outn * 2], fr, (size_t)c * 2 * sizeof(float));
        s_st_outn += c; fr += c * 2; n -= c;
        if (s_st_outn == (int)CELL_AUDIO_BLOCK_SAMPLES) { audio_fifo_push(s_st_out); s_st_outn = 0; }
    }
}
/* blk = one mixed block (stereo, 256 frames); q = frames queued downstream (FIFO + device) right now;
 * lo/mn = queue levels (frames) where stretching starts / reaches AUDIO_STRETCH_MAX; allow = 0 forces ratio 1 */
static void audio_stretch_push(const float* blk, long q, long lo, long mn, int allow, float rmax)
{
    const u32 NS = CELL_AUDIO_BLOCK_SAMPLES;
    if (s_st_len + (int)NS > ST_INCAP) {             /* cannot happen (steps keep it < 2k frames); stay safe */
        st_emit(&s_st_in[(s_st_tail - s_st_base) * 2], (int)(s_st_base + s_st_len - s_st_tail));
        s_st_base += s_st_len; s_st_len = 0; s_st_tail = s_st_base;
    }
    memcpy(&s_st_in[s_st_len * 2], blk, NS * 2 * sizeof(float));
    s_st_len += (int)NS;
    for (;;) {
        const long long end = s_st_base + s_st_len;
        if (s_st_tail + ST_HS + ST_OV > end) break;      /* fixed lookahead */
        const long qe = q + s_st_outn;
        float r = 1.0f;
        if (allow && rmax > 1.0f && qe < lo && lo > mn) {
            float f = (float)(lo - qe) / (float)(lo - mn); if (f > 1.0f) f = 1.0f;
            r = 1.0f + (rmax - 1.0f) * f;
            if (r < 1.02f) r = 1.0f;
        }
        long long Q = s_st_tail;                         /* r == 1: exact continuation */
        if (r > 1.0f) {
            const int Ha = (int)((float)ST_HS / r + 0.5f);
            const long long nom = s_st_tail - ST_HS + Ha;     /* previous segment start + analysis hop */
            const int gap = ST_HS - Ha;
            long long lo_q = nom - ST_SEEK; if (lo_q < s_st_base) lo_q = s_st_base;
            const long long hi_q = nom + (gap / 2 < ST_SEEK ? gap / 2 : ST_SEEK);
            if (hi_q >= lo_q) {
                const float* T = &s_st_in[(s_st_tail - s_st_base) * 2];
                const AudioDotEnergy self = audio_dot_energy_stride2_stereo_d_ret(T, T, ST_OV / 2);
                const double et = self.eb;
                float bestc = -2.0f; long long bestQ = hi_q;
                if (et <= 1e-12) {
                    bestQ = lo_q;
                } else {
                    for (long long c = lo_q; c <= hi_q; c++) {
                        const float* S = &s_st_in[(c - s_st_base) * 2];
                        const AudioDotEnergy d = audio_dot_energy_stride2_stereo_d_ret(T, S, ST_OV / 2);
                        const float nc = audio_nc_better(d.dot, d.eb, et, bestc);
                        if (nc > bestc) { bestc = nc; bestQ = c; }
                    }
                }
                Q = bestQ;
            }
        }
        if (Q == s_st_tail) {
            st_emit(&s_st_in[(Q - s_st_base) * 2], ST_HS);
        } else {
            const float* T = &s_st_in[(s_st_tail - s_st_base) * 2];
            const float* S = &s_st_in[(Q - s_st_base) * 2];
            const float* lut = audio_st_ov_lut();
            audio_stretch_crossfade(T, S, lut, s_st_tmp);
            memcpy(&s_st_tmp[ST_OV * 2], &S[ST_OV * 2], (size_t)(ST_HS - ST_OV) * 2 * sizeof(float));
            st_emit(s_st_tmp, ST_HS);
            s_st_sx_steps++; s_st_added += (unsigned long long)(s_st_tail - Q);
        }
        s_st_steps++; s_st_rsum += r; if (r > s_st_rmax) s_st_rmax = r;
        q += ST_HS;
        s_st_tail = Q + ST_HS;
        {   /* the next search never reaches below Q (>= Q + ST_HS - gap - ST_SEEK >= Q) */
            const int drop = (int)(Q - s_st_base);
            if (drop > 0) {
                memmove(s_st_in, &s_st_in[drop * 2], (size_t)(s_st_len - drop) * 2 * sizeof(float));
                s_st_base = Q; s_st_len -= drop;
            }
        }
    }
}

static void audio_feed_device_cached(int primed, int has_q, int room, int queued)
{
    static float s_silence[CELL_AUDIO_BLOCK_SAMPLES * 2];
    if (!has_q) {
        if (audio_backend_query(&room, &queued) < 0) { s_fifo_r = s_fifo_w; return; }
    } else if (room < 0) {
        s_fifo_r = s_fifo_w;
        return;       /* no device: discard */
    }
    for (;;) {
        if (room < CELL_AUDIO_BLOCK_SAMPLES) return;
        if (s_fifo_r != s_fifo_w) {
            u32 sent = audio_backend_submit_direct(s_fifo[s_fifo_r & AUDIO_FIFO_MASK],
                                                   CELL_AUDIO_BLOCK_SAMPLES, room);
            if (sent == 0) return;
            s_fifo_r++;
            queued += (int)sent;
#if AUDIO_BACKEND_SDL2
            room = queued < CELL_AUDIO_BLOCK_SAMPLES * 4 ? CELL_AUDIO_BLOCK_SAMPLES : 0;
#else
            room -= (int)sent;
#endif
            continue;
        }
        /* FIFO empty: only pad when the device itself is about to run dry. */
        if (primed && queued >= 0 && queued < CELL_AUDIO_BLOCK_SAMPLES) {
            (void)audio_backend_submit_direct(s_silence, CELL_AUDIO_BLOCK_SAMPLES, room);
            s_n_pads++;
        }
        return;
    }
}

/* Cold diagnostic helpers for the mixer thread loops. All formatting, WAV
 * writing and stat reporting live out of line so the 5.33 ms loop body stays
 * small when diagnostics are off (the default). */
static PPU_MEM_NOINLINE int audio_cold_block_is_silent(const float* buf, u32 stride)
{
    for (u32 i = 0; i < CELL_AUDIO_BLOCK_SAMPLES * 2; i += stride)
        if (buf[i] != 0.0f) return 0;
    return 1;
}

static PPU_MEM_NOINLINE void audio_cold_peak_diag(const float* buf)
{
    static unsigned _n = 0;
    float pk = 0.0f;
    for (u32 i = 0; i < CELL_AUDIO_BLOCK_SAMPLES * 2; i++) {
        float a = buf[i]; if (a < 0) a = -a; if (a > pk) pk = a;
    }
    if ((++_n % 200) == 0 || (pk > 0.001f && _n < 40))
        fprintf(stderr, "[audio-peak] block#%u peak=%.4f\n", _n, pk);
}

static PPU_MEM_NOINLINE void audio_cold_freeze_dump(const char* why)
{
    extern void ps3_freeze_dump_now(const char*);
    ps3_freeze_dump_now(why);
}

/* AUDIO_WAV=<file>: append the final mix as raw f32le stereo 48 kHz. Opened
 * lazily on the first block; once disabled stays NULL (no getenv per block). */
static FILE* s_wav_out = (FILE*)-1;
static PPU_MEM_NOINLINE void audio_cold_wav_write(const float* buf)
{
    if (__builtin_expect(s_wav_out == (FILE*)-1, 0)) {
        const char* e = getenv("AUDIO_WAV");
        s_wav_out = e ? fopen(e, "wb") : NULL;
    }
    if (s_wav_out && s_wav_out != (FILE*)-1)
        fwrite(buf, sizeof(float), CELL_AUDIO_BLOCK_SAMPLES * 2, s_wav_out);
}

static PPU_MEM_NOINLINE void audio_cold_rate_log_paced(
    unsigned long long* n_blocks, unsigned long long* n_silent,
    unsigned long long* n_skips, unsigned long long* n_eager,
    uint64_t* stat_t0, uint64_t now, int have_post_q, int post_dq,
    int stretch_on)
{
    extern volatile int g_abx;   /* v132 */
    const double sec = (double)(now - *stat_t0) / 1e9;
    const int log_dq = have_post_q ? post_dq : audio_backend_queued();
    fprintf(stderr, "[audio-rate] %.1f blocks/s (187.5 = real time), silent %.1f%%, "
            "device underrun pads %llu, drift drops %llu, clock skips %llu, fifo %u, device queued %d, "
            "late guest blocks waited %llu (%llu ms), late holes played %llu (concealed %llu, fade-ins %llu, stalled %llu, give-ups %llu, sentinel %d), eager %llu (abx 0x%02X)\n",
            *n_blocks / sec, *n_blocks ? 100.0 * *n_silent / *n_blocks : 0.0,
            s_n_pads, s_n_drops, *n_skips, s_fifo_w - s_fifo_r, log_dq,
            s_n_late_waits, s_late_wait_us / 1000, s_n_late_gaps, s_n_plc_conceal, s_n_plc_fadein, s_n_stall, s_n_stall_giveup, s_sent, *n_eager, g_abx);
    if (stretch_on)
        fprintf(stderr, "[audio-stretch] %llu steps, %llu stretched, +%.0f ms added, avg r %.3f, max r %.2f\n",
                s_st_steps, s_st_sx_steps, s_st_added * 1000.0 / CELL_AUDIO_SAMPLE_RATE,
                s_st_steps ? s_st_rsum / (double)s_st_steps : 1.0, s_st_rmax);
    s_st_steps = s_st_sx_steps = s_st_added = 0; s_st_rsum = 0; s_st_rmax = 0;
    *n_blocks = *n_silent = *n_skips = 0; s_n_pads = s_n_drops = 0; *stat_t0 = now;
    s_n_late_waits = s_late_wait_us = s_n_late_gaps = 0;
    s_n_plc_conceal = s_n_plc_fadein = 0;
    s_n_stall = s_n_stall_giveup = 0; *n_eager = 0;
}

#ifdef _WIN32
static PPU_MEM_NOINLINE void audio_cold_rate_log_win(const float* buf)
{
    static ULONGLONG t0; static unsigned n, z; static unsigned long long d0;
    const ULONGLONG now = GetTickCount64(); if (!t0) t0 = now; n++;
    if (audio_cold_block_is_silent(buf, 1)) z++;
    if (now - t0 >= 5000) {
        fprintf(stderr, "[audio-rate] %.1f blocks/s (real time 187.5), silent %.1f%%, dropped %.0f frames/s, device buf %u%c",
                n * 1000.0 / (now - t0), n ? 100.0 * z / n : 0.0, (g_audio_dropped - d0) * 1000.0 / (now - t0),
        #if AUDIO_BACKEND_WASAPI
                (unsigned)s_wasapi_buf_frames, 10);
#else
                0u, 10);
#endif
        n = z = 0; d0 = g_audio_dropped; t0 = now;
    }
}
#endif

static void audio_mix_loop_paced(void)
{
    const uint64_t blk_ns = (uint64_t)CELL_AUDIO_BLOCK_SAMPLES * 1000000000ull / CELL_AUDIO_SAMPLE_RATE;
    /* Blocks of latency to build before the device starts (jitter buffer).
     * v59: 3 -> 8 blocks (16 -> 43 ms). With the game at 15-20 fps the mixer thread is
     * sometimes held off the CPU for several ms; 3 blocks ran the device dry = stutter. */
    int prime = 8;
#ifdef _WIN32
    /* v59: this thread is the audio clock. TIME_CRITICAL + MMCSS "Pro Audio" so a busy
     * frame cannot delay it (it sleeps ~5 ms between blocks). AUDIO_PRIO=0 -> normal. */
    { const char* e = getenv("AUDIO_PRIO");
      if (!(e && *e == '0')) {
          SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL);
          HMODULE av = LoadLibraryA("avrt.dll");
          if (av) {
              typedef HANDLE (WINAPI *AvSetFn)(LPCSTR, LPDWORD);
              AvSetFn f = (AvSetFn)GetProcAddress(av, "AvSetMmThreadCharacteristicsA");
              DWORD idx = 0; if (f) f("Pro Audio", &idx);
          }
      } }
#endif
    { const char* e = getenv("AUDIO_PREPAD"); if (e) prime = atoi(e); }
    int primed = 0;
    uint64_t late_t0 = 0;
    long elastic_us = 6000;
    { const char* e = getenv("AUDIO_ELASTIC_US"); if (e) elastic_us = atol(e); }
    uint64_t next = audio_now_ns();
    unsigned long long n_blocks = 0, n_silent = 0, n_skips = 0;
    uint64_t stat_t0 = next;
    printf("[cellAudio] Mixing thread started (clock-paced, fifo prime=%d)\n", prime);
    /* v139 eager consumption (ABX 0x20; AUDIO_AHEAD_BLOCKS, default 14 = 75 ms of total queued audio): play137/138 [audio-ring] maps
     * show the game's mixer writing in BURSTS -- 0..8 blocks ahead of the read index, i.e. it fills the whole
     * 8-block port ring and then stalls for tens of ms; a stall longer than its lead plays as holes. While the
     * host FIFO holds fewer than AUDIO_AHEAD_BLOCKS blocks, a block that is already written is consumed (and
     * the read index advanced, event sent) at once instead of at its clock tick (bounded by the total queued
     * audio, FIFO + device), so the game runs further ahead and the queue rides out its stalls (normally 3-6
     * blocks are queued; the extra ~8-10 blocks = ~50 ms more stall tolerance, and that much more latency). */
    long ahead_blocks = 16;   /* TOTAL queued audio (host FIFO + device) the eager mode may build, in blocks (75 ms) */
    { const char* e = getenv("AUDIO_AHEAD_BLOCKS"); if (e) ahead_blocks = atol(e); if (ahead_blocks < 0) ahead_blocks = 0; if (ahead_blocks > 40) ahead_blocks = 40; }   /* v148: cap 20 -> 40 (FIFO now 64) */
    /* v148 AUDIO_STRETCH thresholds (blocks of FIFO + device queue): start below LO, full AUDIO_STRETCH_MAX at MIN */
    long st_lo = ahead_blocks ? ahead_blocks * 3 / 4 : 12, st_mn = 3;
    { const char* e = getenv("AUDIO_STRETCH_LO_BLOCKS"); if (e) st_lo = atol(e); }
    { const char* e = getenv("AUDIO_STRETCH_MIN_BLOCKS"); if (e) st_mn = atol(e); }
    if (st_mn < 0) st_mn = 0;
    if (st_lo <= st_mn) st_lo = st_mn + 1;
    const int stretch_on = audio_stretch_on();
    const float stretch_max = audio_stretch_max();
    fprintf(stderr, "[audio] v148 stretch %s: max %.2fx, starts below %ld blocks, full at %ld; ahead %ld blocks; +%d frames lookahead\n",
            stretch_on ? "ON" : "off", stretch_max, st_lo, st_mn, ahead_blocks, ST_HS + ST_OV);
    unsigned long long n_eager = 0;
    const int rate_on = audio_rate_on();
    const int peak_diag = audio_peak_diag_on();
    const long st_lo_frames = st_lo * (long)CELL_AUDIO_BLOCK_SAMPLES;
    const long st_mn_frames = st_mn * (long)CELL_AUDIO_BLOCK_SAMPLES;
    const long ahead_frames = ahead_blocks * (long)CELL_AUDIO_BLOCK_SAMPLES;
    while (s_mix_thread_running) {
        uint64_t now = audio_now_ns();
        int eager = 0;
        int cur_room = -1, cur_dq = -1;
        if (now < next) {
            extern volatile int g_abx;
            if (primed) (void)audio_backend_query(&cur_room, &cur_dq);
            long queued = (long)(s_fifo_w - s_fifo_r) * CELL_AUDIO_BLOCK_SAMPLES + (cur_dq > 0 ? cur_dq : 0);
            if (primed && ahead_blocks && (g_abx & 0x20) && cur_dq >= 0 && queued < ahead_frames && audio_ports_ready()) {
                eager = 1; n_eager++;
            } else {
                if (primed) audio_feed_device_cached(1, 1, cur_room, cur_dq);
                audio_sleep_short(next - now);
                continue;
            }
        }
        if (!eager && now - next > (uint64_t)AUDIO_MAX_CATCHUP_MS * 1000000ull) { next = now; n_skips++; late_t0 = 0; }

        /* v60: wait (bounded) for a late guest block instead of playing a hole. */
        if (elastic_us && primed && !eager) {
            (void)audio_backend_query(&cur_room, &cur_dq);
            long slack = (long)(s_fifo_w - s_fifo_r) * CELL_AUDIO_BLOCK_SAMPLES + (cur_dq > 0 ? cur_dq : 0);
            if (slack >= 2 * CELL_AUDIO_BLOCK_SAMPLES && audio_ports_late()) {
                if (!late_t0) late_t0 = now;
                if (now - late_t0 < (uint64_t)elastic_us * 1000ull) {
                    audio_feed_device_cached(1, 1, cur_room, cur_dq);
#ifdef _WIN32
                    Sleep(1);
#else
                    usleep(250);
#endif
                    continue;
                }
            }
            if (late_t0) { s_n_late_waits++; s_late_wait_us += (now - late_t0) / 1000; late_t0 = 0; }
        }

        { const unsigned long long g0 = s_n_late_gaps;
          audio_mix_one_block();
          /* v144: the 3rd hole in a row -> dump every guest PPU thread's current call (FREEZE_DUMP=1) */
          static int s_run = 0;
          if (PPU_MEM_UNLIKELY(s_n_late_gaps != g0)) { if (++s_run == 3) audio_cold_freeze_dump("audio holes"); }
          else s_run = 0; }
        n_blocks++;
        if (PPU_MEM_UNLIKELY(rate_on)) {
            if (audio_cold_block_is_silent(s_mix_buffer, 4)) n_silent++;
        }
        if (PPU_MEM_UNLIKELY(peak_diag)) audio_cold_peak_diag(s_mix_buffer);
        if (PPU_MEM_UNLIKELY(s_wav_out != NULL)) audio_cold_wav_write(s_mix_buffer);

        /* Single device padding query reused by stretch + feeder + rate log. */
        int post_room = -1, post_dq = 0;
        int have_post_q = 0;
        if (primed) {
            (void)audio_backend_query(&post_room, &post_dq);
            have_post_q = 1;
        }

        /* Into the FIFO. If the device runs slower than our clock the FIFO grows;
         * past 12 blocks (64 ms) drop the oldest block (rare: clock drift). */
        if (stretch_on) {            /* v148 */
            const long qf = (long)(s_fifo_w - s_fifo_r) * CELL_AUDIO_BLOCK_SAMPLES + (post_dq > 0 ? post_dq : 0);
            audio_stretch_push(s_mix_buffer, qf, st_lo_frames, st_mn_frames, primed, stretch_max);
        } else audio_fifo_push(s_mix_buffer);
        if (!primed && s_fifo_w - s_fifo_r >= (unsigned)prime) primed = 1;
        if (primed) audio_feed_device_cached(1, have_post_q, post_room, post_dq);

        audio_notify_event_queues();
        next += blk_ns;

        if (PPU_MEM_UNLIKELY(rate_on) && now - stat_t0 >= 5000000000ull) {
            audio_cold_rate_log_paced(&n_blocks, &n_silent, &n_skips, &n_eager,
                                      &stat_t0, now, have_post_q, post_dq, stretch_on);
        }
    }
    printf("[cellAudio] Mixing thread stopped\n");
}

static inline int audio_pace_enabled(void)
{
    static int v = -1;
    if (__builtin_expect(v < 0, 0)) { const char* e = getenv("AUDIO_PACE"); v = (e && *e == '0') ? 0 : 1; }
    return v;
}

#ifdef _WIN32
static unsigned __stdcall audio_mix_thread_func(void* arg)
{
    (void)arg;
    printf("[cellAudio] Mixing thread started\n");
    if (audio_pace_enabled()) { audio_mix_loop_paced(); return 0; }

    /* Pace to the device clock. The PS3 consumes one block every 5.33 ms;
     * the old Sleep(2)/Sleep(5) loop keyed on a queue depth the 1056-frame
     * WASAPI buffer can never reach, so it mixed ~225 blocks/s and the device
     * dropped the surplus: 20% of the audio thrown away, and a guest mixer
     * (GH3's FMOD) that could not keep ahead of the read index played gaps.
     * With no device, pace on the performance counter instead. */
    LARGE_INTEGER qf, q0; QueryPerformanceFrequency(&qf); QueryPerformanceCounter(&q0);
    unsigned long long blocks = 0;
    const int peak_diag = audio_peak_diag_on();
    const int rate_on = audio_rate_on();
    while (s_mix_thread_running) {
        const int room = audio_backend_room();
        if (room >= 0 && room < CELL_AUDIO_BLOCK_SAMPLES) { audio_backend_wait(); continue; }
        if (room < 0) {
            LARGE_INTEGER now; QueryPerformanceCounter(&now);
            const long long due = q0.QuadPart +
                (long long)(blocks * CELL_AUDIO_BLOCK_SAMPLES * qf.QuadPart / CELL_AUDIO_SAMPLE_RATE);
            if (now.QuadPart < due) { Sleep(1); continue; }
            /* More than 50 ms behind (device just went away, a debugger
             * stop): drop the backlog instead of mixing it in a burst. */
            if (now.QuadPart - due > qf.QuadPart / 20)
                q0.QuadPart = now.QuadPart -
                    (long long)(blocks * CELL_AUDIO_BLOCK_SAMPLES * qf.QuadPart / CELL_AUDIO_SAMPLE_RATE);
        }
        blocks++;
        /* Mix and submit one block */
        audio_mix_one_block();
        /* AUDIO_PEAK=1: report the mixed block's peak amplitude periodically so
         * "is any port producing sound" is answerable (LBP Bink movie audio). */
        if (PPU_MEM_UNLIKELY(peak_diag)) audio_cold_peak_diag(s_mix_buffer);
        /* AUDIO_WAV=<file>: append the final mix as raw f32le stereo 48 kHz
         * (ffmpeg -f f32le -ar 48000 -ac 2 -i <file>). */
        if (PPU_MEM_UNLIKELY(s_wav_out != NULL)) audio_cold_wav_write(s_mix_buffer);
        audio_backend_submit(s_mix_buffer, CELL_AUDIO_BLOCK_SAMPLES);
        /* AUDIO_RATE=1: blocks mixed vs real time, and frames dropped. */
        if (PPU_MEM_UNLIKELY(rate_on)) audio_cold_rate_log_win(s_mix_buffer);

        /* Notify event queues */
        audio_notify_event_queues();
    }

    printf("[cellAudio] Mixing thread stopped\n");
    return 0;
}
#else
static void* audio_mix_thread_func(void* arg)
{
    (void)arg;
    printf("[cellAudio] Mixing thread started\n");
    if (audio_pace_enabled()) { audio_mix_loop_paced(); return NULL; }

    while (s_mix_thread_running) {
        audio_mix_one_block();
        audio_backend_submit(s_mix_buffer, CELL_AUDIO_BLOCK_SAMPLES);
        audio_notify_event_queues();

        u32 queued = audio_backend_queued_samples();
        if (queued > CELL_AUDIO_BLOCK_SAMPLES * 4) {
            usleep(5000);
        } else {
            usleep(2000);
        }
    }

    printf("[cellAudio] Mixing thread stopped\n");
    return NULL;
}
#endif

static int audio_start_mix_thread(void)
{
    s_mix_thread_running = 1;

#ifdef _WIN32
    s_mix_thread = (HANDLE)_beginthreadex(NULL, 0, audio_mix_thread_func,
                                           NULL, 0, NULL);
    if (!s_mix_thread) {
        s_mix_thread_running = 0;
        return -1;
    }
#else
    if (pthread_create(&s_mix_thread, NULL, audio_mix_thread_func, NULL) != 0) {
        s_mix_thread_running = 0;
        return -1;
    }
    s_mix_thread_live = 1;
#endif
    return 0;
}

static void audio_stop_mix_thread(void)
{
    s_mix_thread_running = 0;
#ifdef _WIN32
    if (s_mix_thread) {
        WaitForSingleObject(s_mix_thread, 2000);
        CloseHandle(s_mix_thread);
        s_mix_thread = NULL;
    }
#else
    /* Same guard. Init leaves s_audio_initialized set even when the mixing
     * thread failed to start ("continuing silently" -- a title without audio
     * still runs), so Quit reaches here with s_mix_thread never assigned.
     * pthread_t has no null value to test, and joining an unset one, or
     * joining the same one twice, is undefined rather than an error the way
     * WaitForSingleObject on a null HANDLE is. */
    if (s_mix_thread_live) {
        pthread_join(s_mix_thread, NULL);
        s_mix_thread_live = 0;
    }
#endif
}

/* ---------------------------------------------------------------------------
 * API implementations
 * -----------------------------------------------------------------------*/

s32 cellAudioInit(void)
{
    /* PS3_NO_AUDIO=1: report that the audio library is unavailable. Middleware
     * that drives its mixer through SPU jobs will otherwise block the whole boot
     * waiting on work we cannot yet complete; failing here lets a title take its
     * silent path and keep going. Diagnostic first, workaround second. */
    if (getenv("PS3_NO_AUDIO")) {
        printf("[cellAudio] PS3_NO_AUDIO -- reporting audio unavailable\n");
        return (s32)CELL_AUDIO_ERROR_NOT_INIT;
    }
    printf("[cellAudio] Init()\n");

    if (s_audio_initialized)
        return CELL_AUDIO_ERROR_ALREADY_INIT;

    memset(s_ports, 0, sizeof(s_ports));
    memset(s_notify_queues, 0, sizeof(s_notify_queues));
    __atomic_store_n(&s_notify_count, 0, __ATOMIC_RELEASE);
    mutex_init(&s_audio_mutex);

    if (audio_backend_init() < 0) {
        fprintf(stderr, "[cellAudio] WARNING: Audio backend init failed, continuing silently\n");
        /* Don't fail -- games should still run without audio */
    }


#ifdef _WIN32
    { LARGE_INTEGER f, c;
      QueryPerformanceFrequency(&f); QueryPerformanceCounter(&c);
      s_audio_start_us = (u64)(c.QuadPart / f.QuadPart) * 1000000ULL +
          (u64)(c.QuadPart % f.QuadPart) * 1000000ULL / (u64)f.QuadPart; }
#else
    { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
      s_audio_start_us = (u64)ts.tv_sec * 1000000ULL + (u64)ts.tv_nsec / 1000ULL; }
#endif
    if (audio_start_mix_thread() < 0) {
        printf("[cellAudio] WARNING: Could not start mixing thread\n");
    }

    s_audio_initialized = 1;
    return CELL_OK;
}

s32 cellAudioQuit(void)
{
    printf("[cellAudio] Quit()\n");

    if (!s_audio_initialized)
        return CELL_AUDIO_ERROR_NOT_INIT;

    audio_stop_mix_thread();
    audio_backend_shutdown();

    /* Port buffers live in the guest vm_base arena (bump-allocated, not host
     * malloc) -- just drop the references; never free() them. */
    for (int i = 0; i < CELL_AUDIO_PORT_MAX; i++) {
        s_ports[i].buffer = NULL;
        __atomic_store_n(&s_ports[i].in_use, 0, __ATOMIC_RELAXED);
        __atomic_store_n(&s_ports[i].running, 0, __ATOMIC_RELAXED);
    }

    mutex_destroy(&s_audio_mutex);
    __atomic_store_n(&s_notify_count, 0, __ATOMIC_RELEASE);
    s_audio_initialized = 0;
    return CELL_OK;
}

s32 cellAudioPortOpen(const CellAudioPortParam* param, u32* portNum)
{
    if (!s_audio_initialized)
        return CELL_AUDIO_ERROR_NOT_INIT;

    /* param / portNum are GUEST addresses; translate, and read the BE u64 param
     * fields via vm_read64 (a raw param->nChannel faults / is host-endian). */
    uint32_t param_ea   = (uint32_t)(uintptr_t)param;
    uint32_t portNum_ea = (uint32_t)(uintptr_t)portNum;
    if (!param_ea || !portNum_ea)
        return CELL_AUDIO_ERROR_PARAM;

    u64 nch  = vm_read64(param_ea + 0);   /* nChannel */
    u64 nblk = vm_read64(param_ea + 8);   /* nBlock   */
    printf("[cellAudio] PortOpen(nChannel=%llu, nBlock=%llu)\n",
           (unsigned long long)nch, (unsigned long long)nblk);

    if (nch != CELL_AUDIO_PORT_2CH && nch != CELL_AUDIO_PORT_8CH)
        return CELL_AUDIO_ERROR_PARAM;
    if (nblk != CELL_AUDIO_BLOCK_8 && nblk != CELL_AUDIO_BLOCK_16 && nblk != CELL_AUDIO_BLOCK_32)
        return CELL_AUDIO_ERROR_PARAM;

    mutex_lock(&s_audio_mutex);

    /* Find a free port slot */
    s32 found = -1;
    for (u32 i = 0; i < CELL_AUDIO_PORT_MAX; i++) {
        if (!__atomic_load_n(&s_ports[i].in_use, __ATOMIC_RELAXED)) {
            found = (s32)i;
            break;
        }
    }

    if (found < 0) {
        mutex_unlock(&s_audio_mutex);
        return CELL_AUDIO_ERROR_PORT_FULL;
    }

    AudioPortSlot* port = &s_ports[found];
    port->running = 0;
    /* Store the decoded (host-endian) param values, not the raw BE guest bytes.
     * Publish in_use last (release) so lock-free getters see complete params. */
    memset(&port->param, 0, sizeof(port->param));
    port->param.nChannel = nch;
    port->param.nBlock   = nblk;
    __atomic_store_n(&port->read_index, 0, __ATOMIC_RELAXED);
    port->write_index = 0;
    __atomic_store_n(&port->in_use, 1, __ATOMIC_RELEASE);

    /* Allocate the audio buffer in GUEST memory so portAddr/readIndexAddr are
     * real guest addresses (the game's mixer -- FMOD here -- writes PCM there
     * and validates them as 1 MB-aligned guest pointers; a host pointer trips
     * its "invalid parameter" check). Bump from a free main-memory window; the
     * host-side `buffer` is just the vm_base view of the same bytes. */
    u32 buf_samples = (u32)(nblk * CELL_AUDIO_BLOCK_SAMPLES * nch);
    port->buf_size = buf_samples * (u32)sizeof(float);

    /* Keep audio outside sys_memory (0x40000000..0x50000000), the HLE heap
     * (0x50000000..0x58000000), and sys_vm (0x60000000..0x70000000).
     * Reserve two 1-MB pages per port so reopening reuses its own storage. */
    u32 guest_buf = 0x58000000u + (u32)found * 0x200000u;
    u32 guest_ridx = guest_buf + 0x100000u;
    if (vm_commit(guest_buf, 0x200000u) != CELL_OK) {
        __atomic_store_n(&port->in_use, 0, __ATOMIC_RELEASE);
        mutex_unlock(&s_audio_mutex);
        return CELL_AUDIO_ERROR_AUDIOSYSTEM;
    }

    port->buffer = (float*)(vm_base + guest_buf);     /* host view of guest buffer */
    memset(port->buffer, 0, port->buf_size);
    vm_write64(guest_ridx, 0);                        /* read index counter (u64, see below) */

    port->port_addr     = guest_buf;
    port->read_idx_addr = guest_ridx;

    vm_write32(portNum_ea, (u32)found);   /* guest out-param */

    mutex_unlock(&s_audio_mutex);
    return CELL_OK;
}

s32 cellAudioPortClose(u32 portNum)
{
    printf("[cellAudio] PortClose(port=%u)\n", portNum);

    if (!s_audio_initialized)
        return CELL_AUDIO_ERROR_NOT_INIT;

    if (portNum >= CELL_AUDIO_PORT_MAX)
        return CELL_AUDIO_ERROR_PORT_NOT_OPEN;

    mutex_lock(&s_audio_mutex);

    if (!s_ports[portNum].in_use) {
        mutex_unlock(&s_audio_mutex);
        return CELL_AUDIO_ERROR_PORT_NOT_OPEN;
    }

    /* buffer points INTO the guest vm_base arena (reserved per port in PortOpen),
     * not a host malloc -- do NOT free() it (that corrupts the host heap).
     * The guest window is reclaimed wholesale when vm_base is released. */
    s_ports[portNum].buffer = NULL;

    __atomic_store_n(&s_ports[portNum].in_use, 0, __ATOMIC_RELEASE);
    __atomic_store_n(&s_ports[portNum].running, 0, __ATOMIC_RELAXED);

    mutex_unlock(&s_audio_mutex);
    return CELL_OK;
}

s32 cellAudioPortStart(u32 portNum)
{
    printf("[cellAudio] PortStart(port=%u)\n", portNum);

    if (!s_audio_initialized)
        return CELL_AUDIO_ERROR_NOT_INIT;

    if (portNum >= CELL_AUDIO_PORT_MAX ||
        !__atomic_load_n(&s_ports[portNum].in_use, __ATOMIC_ACQUIRE))
        return CELL_AUDIO_ERROR_PORT_NOT_OPEN;

    if (__atomic_load_n(&s_ports[portNum].running, __ATOMIC_RELAXED))
        return CELL_AUDIO_ERROR_PORT_ALREADY_RUN;

    mutex_lock(&s_audio_mutex);
    __atomic_store_n(&s_ports[portNum].running, 1, __ATOMIC_RELEASE);
    mutex_unlock(&s_audio_mutex);

    return CELL_OK;
}

s32 cellAudioPortStop(u32 portNum)
{
    printf("[cellAudio] PortStop(port=%u)\n", portNum);

    if (!s_audio_initialized)
        return CELL_AUDIO_ERROR_NOT_INIT;

    if (portNum >= CELL_AUDIO_PORT_MAX ||
        !__atomic_load_n(&s_ports[portNum].in_use, __ATOMIC_ACQUIRE))
        return CELL_AUDIO_ERROR_PORT_NOT_OPEN;

    if (!__atomic_load_n(&s_ports[portNum].running, __ATOMIC_RELAXED))
        return CELL_AUDIO_ERROR_PORT_NOT_RUN;

    mutex_lock(&s_audio_mutex);
    __atomic_store_n(&s_ports[portNum].running, 0, __ATOMIC_RELEASE);
    mutex_unlock(&s_audio_mutex);

    return CELL_OK;
}

s32 cellAudioGetPortBlockTag(u32 portNum, u64 blockNo, u64* tag)
{
    uint32_t tag_ea = (uint32_t)(uintptr_t)tag;
    if (PPU_MEM_UNLIKELY(!s_audio_initialized))
        return CELL_AUDIO_ERROR_NOT_INIT;
    if (PPU_MEM_UNLIKELY(portNum >= CELL_AUDIO_PORT_MAX))
        return CELL_AUDIO_ERROR_PARAM;
    AudioPortSlot* port = &s_ports[portNum];
    if (PPU_MEM_UNLIKELY(!__atomic_load_n(&port->in_use, __ATOMIC_ACQUIRE)))
        return CELL_AUDIO_ERROR_PORT_NOT_OPEN;
    if (PPU_MEM_UNLIKELY(!tag_ea))
        return CELL_AUDIO_ERROR_PARAM;

    /* Lock-free snapshot: the mixer publishes read_index atomically, and the
     * port params are immutable while in_use is set. */
    const u64 nblk = __builtin_expect(port->param.nBlock != 0, 1) ? port->param.nBlock : 1;
    if (PPU_MEM_UNLIKELY(blockNo >= nblk))
        return CELL_AUDIO_ERROR_PARAM;
    const u64 ridx = __atomic_load_n(&port->read_index, __ATOMIC_RELAXED);
    const u64 rem = __builtin_expect((nblk & (nblk - 1u)) == 0u, 1)
                  ? (ridx & (nblk - 1u)) : (ridx % nblk);
    u64 t = ridx + blockNo - rem;
    if (blockNo < rem) t += nblk;

    vm_write64(tag_ea, t);
    return CELL_OK;
}

/* Exact unsigned division by 48000 (magic multiplier), avoiding the 64-bit
 * divq GCC emits when this expression is placed in a cold partition. */
static inline u64 audio_tag_to_us(u64 tag)
{
    const u64 x = tag * 256000000ULL;
#if defined(__SIZEOF_INT128__)
    return (u64)(((unsigned __int128)x * 0xAEC33E1F671529A5ULL) >> 79);
#else
    return x / 48000ULL;
#endif
}

s32 cellAudioGetPortTimestamp(u32 portNum, u64 tag, u64* stamp)
{
    uint32_t stamp_ea = (uint32_t)(uintptr_t)stamp;
    if (PPU_MEM_UNLIKELY(!s_audio_initialized))
        return CELL_AUDIO_ERROR_NOT_INIT;
    if (PPU_MEM_UNLIKELY(portNum >= CELL_AUDIO_PORT_MAX))
        return CELL_AUDIO_ERROR_PARAM;
    AudioPortSlot* port = &s_ports[portNum];
    if (PPU_MEM_UNLIKELY(!__atomic_load_n(&port->in_use, __ATOMIC_ACQUIRE)))
        return CELL_AUDIO_ERROR_PORT_NOT_OPEN;
    if (PPU_MEM_UNLIKELY(!stamp_ea))
        return CELL_AUDIO_ERROR_PARAM;

    const u64 global_counter = __atomic_load_n(&port->read_index, __ATOMIC_RELAXED);
    if (PPU_MEM_UNLIKELY(tag > global_counter))
        return CELL_AUDIO_ERROR_TAG_NOT_FOUND;

    u64 t = s_audio_start_us + audio_tag_to_us(tag);
    vm_write64(stamp_ea, t);
    return CELL_OK;
}

/* cellAudioCreateNotifyEventQueue(sys_event_queue_t* id, u64* key)
 *
 * Creates the queue the game will block on for audio-period events, and
 * registers it for notification in one step -- the game never calls
 * SetNotifyEventQueue for this one.
 *
 * This was missing entirely. YDKJ imports it, got the unimplemented-NID path,
 * and then blocked on an id nothing had created: sys_event_queue_receive
 * answered CELL_ESRCH every time and the title logged 1.7 MILLION
 * "ERROR - LIBAUDIO DROPOUT" lines in a 60 s run.
 *
 * Both params are GUEST addresses and both are big-endian out-values; the id
 * is 32-bit and the key 64-bit, so they cannot be written with a plain store. */
s32 cellAudioCreateNotifyEventQueue(u32* id, u64* key)
{
    uint32_t id_ea  = (uint32_t)(uintptr_t)id;
    uint32_t key_ea = (uint32_t)(uintptr_t)key;

    printf("[cellAudio] CreateNotifyEventQueue(id_ea=0x%08X key_ea=0x%08X)\n",
           id_ea, key_ea);

    if (!s_audio_initialized)
        return CELL_AUDIO_ERROR_NOT_INIT;
    if (!id_ea || !key_ea)
        return CELL_AUDIO_ERROR_PARAM;

    /* A distinct key per queue: the notify path resolves queues BY KEY, and the
     * game creates its other queues with key 0, so reusing 0 here would make
     * find_queue_by_key ambiguous and post audio events to whichever matched. */
    static uint64_t s_next_key = 0x8000000000000001ull;
    uint64_t k = s_next_key++;

    uint32_t qid = sys_event_queue_create_direct(k, 8);
    if (!qid)
        return CELL_AUDIO_ERROR_EVENT_QUEUE;

    mutex_lock(&s_audio_mutex);
    int slot = -1;
    for (int i = 0; i < CELL_AUDIO_MAX_NOTIFY_EVENT_QUEUES; i++) {
        if (!s_notify_queues[i].in_use) { slot = i; break; }
    }
    if (slot < 0) { mutex_unlock(&s_audio_mutex); return CELL_AUDIO_ERROR_PARAM; }
    __atomic_store_n(&s_notify_queues[slot].key, k, __ATOMIC_RELAXED);
    __atomic_store_n(&s_notify_queues[slot].in_use, 1, __ATOMIC_RELEASE);
    __atomic_add_fetch(&s_notify_count, 1, __ATOMIC_RELEASE);
    mutex_unlock(&s_audio_mutex);

    vm_write32(id_ea, qid);
    vm_write64(key_ea, k);
    printf("[cellAudio] CreateNotifyEventQueue -> id=%u key=0x%llX\n",
           qid, (unsigned long long)k);
    return CELL_OK;
}

s32 cellAudioSetNotifyEventQueue(u64 key)
{
    printf("[cellAudio] SetNotifyEventQueue(key=0x%llX)\n",
           (unsigned long long)key);

    if (!s_audio_initialized)
        return CELL_AUDIO_ERROR_NOT_INIT;

    mutex_lock(&s_audio_mutex);

    for (int i = 0; i < CELL_AUDIO_MAX_NOTIFY_EVENT_QUEUES; i++) {
        if (!s_notify_queues[i].in_use) {
            __atomic_store_n(&s_notify_queues[i].key, key, __ATOMIC_RELAXED);
            __atomic_store_n(&s_notify_queues[i].in_use, 1, __ATOMIC_RELEASE);
            __atomic_add_fetch(&s_notify_count, 1, __ATOMIC_RELEASE);
            mutex_unlock(&s_audio_mutex);
            return CELL_OK;
        }
    }

    mutex_unlock(&s_audio_mutex);
    return CELL_AUDIO_ERROR_PARAM; /* no free slots */
}

s32 cellAudioRemoveNotifyEventQueue(u64 key)
{
    printf("[cellAudio] RemoveNotifyEventQueue(key=0x%llX)\n",
           (unsigned long long)key);

    if (!s_audio_initialized)
        return CELL_AUDIO_ERROR_NOT_INIT;

    mutex_lock(&s_audio_mutex);

    for (int i = 0; i < CELL_AUDIO_MAX_NOTIFY_EVENT_QUEUES; i++) {
        if (s_notify_queues[i].in_use && s_notify_queues[i].key == key) {
            __atomic_store_n(&s_notify_queues[i].in_use, 0, __ATOMIC_RELEASE);
            __atomic_sub_fetch(&s_notify_count, 1, __ATOMIC_RELEASE);
            mutex_unlock(&s_audio_mutex);
            return CELL_OK;
        }
    }

    mutex_unlock(&s_audio_mutex);
    return CELL_AUDIO_ERROR_PARAM;
}

static PPU_MEM_NOINLINE void audio_cold_log_port_config(u32 portNum, u32 status,
                                                        u32 portaddr, u32 ridx_addr)
{
    static int _n = 0;
    if (_n < 24 && _n++ < 24)
        fprintf(stderr, "[cellAudio] GetPortConfig(port=%u) status=%s bufEA=0x%08X ridxEA=0x%08X\n",
                portNum, status == CELL_AUDIO_STATUS_RUN ? "RUN" : "READY",
                portaddr, ridx_addr);
}

s32 cellAudioGetPortConfig(u32 portNum, CellAudioPortConfig* config)
{
    if (!s_audio_initialized)
        return CELL_AUDIO_ERROR_NOT_INIT;

    if (portNum >= CELL_AUDIO_PORT_MAX ||
        !__atomic_load_n(&s_ports[portNum].in_use, __ATOMIC_ACQUIRE))
        return CELL_AUDIO_ERROR_PORT_NOT_OPEN;

    if (!config)
        return CELL_AUDIO_ERROR_PARAM;

    /* `config` is a GUEST address; write the BE struct field-by-field at its
     * guest offsets (8-byte aligned u64s). */
    uint32_t cfg = (uint32_t)(uintptr_t)config;
    if (!cfg)
        return CELL_AUDIO_ERROR_PARAM;

    mutex_lock(&s_audio_mutex);
    AudioPortSlot* port = &s_ports[portNum];
    const u32 ridx_addr = (u32)port->read_idx_addr;
    const u32 status    = port->running ? CELL_AUDIO_STATUS_RUN : CELL_AUDIO_STATUS_READY;
    const u64 nchannel  = port->param.nChannel;
    const u64 nblock    = port->param.nBlock;
    const u32 portsize  = port->buf_size;
    const u32 portaddr  = (u32)port->port_addr;
    mutex_unlock(&s_audio_mutex);

    /* CellAudioPortConfig (cell/audio.h). sys_addr_t is uintptr_t, which on the
     * 32-bit PPU ABI is FOUR bytes -- not eight. Writing the two sys_addr_t
     * fields as u64 shifted every field past it and left the game reading the
     * high (zero) half of readIndexAddr as its pointer:
     *   sys_addr_t readIndexAddr;  u32 @  0
     *   uint32_t   status;         u32 @  4
     *   uint64_t   nChannel;       u64 @  8
     *   uint64_t   nBlock;         u64 @ 16
     *   uint32_t   portSize;       u32 @ 24
     *   sys_addr_t portAddr;       u32 @ 28      -> 32 bytes */
    vm_write32(cfg +  0, ridx_addr);                          /* readIndexAddr */
    vm_write32(cfg +  4, status);                             /* status */
    vm_write64(cfg +  8, nchannel);                           /* nChannel */
    vm_write64(cfg + 16, nblock);                             /* nBlock */
    vm_write32(cfg + 24, portsize);                           /* portSize */
    vm_write32(cfg + 28, portaddr);                           /* portAddr */

    audio_cold_log_port_config(portNum, status, portaddr, ridx_addr);
    return CELL_OK;
}

s32 cellAudioPortGetStatus(u32 portNum, u32* status)
{
    if (PPU_MEM_UNLIKELY(!s_audio_initialized))
        return CELL_AUDIO_ERROR_NOT_INIT;

    if (PPU_MEM_UNLIKELY(portNum >= CELL_AUDIO_PORT_MAX || !status))
        return CELL_AUDIO_ERROR_PARAM;

    u32 st;
    if (PPU_MEM_UNLIKELY(!__atomic_load_n(&s_ports[portNum].in_use, __ATOMIC_ACQUIRE)))
        st = CELL_AUDIO_STATUS_CLOSE;
    else if (PPU_MEM_UNLIKELY(__atomic_load_n(&s_ports[portNum].running, __ATOMIC_RELAXED)))
        st = CELL_AUDIO_STATUS_RUN;
    else
        st = CELL_AUDIO_STATUS_READY;

    /* Single guest store path: avoids triplicating vm_write32's inline
     * coherency probe/cold slow call in this frequently polled query. */
    vm_write32((u32)(uintptr_t)status, st);
    return CELL_OK;
}

s32 cellAudioSetPersonalDevice(s32 iPersonalStream, s32 iDevice)
{
    (void)iPersonalStream;
    (void)iDevice;
    printf("[cellAudio] SetPersonalDevice(stream=%d, device=%d) - stub\n",
           iPersonalStream, iDevice);
    return CELL_OK;
}

s32 cellAudioUnsetPersonalDevice(s32 iPersonalStream)
{
    (void)iPersonalStream;
    printf("[cellAudio] UnsetPersonalDevice(stream=%d) - stub\n", iPersonalStream);
    return CELL_OK;
}
