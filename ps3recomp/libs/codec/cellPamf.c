/*
 * ps3recomp - cellPamf HLE implementation
 *
 * Parses PAMF container headers to extract stream information.
 * The actual PAMF header format is parsed to provide correct stream
 * counts and codec parameters to cellDmux/cellVdec/cellAdec.
 */

#include "cellPamf.h"
#include "../../runtime/ppu/ppu_memory.h"   /* GUEST_PTR, vm_write*: guest EA -> host pointer */
#include <stdio.h>
#include <stdlib.h>   /* getenv */
#include <string.h>

/* Cached opt-in trace flag: PS3_VERBOSE truthy enables per-call logs.
 * Resolving the env var is outlined so hot entry frames only test one int. */
static int s_pamf_verbose = -1;

static PPU_MEM_NOINLINE int pamf_trace_resolve(void)
{
    const char* e = getenv("PS3_VERBOSE");
    const int v = (e && e[0] && e[0] != '0') ? 1 : 0;
#if defined(__GNUC__) || defined(__clang__)
    __atomic_store_n(&s_pamf_verbose, v, __ATOMIC_RELAXED);
#else
    s_pamf_verbose = v;
#endif
    return v;
}

static inline int pamf_trace_on(void)
{
#if defined(__GNUC__) || defined(__clang__)
    const int v = __atomic_load_n(&s_pamf_verbose, __ATOMIC_RELAXED);
#else
    const int v = s_pamf_verbose;
#endif
    if (PPU_MEM_UNLIKELY(v < 0))
        return pamf_trace_resolve();
    return v;
}

/* ---------------------------------------------------------------------------
 * PAMF file header layout (big-endian on disc)
 *
 * Offset  Size  Description
 * 0x00    4     Magic "PAMF"
 * 0x04    4     Version (typically 0x00040100)
 * 0x08    4     Data offset (header size / start of mux data)
 * 0x0C    4     Data size
 * 0x10    4     Stream descriptor table offset
 * 0x14    2     Number of streams
 * 0x18    4     Presentation start time (90kHz ticks)
 * 0x1C    4     Presentation end time (90kHz ticks)
 * 0x20    4     Mux rate (bytes/sec)
 * 0x24    4     EP table offset
 * 0x28    4     EP count
 *
 * We access these via raw byte offsets rather than a packed struct to
 * avoid alignment/padding issues across compilers.
 * -----------------------------------------------------------------------*/

#define PAMF_OFF_MAGIC            0x00
#define PAMF_OFF_VERSION          0x04
#define PAMF_OFF_DATA_OFFSET      0x08
#define PAMF_OFF_DATA_SIZE        0x0C
#define PAMF_OFF_STREAM_TABLE     0x10
#define PAMF_OFF_NUM_STREAMS      0x14
#define PAMF_OFF_PRESENT_START    0x18
#define PAMF_OFF_PRESENT_END      0x1C
#define PAMF_OFF_MUX_RATE         0x20
#define PAMF_OFF_EP_OFFSET        0x24
#define PAMF_OFF_EP_COUNT         0x28

/* Minimum valid header size (enough to read all fields above) */
#define PAMF_MIN_HEADER_SIZE      0x2C

/* Stream descriptor size (fixed 24 bytes per descriptor) */
#define PAMF_STREAM_DESC_SIZE     24

/* Raw stream type values in the PAMF file (different from SDK constants!) */
#define PAMF_RAW_TYPE_AVC         1
#define PAMF_RAW_TYPE_M2V         2
#define PAMF_RAW_TYPE_ATRAC3PLUS  3
#define PAMF_RAW_TYPE_AC3         4
#define PAMF_RAW_TYPE_LPCM        5
#define PAMF_RAW_TYPE_USERDATA    6

/* ---------------------------------------------------------------------------
 * Endian helpers (PAMF is big-endian)
 * -----------------------------------------------------------------------*/
static inline u32 be32(const void* p)
{
    const u8* b = (const u8*)p;
    return ((u32)b[0] << 24) | ((u32)b[1] << 16) | ((u32)b[2] << 8) | b[3];
}

static inline u16 be16(const void* p)
{
    const u8* b = (const u8*)p;
    return (u16)(((u16)b[0] << 8) | b[1]);
}

/* ---------------------------------------------------------------------------
 * Raw-type to SDK-type conversion. One 256-byte table encodes (SDK type + 1)
 * so unknown raw bytes are a single zero load with no range branch; the
 * stream scans compare against the same encoded value.
 * -----------------------------------------------------------------------*/
static const u8 s_pamf_raw_type_map[256] = {
    [PAMF_RAW_TYPE_AVC]        = (u8)(CELL_PAMF_STREAM_TYPE_AVC + 1u),
    [PAMF_RAW_TYPE_M2V]        = (u8)(CELL_PAMF_STREAM_TYPE_M2V + 1u),
    [PAMF_RAW_TYPE_ATRAC3PLUS] = (u8)(CELL_PAMF_STREAM_TYPE_ATRAC3PLUS + 1u),
    [PAMF_RAW_TYPE_AC3]        = (u8)(CELL_PAMF_STREAM_TYPE_AC3 + 1u),
    [PAMF_RAW_TYPE_LPCM]       = (u8)(CELL_PAMF_STREAM_TYPE_PAMF_LPCM + 1u),
    [PAMF_RAW_TYPE_USERDATA]   = (u8)(CELL_PAMF_STREAM_TYPE_USER_DATA + 1u),
};

static inline s32 raw_type_to_sdk(u8 rawType)
{
    const u8 v = s_pamf_raw_type_map[rawType];
    return v ? (s32)(v - 1u) : -1;
}

static inline u8 sdk_type_code(u8 streamType)
{
    return streamType <= CELL_PAMF_STREAM_TYPE_USER_DATA
         ? (u8)(streamType + 1u) : 0u;
}

/* Inverse of the nonzero entries in s_pamf_raw_type_map. The two tables are
 * one-to-one above zero, so scan loops can compare the raw descriptor byte
 * directly instead of chasing a dependent table load per descriptor. */
static inline u8 sdk_code_to_raw_type(u8 code)
{
    if (code == (u8)(CELL_PAMF_STREAM_TYPE_PAMF_LPCM + 1u))
        return PAMF_RAW_TYPE_LPCM;
    if (code == (u8)(CELL_PAMF_STREAM_TYPE_AC3 + 1u))
        return PAMF_RAW_TYPE_AC3;
    return code;
}

/* ---------------------------------------------------------------------------
 * Reader state lives HOST-side, keyed by the guest EA.
 *
 * The title allocates a CellPamfReader and passes its address in. Our
 * CellPamfReader is a HOST-layout struct -- an 8-byte void* first member, 32
 * bytes total -- while the guest's is 28 bytes with a 4-byte pointer. So we
 * cannot simply translate the pointer and write through it: that stores four
 * bytes past the end of the caller's struct, and the pamfAddr field would hold
 * a 64-bit host pointer the guest could never use. Key off the EA instead and
 * never write the guest's copy; the title treats the reader as opaque.
 *
 * ponytail: linear scan over 8 slots. A title juggling more PAMF readers than
 * that wants a hash; nothing has needed even two.
 * -----------------------------------------------------------------------*/
#define PAMF_MAX_READERS 8
/* Keep the keys in one cache line so slot lookup never drags the 32-byte
 * reader bodies into cache; guest reader EAs are never zero. */
static u32 s_reader_ea[PAMF_MAX_READERS];
static CellPamfReader s_readers[PAMF_MAX_READERS];
static int s_last_reader = -1;

static inline int pamf_last_reader_get(void)
{
#if defined(__GNUC__) || defined(__clang__)
    return __atomic_load_n(&s_last_reader, __ATOMIC_RELAXED);
#else
    return s_last_reader;
#endif
}

static inline void pamf_last_reader_set(int idx)
{
#if defined(__GNUC__) || defined(__clang__)
    __atomic_store_n(&s_last_reader, idx, __ATOMIC_RELAXED);
#else
    s_last_reader = idx;
#endif
}

static PPU_MEM_NOINLINE CellPamfReader* pamf_host_slow(u32 ea)
{
    int free_slot = -1;
    for (int i = 0; i < PAMF_MAX_READERS; i++) {
        const u32 slot_ea = s_reader_ea[i];
        if (slot_ea == ea) {
            pamf_last_reader_set(i);
            return &s_readers[i];
        }
        if (!slot_ea && free_slot < 0)
            free_slot = i;
    }
    if (free_slot >= 0) {
        s_reader_ea[free_slot] = ea;
        memset(&s_readers[free_slot], 0, sizeof(s_readers[free_slot]));
        pamf_last_reader_set(free_slot);
        return &s_readers[free_slot];
    }
    return NULL;
}

/* Keep the common MRU hit inline in each entry point; the scan/free-slot
 * bookkeeping lives out of line so tiny queries stay a handful of loads. */
static inline CellPamfReader* pamf_host(CellPamfReader* guest_ea)
{
    const u32 ea = (u32)(uintptr_t)guest_ea;
    if (!ea)
        return NULL;
    const int last = pamf_last_reader_get();
    if ((unsigned)last < PAMF_MAX_READERS && s_reader_ea[last] == ea)
        return &s_readers[last];
    return pamf_host_slow(ea);
}

/* Outlined cold trace helpers. */
static PPU_MEM_NOINLINE void pamf_trace_reader_init(const void* addr, u32 size)
{
    printf("[cellPamf] ReaderInitialize(addr=%p, size=%u)\n", addr, size);
}

static PPU_MEM_NOINLINE void pamf_trace_invalid_magic(u32 magic)
{
    printf("[cellPamf] Invalid PAMF magic: 0x%08X\n", magic);
}

static PPU_MEM_NOINLINE void pamf_trace_header(const u8* base, const CellPamfReader* r)
{
    const u32 version = be32(base + PAMF_OFF_VERSION);
    const u32 mux_rate = be32(base + PAMF_OFF_MUX_RATE);
    printf("[cellPamf] PAMF v%08X: %u streams, dataOffset=0x%X, dataSize=%u, "
           "streamTableOff=0x%X, muxRate=%u\n",
           version, r->numStreams, r->dataOffset, r->dataSize,
           r->streamTableOffset, mux_rate);
    for (u32 i = 0; i < r->numStreams; i++) {
        const u8* desc = base + r->streamTableOffset + i * PAMF_STREAM_DESC_SIZE;
        const u8 rawType = desc[0];
        const u8 channel = desc[1];
        const s32 sdkType = raw_type_to_sdk(rawType);
        printf("[cellPamf]   stream[%u]: rawType=%u (sdk=%d) channel=%u\n",
               i, rawType, sdkType, channel);
    }
}

/* --------------------------------------------------------------------------- 
 * Reader lifecycle
 * -----------------------------------------------------------------------*/

s32 cellPamfReaderInitialize(CellPamfReader* reader, void* pamfAddr,
                              u32 pamfSize, u32 attribute)
{
    reader = pamf_host(reader);
    (void)attribute;

    if (PPU_MEM_UNLIKELY(pamf_trace_on()))
        pamf_trace_reader_init(pamfAddr, pamfSize);

    if (!reader || !pamfAddr || pamfSize < PAMF_MIN_HEADER_SIZE)
        return (s32)CELL_PAMF_ERROR_INVALID_ARG;

    pamfAddr = GUEST_PTR(pamfAddr, void*);
    const u8* base = (const u8*)pamfAddr;

    /* Verify magic */
    u32 magic = be32(base + PAMF_OFF_MAGIC);
    if (magic != CELL_PAMF_MAGIC) {
        pamf_trace_invalid_magic(magic);
        return (s32)CELL_PAMF_ERROR_INVALID_HEADER;
    }

    reader->pamfAddr = pamfAddr;
    reader->pamfSize = pamfSize;
    reader->dataOffset = be32(base + PAMF_OFF_DATA_OFFSET);
    reader->dataSize = be32(base + PAMF_OFF_DATA_SIZE);
    reader->streamTableOffset = be32(base + PAMF_OFF_STREAM_TABLE);
    reader->numStreams = (u8)be16(base + PAMF_OFF_NUM_STREAMS);
    reader->currentStream = 0;
    reader->currentEP = 0;

    if (PPU_MEM_UNLIKELY(pamf_trace_on()))
        pamf_trace_header(base, reader);

    return CELL_OK;
}

s32 cellPamfReaderGetPresentationStartTime(CellPamfReader* reader, u64* startTime)
{
    reader = pamf_host(reader);
    if (!reader || !startTime)
        return (s32)CELL_PAMF_ERROR_INVALID_ARG;

    const u8* base = (const u8*)reader->pamfAddr;
    vm_write64((u32)(uintptr_t)startTime, (u64)be32(base + PAMF_OFF_PRESENT_START));
    return CELL_OK;
}

s32 cellPamfReaderGetPresentationEndTime(CellPamfReader* reader, u64* endTime)
{
    reader = pamf_host(reader);
    if (!reader || !endTime)
        return (s32)CELL_PAMF_ERROR_INVALID_ARG;

    const u8* base = (const u8*)reader->pamfAddr;
    vm_write64((u32)(uintptr_t)endTime, (u64)be32(base + PAMF_OFF_PRESENT_END));
    return CELL_OK;
}

u32 cellPamfReaderGetMuxRateBound(CellPamfReader* reader)
{
    reader = pamf_host(reader);
    if (!reader)
        return 0;

    const u8* base = (const u8*)reader->pamfAddr;
    return be32(base + PAMF_OFF_MUX_RATE);
}

/* ---------------------------------------------------------------------------
 * Stream queries
 * -----------------------------------------------------------------------*/

s32 cellPamfReaderGetNumberOfStreams(CellPamfReader* reader)
{
    reader = pamf_host(reader);
    if (!reader)
        return (s32)CELL_PAMF_ERROR_INVALID_ARG;

    return reader->numStreams;
}

s32 cellPamfReaderGetNumberOfSpecificStreams(CellPamfReader* reader, u8 streamType)
{
    reader = pamf_host(reader);
    if (!reader)
        return (s32)CELL_PAMF_ERROR_INVALID_ARG;

    const u8 want_code = sdk_type_code(streamType);
    if (!want_code)
        return 0;
    const u8 raw_want = sdk_code_to_raw_type(want_code);
    const u8* desc = (const u8*)reader->pamfAddr + reader->streamTableOffset;
    u32 count_streams = reader->numStreams;
    s32 count = 0;
    /* Stream descriptors are 24 bytes apart; peel four to cut loop control. */
    while (count_streams >= 4u) {
        count += (desc[0] == raw_want);
        count += (desc[24] == raw_want);
        count += (desc[48] == raw_want);
        count += (desc[72] == raw_want);
        desc += 4u * PAMF_STREAM_DESC_SIZE;
        count_streams -= 4u;
    }
    while (count_streams) {
        count += (desc[0] == raw_want);
        desc += PAMF_STREAM_DESC_SIZE;
        count_streams--;
    }
    return count;
}

s32 cellPamfReaderSetStreamWithType(CellPamfReader* reader, u8 streamType, u32 streamIndex)
{
    reader = pamf_host(reader);
    if (!reader)
        return (s32)CELL_PAMF_ERROR_INVALID_ARG;

    const u8 want_code = sdk_type_code(streamType);
    const u32 count_streams = reader->numStreams;
    if (!want_code || streamIndex >= count_streams)
        return (s32)CELL_PAMF_ERROR_STREAM_NOT_FOUND;
    const u8 raw_want = sdk_code_to_raw_type(want_code);
    const u8* desc = (const u8*)reader->pamfAddr + reader->streamTableOffset;
    u32 found = 0;
    u32 i = 0;
    /* Peel four descriptors to cut loop control in the stream lookup. */
    while (i + 4u <= count_streams) {
        if (desc[0] == raw_want) {
            if (found == streamIndex) {
                reader->currentStream = (u8)i;
                return CELL_OK;
            }
            found++;
        }
        if (desc[24] == raw_want) {
            if (found == streamIndex) {
                reader->currentStream = (u8)(i + 1u);
                return CELL_OK;
            }
            found++;
        }
        if (desc[48] == raw_want) {
            if (found == streamIndex) {
                reader->currentStream = (u8)(i + 2u);
                return CELL_OK;
            }
            found++;
        }
        if (desc[72] == raw_want) {
            if (found == streamIndex) {
                reader->currentStream = (u8)(i + 3u);
                return CELL_OK;
            }
            found++;
        }
        desc += 4u * PAMF_STREAM_DESC_SIZE;
        i += 4u;
    }
    for (; i < count_streams; i++, desc += PAMF_STREAM_DESC_SIZE) {
        if (desc[0] == raw_want) {
            if (found == streamIndex) {
                reader->currentStream = (u8)i;
                return CELL_OK;
            }
            found++;
        }
    }
    return (s32)CELL_PAMF_ERROR_STREAM_NOT_FOUND;
}

s32 cellPamfReaderSetStreamWithTypeAndChannel(CellPamfReader* reader, u8 streamType, u32 channel)
{
    /* Forward the GUEST pointer untouched: cellPamfReaderSetStreamWithType
     * resolves it itself, and pamf_host keys on the guest EA -- handing it an
     * already-resolved host pointer would key a second, empty slot. */
    return cellPamfReaderSetStreamWithType(reader, streamType, channel);
}

s32 cellPamfReaderSetStreamWithIndex(CellPamfReader* reader, u32 streamIndex)
{
    reader = pamf_host(reader);
    if (!reader)
        return (s32)CELL_PAMF_ERROR_INVALID_ARG;

    if (streamIndex >= reader->numStreams)
        return (s32)CELL_PAMF_ERROR_STREAM_NOT_FOUND;

    reader->currentStream = (u8)streamIndex;
    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * Sample rate / channel lookup helpers for audio descriptors
 * -----------------------------------------------------------------------*/
static const u16 s_pamf_audio_rate_map[3] = { 48000u, 44100u, 48000u };
static const u8  s_pamf_audio_ch_map[9]    = { 2u, 1u, 2u, 2u, 2u, 2u, 6u, 2u, 8u };
static const u8  s_pamf_lpcm_bits_map[3]  = { 16u, 16u, 24u };

static inline u32 audio_sample_rate(u8 code)
{
    return code <= 2u ? (u32)s_pamf_audio_rate_map[code] : 48000u;
}

static inline u8 audio_channels(u8 code)
{
    return code <= 8u ? s_pamf_audio_ch_map[code] : (u8)2u;
}

static inline u8 lpcm_bits(u8 code)
{
    return code <= 2u ? s_pamf_lpcm_bits_map[code] : (u8)16u;
}

static PPU_MEM_NOINLINE void pamf_trace_avc_info(const CellPamfAvcInfo* avc)
{
    printf("[cellPamf] AVC info: profile=%u level=%u %ux%u "
           "frameRate=%u aspect=%u\n",
           avc->profileIdc, avc->levelIdc,
           avc->horizontalSize, avc->verticalSize,
           avc->frameRateCode, avc->aspectRatioIdc);
}

static PPU_MEM_NOINLINE void pamf_trace_atrac3_info(const CellPamfAtrac3plusInfo* at3)
{
    printf("[cellPamf] ATRAC3+ info: %u ch, %u Hz\n",
           at3->numberOfChannels, at3->samplingFrequency);
}

static PPU_MEM_NOINLINE void pamf_trace_lpcm_info(const CellPamfLpcmInfo* lpcm)
{
    printf("[cellPamf] LPCM info: %u ch, %u Hz, %u bits\n",
           lpcm->numberOfChannels, lpcm->samplingFrequency,
           lpcm->bitsPerSample);
}

static PPU_MEM_NOINLINE void pamf_trace_ac3_info(const CellPamfAc3Info* ac3)
{
    printf("[cellPamf] AC3 info: %u ch, %u Hz\n",
           ac3->numberOfChannels, ac3->samplingFrequency);
}

/* ---------------------------------------------------------------------------
 * Stream info extraction — reads real codec parameters from descriptors
 *
 * Stream descriptor layout (24 bytes, big-endian):
 *   Byte  0:    stream type (raw: 1=AVC, 2=M2V, 3=ATRAC3+, 4=AC3, 5=LPCM)
 *   Byte  1:    channel index
 *   For AVC (type 1):
 *     Byte  2:  profileIdc (66=baseline, 77=main, 100=high)
 *     Byte  3:  levelIdc
 *     Byte  4:  frameMbsOnlyFlag (bit 7), videoSignalInfoFlag (bit 6)
 *     Byte  5:  frameRateCode (upper nibble), aspectRatioIdc (lower nibble)
 *     Bytes 6-7:   sarWidth  (be16)
 *     Bytes 8-9:   sarHeight (be16)
 *     Bytes 14-15:  horizontalSize (be16)
 *     Bytes 16-17:  verticalSize   (be16)
 *     Bytes 18-19:  frameCropLeft/Right
 *     Bytes 20-21:  frameCropTop/Bottom
 *   For ATRAC3+ (type 3) / AC3 (type 4):
 *     Byte 10:  channel configuration
 *     Byte 12:  sample rate code
 *   For LPCM (type 5):
 *     Byte 10:  channel configuration
 *     Byte 11:  bits-per-sample code
 *     Byte 12:  sample rate code
 * -----------------------------------------------------------------------*/

s32 cellPamfReaderGetStreamInfo(CellPamfReader* reader, void* info, u32 infoSize)
{
    reader = pamf_host(reader);
    if (!reader || !info)
        return (s32)CELL_PAMF_ERROR_INVALID_ARG;

    info = GUEST_PTR(info, void*);
    /* ponytail: the CellPamf*Info structs below are filled host-endian.
     * Their u8 fields are already right; the u16/u32 ones (horizontalSize,
     * samplingFreq, ...) still need a swap if a title ever reads them. */
    const u32 stream_idx = reader->currentStream;
    if (stream_idx >= reader->numStreams)
        return (s32)CELL_PAMF_ERROR_STREAM_NOT_FOUND;
    const u8* desc = (const u8*)reader->pamfAddr + reader->streamTableOffset
                   + stream_idx * PAMF_STREAM_DESC_SIZE;

    s32 sdkType = raw_type_to_sdk(desc[0]);

    switch (sdkType) {
    case CELL_PAMF_STREAM_TYPE_AVC:
        if (infoSize >= sizeof(CellPamfAvcInfo)) {
            CellPamfAvcInfo* avc = (CellPamfAvcInfo*)info;
            memset(avc, 0, sizeof(*avc));
            avc->profileIdc            = desc[2];
            avc->levelIdc              = desc[3];
            avc->frameMbsOnlyFlag      = (desc[4] >> 7) & 1;
            avc->videoSignalInfoFlag   = (desc[4] >> 6) & 1;
            avc->frameRateCode         = (desc[5] >> 4) & 0x0F;
            avc->aspectRatioIdc        = desc[5] & 0x0F;
            avc->sarWidth              = be16(desc + 6);
            avc->sarHeight             = be16(desc + 8);
            avc->horizontalSize        = be16(desc + 14);
            avc->verticalSize          = be16(desc + 16);
            avc->frameCropLeftOffset   = desc[18];
            avc->frameCropRightOffset  = desc[19];
            avc->frameCropTopOffset    = desc[20];
            avc->frameCropBottomOffset = desc[21];

            if (PPU_MEM_UNLIKELY(pamf_trace_on()))
                pamf_trace_avc_info(avc);
        }
        break;

    case CELL_PAMF_STREAM_TYPE_ATRAC3PLUS:
        if (infoSize >= sizeof(CellPamfAtrac3plusInfo)) {
            CellPamfAtrac3plusInfo* at3 = (CellPamfAtrac3plusInfo*)info;
            memset(at3, 0, sizeof(*at3));
            at3->numberOfChannels  = audio_channels(desc[10]);
            at3->samplingFrequency = audio_sample_rate(desc[12]);

            if (PPU_MEM_UNLIKELY(pamf_trace_on()))
                pamf_trace_atrac3_info(at3);
        }
        break;

    case CELL_PAMF_STREAM_TYPE_PAMF_LPCM:
        if (infoSize >= sizeof(CellPamfLpcmInfo)) {
            CellPamfLpcmInfo* lpcm = (CellPamfLpcmInfo*)info;
            memset(lpcm, 0, sizeof(*lpcm));
            lpcm->numberOfChannels  = audio_channels(desc[10]);
            lpcm->bitsPerSample     = lpcm_bits(desc[11]);
            lpcm->samplingFrequency = audio_sample_rate(desc[12]);

            if (PPU_MEM_UNLIKELY(pamf_trace_on()))
                pamf_trace_lpcm_info(lpcm);
        }
        break;

    case CELL_PAMF_STREAM_TYPE_AC3:
        if (infoSize >= sizeof(CellPamfAc3Info)) {
            CellPamfAc3Info* ac3 = (CellPamfAc3Info*)info;
            memset(ac3, 0, sizeof(*ac3));
            ac3->numberOfChannels  = audio_channels(desc[10]);
            ac3->samplingFrequency = audio_sample_rate(desc[12]);

            if (PPU_MEM_UNLIKELY(pamf_trace_on()))
                pamf_trace_ac3_info(ac3);
        }
        break;

    default:
        return (s32)CELL_PAMF_ERROR_NOT_AVAILABLE;
    }

    return CELL_OK;
}

s32 cellPamfReaderGetStreamIndex(CellPamfReader* reader)
{
    reader = pamf_host(reader);
    if (!reader)
        return (s32)CELL_PAMF_ERROR_INVALID_ARG;

    return reader->currentStream;
}

s32 cellPamfStreamTypeToEsFilterId(u8 streamType, u8 streamIndex,
                                     void* esFilterId)
{
    (void)streamType; (void)streamIndex;
    if (!esFilterId)
        return (s32)CELL_PAMF_ERROR_INVALID_ARG;

    /* Set filter ID bytes (type + index) */
    u8* id = (u8*)esFilterId;
    id[0] = streamType;
    id[1] = streamIndex;
    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * Entry point navigation
 * -----------------------------------------------------------------------*/

s32 cellPamfReaderGetNumberOfEp(CellPamfReader* reader, s32* numEp)
{
    reader = pamf_host(reader);
    if (!reader || !numEp)
        return (s32)CELL_PAMF_ERROR_INVALID_ARG;

    const u8* base = (const u8*)reader->pamfAddr;
    vm_write32((u32)(uintptr_t)numEp, be32(base + PAMF_OFF_EP_COUNT));
    return CELL_OK;
}

s32 cellPamfReaderGetEp(CellPamfReader* reader, u32 epIndex, CellPamfEp* ep)
{
    reader = pamf_host(reader);
    if (!reader || !ep)
        return (s32)CELL_PAMF_ERROR_INVALID_ARG;

    const u8* base = (const u8*)reader->pamfAddr;
    u32 epCount = be32(base + PAMF_OFF_EP_COUNT);
    if (epIndex >= epCount)
        return (s32)CELL_PAMF_ERROR_EP_NOT_FOUND;

    /* EP table entries are at epOffset, each 8 bytes (pts + offset) */
    u32 epTableOff = be32(base + PAMF_OFF_EP_OFFSET);
    const u8* epData = base + epTableOff + epIndex * 8;
    vm_write32((u32)(uintptr_t)ep + 0, be32(epData));
    vm_write32((u32)(uintptr_t)ep + 4, be32(epData + 4));
    return CELL_OK;
}
