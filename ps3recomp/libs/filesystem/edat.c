/* edat.c -- NPDRM (EDAT/SDAT) decryption. See edat.h for why this lives in the FS layer.
 *
 * The algorithm is the published one (RPCS3's Crypto/unedat.cpp is the clearest
 * write-up); the structure below follows it closely so the two can be diffed:
 *
 *   header  0x00  NPD: magic, version, license, type, content_id[0x30],
 *                      digest[0x10], title_hash[0x10], dev_hash[0x10], times
 *           0x80  EDAT: flags, block_size, file_size
 *   0x100         per-block metadata (0x10 bytes each: the block's hash)
 *   then          the encrypted blocks
 *
 * Per block: the block key is dev_hash[0..0xB] + the big-endian block index, AES-ECB
 * encrypted under the file key; the result is both the CBC key for the data and the
 * CMAC key for the block hash. The CBC IV is the NPD digest (version >= 2).
 *
 * AES-128, AES-CMAC, and SHA-1/HMAC-SHA1 are implemented here with runtime-dispatched
 * x86-64 AES-NI / SHA-NI kernels, ARMv8 Crypto Extensions kernels, and fast
 * L1d-resident portable T-table/unrolled fallbacks (including a fused portable
 * CMAC+CBC pass) so the runtime keeps no external crypto dependency. edat_selftest()
 * checks all primitives against their standard vectors before anything is decrypted.
 */

#include "edat.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#if defined(_MSC_VER)
  #include <intrin.h>
  #include <stdlib.h>
  #define EDAT_BSWAP32(x)      _byteswap_ulong(x)
  #define EDAT_BSWAP64(x)      _byteswap_uint64(x)
  #define EDAT_LOAD_RLX32(p)   (*(const volatile int*)(p))
  #define EDAT_STORE_RLX32(p,v) (*(volatile int*)(p) = (int)(v))
  #define EDAT_FSEEK(f, o)     _fseeki64((f), (__int64)(o), SEEK_SET)
#else
  #define EDAT_BSWAP32(x)      __builtin_bswap32(x)
  #define EDAT_BSWAP64(x)      __builtin_bswap64(x)
  #define EDAT_LOAD_RLX32(p)   __atomic_load_n((p), __ATOMIC_RELAXED)
  #define EDAT_STORE_RLX32(p,v) __atomic_store_n((p), (v), __ATOMIC_RELAXED)
  #define EDAT_FSEEK(f, o)     fseek((f), (long)(o), SEEK_SET)
#endif

#if defined(_MSC_VER)
  #define EDAT_FORCEINLINE __forceinline
#elif defined(__GNUC__) || defined(__clang__)
  #define EDAT_FORCEINLINE inline __attribute__((always_inline))
#else
  #define EDAT_FORCEINLINE inline
#endif

#if defined(__x86_64__) || defined(_M_X64)
  #define EDAT_X86_64 1
  #define EDAT_ARM64 0
  #include <immintrin.h>
  #if defined(__GNUC__) || defined(__clang__)
    #if !defined(_MSC_VER)
      #include <cpuid.h>
    #endif
    #define EDAT_TARGET_AES __attribute__((target("aes,sse4.1")))
    #define EDAT_TARGET_SHA __attribute__((target("sha,sse4.1,ssse3")))
  #else
    #define EDAT_TARGET_AES
    #define EDAT_TARGET_SHA
  #endif
#elif defined(__aarch64__) && !defined(__AARCH64EB__) && \
      (defined(__GNUC__) || defined(__clang__))
  #define EDAT_X86_64 0
  #define EDAT_ARM64 1
  #include <arm_neon.h>
  #if defined(__linux__) || defined(__ANDROID__)
    #include <sys/auxv.h>
  #endif
  #define EDAT_TARGET_AES __attribute__((target("arch=armv8-a+crypto")))
  #define EDAT_TARGET_SHA __attribute__((target("arch=armv8-a+crypto")))
#else
  #define EDAT_X86_64 0
  #define EDAT_ARM64 0
#endif

#define EDAT_HW_AES (EDAT_X86_64 || EDAT_ARM64)
#define EDAT_HW_SHA (EDAT_X86_64 || EDAT_ARM64)

/* ---------------------------------------------------------------------------
 * Runtime CPU feature detection (cached once, thread-safe)
 * -----------------------------------------------------------------------*/

#define EDAT_CPU_AES 1
#define EDAT_CPU_SHA 2

static int s_edat_cpu_caps = -1;

static int edat_cpu_features(void)
{
    int caps = EDAT_LOAD_RLX32(&s_edat_cpu_caps);
    if (caps >= 0) return caps;

    caps = 0;
#if EDAT_X86_64
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
  #if defined(_MSC_VER)
    int info[4] = {0};
    __cpuid(info, 0);
    unsigned int max_leaf = (unsigned int)info[0];
    if (max_leaf >= 1) {
        __cpuid(info, 1);
        ecx = (unsigned int)info[2];
        if ((ecx & (1u << 25)) && (ecx & (1u << 19)))
            caps |= EDAT_CPU_AES;
        if (max_leaf >= 7 && (ecx & (1u << 19)) && (ecx & (1u << 9))) {
            __cpuidex(info, 7, 0);
            ebx = (unsigned int)info[1];
            if (ebx & (1u << 29))
                caps |= EDAT_CPU_SHA;
        }
    }
  #else
    unsigned int max_leaf = __get_cpuid_max(0, NULL);
    if (max_leaf >= 1 && __get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
        if ((ecx & (1u << 25)) && (ecx & (1u << 19)))
            caps |= EDAT_CPU_AES;
        if (max_leaf >= 7 && (ecx & (1u << 19)) && (ecx & (1u << 9))) {
            if (__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx) && (ebx & (1u << 29)))
                caps |= EDAT_CPU_SHA;
        }
    }
  #endif
#elif EDAT_ARM64
  #if defined(__APPLE__)
    /* Every Apple Silicon part implements the ARMv8 crypto extensions. */
    caps = EDAT_CPU_AES | EDAT_CPU_SHA;
  #elif defined(__linux__) || defined(__ANDROID__)
    #ifndef AT_HWCAP
    #define AT_HWCAP 16
    #endif
    #ifndef HWCAP_AES
    #define HWCAP_AES (1ul << 3)
    #endif
    #ifndef HWCAP_SHA1
    #define HWCAP_SHA1 (1ul << 5)
    #endif
    unsigned long hwcap = getauxval(AT_HWCAP);
    if (hwcap & HWCAP_AES)  caps |= EDAT_CPU_AES;
    if (hwcap & HWCAP_SHA1) caps |= EDAT_CPU_SHA;
  #else
    #if defined(__ARM_FEATURE_AES) || defined(__ARM_FEATURE_CRYPTO)
      caps |= EDAT_CPU_AES;
    #endif
    #if defined(__ARM_FEATURE_SHA1) || defined(__ARM_FEATURE_CRYPTO)
      caps |= EDAT_CPU_SHA;
    #endif
  #endif
#endif
    EDAT_STORE_RLX32(&s_edat_cpu_caps, caps);
    return caps;
}

/* ---------------------------------------------------------------------------
 * Endian / rotate helpers
 * -----------------------------------------------------------------------*/

static inline uint32_t be32(const uint8_t* p)
{
    uint32_t v;
    memcpy(&v, p, 4);
    return EDAT_BSWAP32(v);
}

static inline uint64_t be64(const uint8_t* p)
{
    uint64_t v;
    memcpy(&v, p, 8);
    return EDAT_BSWAP64(v);
}

static inline void put_be32(uint8_t* p, uint32_t v)
{
    v = EDAT_BSWAP32(v);
    memcpy(p, &v, 4);
}

static inline void put_be64(uint8_t* p, uint64_t v)
{
    v = EDAT_BSWAP64(v);
    memcpy(p, &v, 8);
}

static inline uint32_t rol32(uint32_t v, int c) { return (v << c) | (v >> (32 - c)); }
static inline uint32_t ror32(uint32_t v, int c) { return (v >> c) | (v << (32 - c)); }

/* ---------------------------------------------------------------------------
 * AES-128 tables (const in .rodata -> thread-safe, 2.5 KiB total in L1d)
 * -----------------------------------------------------------------------*/

static const uint8_t AES_SBOX[256] = {
0x63,0x7c,0x77,0x7b,0xf2,0x6b,0x6f,0xc5,0x30,0x01,0x67,0x2b,0xfe,0xd7,0xab,0x76,
0xca,0x82,0xc9,0x7d,0xfa,0x59,0x47,0xf0,0xad,0xd4,0xa2,0xaf,0x9c,0xa4,0x72,0xc0,
0xb7,0xfd,0x93,0x26,0x36,0x3f,0xf7,0xcc,0x34,0xa5,0xe5,0xf1,0x71,0xd8,0x31,0x15,
0x04,0xc7,0x23,0xc3,0x18,0x96,0x05,0x9a,0x07,0x12,0x80,0xe2,0xeb,0x27,0xb2,0x75,
0x09,0x83,0x2c,0x1a,0x1b,0x6e,0x5a,0xa0,0x52,0x3b,0xd6,0xb3,0x29,0xe3,0x2f,0x84,
0x53,0xd1,0x00,0xed,0x20,0xfc,0xb1,0x5b,0x6a,0xcb,0xbe,0x39,0x4a,0x4c,0x58,0xcf,
0xd0,0xef,0xaa,0xfb,0x43,0x4d,0x33,0x85,0x45,0xf9,0x02,0x7f,0x50,0x3c,0x9f,0xa8,
0x51,0xa3,0x40,0x8f,0x92,0x9d,0x38,0xf5,0xbc,0xb6,0xda,0x21,0x10,0xff,0xf3,0xd2,
0xcd,0x0c,0x13,0xec,0x5f,0x97,0x44,0x17,0xc4,0xa7,0x7e,0x3d,0x64,0x5d,0x19,0x73,
0x60,0x81,0x4f,0xdc,0x22,0x2a,0x90,0x88,0x46,0xee,0xb8,0x14,0xde,0x5e,0x0b,0xdb,
0xe0,0x32,0x3a,0x0a,0x49,0x06,0x24,0x5c,0xc2,0xd3,0xac,0x62,0x91,0x95,0xe4,0x79,
0xe7,0xc8,0x37,0x6d,0x8d,0xd5,0x4e,0xa9,0x6c,0x56,0xf4,0xea,0x65,0x7a,0xae,0x08,
0xba,0x78,0x25,0x2e,0x1c,0xa6,0xb4,0xc6,0xe8,0xdd,0x74,0x1f,0x4b,0xbd,0x8b,0x8a,
0x70,0x3e,0xb5,0x66,0x48,0x03,0xf6,0x0e,0x61,0x35,0x57,0xb9,0x86,0xc1,0x1d,0x9e,
0xe1,0xf8,0x98,0x11,0x69,0xd9,0x8e,0x94,0x9b,0x1e,0x87,0xe9,0xce,0x55,0x28,0xdf,
0x8c,0xa1,0x89,0x0d,0xbf,0xe6,0x42,0x68,0x41,0x99,0x2d,0x0f,0xb0,0x54,0xbb,0x16 };

static const uint8_t AES_ISBOX[256] = {
0x52,0x09,0x6a,0xd5,0x30,0x36,0xa5,0x38,0xbf,0x40,0xa3,0x9e,0x81,0xf3,0xd7,0xfb,
0x7c,0xe3,0x39,0x82,0x9b,0x2f,0xff,0x87,0x34,0x8e,0x43,0x44,0xc4,0xde,0xe9,0xcb,
0x54,0x7b,0x94,0x32,0xa6,0xc2,0x23,0x3d,0xee,0x4c,0x95,0x0b,0x42,0xfa,0xc3,0x4e,
0x08,0x2e,0xa1,0x66,0x28,0xd9,0x24,0xb2,0x76,0x5b,0xa2,0x49,0x6d,0x8b,0xd1,0x25,
0x72,0xf8,0xf6,0x64,0x86,0x68,0x98,0x16,0xd4,0xa4,0x5c,0xcc,0x5d,0x65,0xb6,0x92,
0x6c,0x70,0x48,0x50,0xfd,0xed,0xb9,0xda,0x5e,0x15,0x46,0x57,0xa7,0x8d,0x9d,0x84,
0x90,0xd8,0xab,0x00,0x8c,0xbc,0xd3,0x0a,0xf7,0xe4,0x58,0x05,0xb8,0xb3,0x45,0x06,
0xd0,0x2c,0x1e,0x8f,0xca,0x3f,0x0f,0x02,0xc1,0xaf,0xbd,0x03,0x01,0x13,0x8a,0x6b,
0x3a,0x91,0x11,0x41,0x4f,0x67,0xdc,0xea,0x97,0xf2,0xcf,0xce,0xf0,0xb4,0xe6,0x73,
0x96,0xac,0x74,0x22,0xe7,0xad,0x35,0x85,0xe2,0xf9,0x37,0xe8,0x1c,0x75,0xdf,0x6e,
0x47,0xf1,0x1a,0x71,0x1d,0x29,0xc5,0x89,0x6f,0xb7,0x62,0x0e,0xaa,0x18,0xbe,0x1b,
0xfc,0x56,0x3e,0x4b,0xc6,0xd2,0x79,0x20,0x9a,0xdb,0xc0,0xfe,0x78,0xcd,0x5a,0xf4,
0x1f,0xdd,0xa8,0x33,0x88,0x07,0xc7,0x31,0xb1,0x12,0x10,0x59,0x27,0x80,0xec,0x5f,
0x60,0x51,0x7f,0xa9,0x19,0xb5,0x4a,0x0d,0x2d,0xe5,0x7a,0x9f,0x93,0xc9,0x9c,0xef,
0xa0,0xe0,0x3b,0x4d,0xae,0x2a,0xf5,0xb0,0xc8,0xeb,0xbb,0x3c,0x83,0x53,0x99,0x61,
0x17,0x2b,0x04,0x7e,0xba,0x77,0xd6,0x26,0xe1,0x69,0x14,0x63,0x55,0x21,0x0c,0x7d };

static const uint32_t AES_TE0[256] = {
0xc66363a5u,0xf87c7c84u,0xee777799u,0xf67b7b8du,0xfff2f20du,0xd66b6bbdu,0xde6f6fb1u,0x91c5c554u,
0x60303050u,0x02010103u,0xce6767a9u,0x562b2b7du,0xe7fefe19u,0xb5d7d762u,0x4dababe6u,0xec76769au,
0x8fcaca45u,0x1f82829du,0x89c9c940u,0xfa7d7d87u,0xeffafa15u,0xb25959ebu,0x8e4747c9u,0xfbf0f00bu,
0x41adadecu,0xb3d4d467u,0x5fa2a2fdu,0x45afafeau,0x239c9cbfu,0x53a4a4f7u,0xe4727296u,0x9bc0c05bu,
0x75b7b7c2u,0xe1fdfd1cu,0x3d9393aeu,0x4c26266au,0x6c36365au,0x7e3f3f41u,0xf5f7f702u,0x83cccc4fu,
0x6834345cu,0x51a5a5f4u,0xd1e5e534u,0xf9f1f108u,0xe2717193u,0xabd8d873u,0x62313153u,0x2a15153fu,
0x0804040cu,0x95c7c752u,0x46232365u,0x9dc3c35eu,0x30181828u,0x379696a1u,0x0a05050fu,0x2f9a9ab5u,
0x0e070709u,0x24121236u,0x1b80809bu,0xdfe2e23du,0xcdebeb26u,0x4e272769u,0x7fb2b2cdu,0xea75759fu,
0x1209091bu,0x1d83839eu,0x582c2c74u,0x341a1a2eu,0x361b1b2du,0xdc6e6eb2u,0xb45a5aeeu,0x5ba0a0fbu,
0xa45252f6u,0x763b3b4du,0xb7d6d661u,0x7db3b3ceu,0x5229297bu,0xdde3e33eu,0x5e2f2f71u,0x13848497u,
0xa65353f5u,0xb9d1d168u,0x00000000u,0xc1eded2cu,0x40202060u,0xe3fcfc1fu,0x79b1b1c8u,0xb65b5bedu,
0xd46a6abeu,0x8dcbcb46u,0x67bebed9u,0x7239394bu,0x944a4adeu,0x984c4cd4u,0xb05858e8u,0x85cfcf4au,
0xbbd0d06bu,0xc5efef2au,0x4faaaae5u,0xedfbfb16u,0x864343c5u,0x9a4d4dd7u,0x66333355u,0x11858594u,
0x8a4545cfu,0xe9f9f910u,0x04020206u,0xfe7f7f81u,0xa05050f0u,0x783c3c44u,0x259f9fbau,0x4ba8a8e3u,
0xa25151f3u,0x5da3a3feu,0x804040c0u,0x058f8f8au,0x3f9292adu,0x219d9dbcu,0x70383848u,0xf1f5f504u,
0x63bcbcdfu,0x77b6b6c1u,0xafdada75u,0x42212163u,0x20101030u,0xe5ffff1au,0xfdf3f30eu,0xbfd2d26du,
0x81cdcd4cu,0x180c0c14u,0x26131335u,0xc3ecec2fu,0xbe5f5fe1u,0x359797a2u,0x884444ccu,0x2e171739u,
0x93c4c457u,0x55a7a7f2u,0xfc7e7e82u,0x7a3d3d47u,0xc86464acu,0xba5d5de7u,0x3219192bu,0xe6737395u,
0xc06060a0u,0x19818198u,0x9e4f4fd1u,0xa3dcdc7fu,0x44222266u,0x542a2a7eu,0x3b9090abu,0x0b888883u,
0x8c4646cau,0xc7eeee29u,0x6bb8b8d3u,0x2814143cu,0xa7dede79u,0xbc5e5ee2u,0x160b0b1du,0xaddbdb76u,
0xdbe0e03bu,0x64323256u,0x743a3a4eu,0x140a0a1eu,0x924949dbu,0x0c06060au,0x4824246cu,0xb85c5ce4u,
0x9fc2c25du,0xbdd3d36eu,0x43acacefu,0xc46262a6u,0x399191a8u,0x319595a4u,0xd3e4e437u,0xf279798bu,
0xd5e7e732u,0x8bc8c843u,0x6e373759u,0xda6d6db7u,0x018d8d8cu,0xb1d5d564u,0x9c4e4ed2u,0x49a9a9e0u,
0xd86c6cb4u,0xac5656fau,0xf3f4f407u,0xcfeaea25u,0xca6565afu,0xf47a7a8eu,0x47aeaee9u,0x10080818u,
0x6fbabad5u,0xf0787888u,0x4a25256fu,0x5c2e2e72u,0x381c1c24u,0x57a6a6f1u,0x73b4b4c7u,0x97c6c651u,
0xcbe8e823u,0xa1dddd7cu,0xe874749cu,0x3e1f1f21u,0x964b4bddu,0x61bdbddcu,0x0d8b8b86u,0x0f8a8a85u,
0xe0707090u,0x7c3e3e42u,0x71b5b5c4u,0xcc6666aau,0x904848d8u,0x06030305u,0xf7f6f601u,0x1c0e0e12u,
0xc26161a3u,0x6a35355fu,0xae5757f9u,0x69b9b9d0u,0x17868691u,0x99c1c158u,0x3a1d1d27u,0x279e9eb9u,
0xd9e1e138u,0xebf8f813u,0x2b9898b3u,0x22111133u,0xd26969bbu,0xa9d9d970u,0x078e8e89u,0x339494a7u,
0x2d9b9bb6u,0x3c1e1e22u,0x15878792u,0xc9e9e920u,0x87cece49u,0xaa5555ffu,0x50282878u,0xa5dfdf7au,
0x038c8c8fu,0x59a1a1f8u,0x09898980u,0x1a0d0d17u,0x65bfbfdau,0xd7e6e631u,0x844242c6u,0xd06868b8u,
0x824141c3u,0x299999b0u,0x5a2d2d77u,0x1e0f0f11u,0x7bb0b0cbu,0xa85454fcu,0x6dbbbbd6u,0x2c16163au };

static const uint32_t AES_TD0[256] = {
0x51f4a750u,0x7e416553u,0x1a17a4c3u,0x3a275e96u,0x3bab6bcbu,0x1f9d45f1u,0xacfa58abu,0x4be30393u,
0x2030fa55u,0xad766df6u,0x88cc7691u,0xf5024c25u,0x4fe5d7fcu,0xc52acbd7u,0x26354480u,0xb562a38fu,
0xdeb15a49u,0x25ba1b67u,0x45ea0e98u,0x5dfec0e1u,0xc32f7502u,0x814cf012u,0x8d4697a3u,0x6bd3f9c6u,
0x038f5fe7u,0x15929c95u,0xbf6d7aebu,0x955259dau,0xd4be832du,0x587421d3u,0x49e06929u,0x8ec9c844u,
0x75c2896au,0xf48e7978u,0x99583e6bu,0x27b971ddu,0xbee14fb6u,0xf088ad17u,0xc920ac66u,0x7dce3ab4u,
0x63df4a18u,0xe51a3182u,0x97513360u,0x62537f45u,0xb16477e0u,0xbb6bae84u,0xfe81a01cu,0xf9082b94u,
0x70486858u,0x8f45fd19u,0x94de6c87u,0x527bf8b7u,0xab73d323u,0x724b02e2u,0xe31f8f57u,0x6655ab2au,
0xb2eb2807u,0x2fb5c203u,0x86c57b9au,0xd33708a5u,0x302887f2u,0x23bfa5b2u,0x02036abau,0xed16825cu,
0x8acf1c2bu,0xa779b492u,0xf307f2f0u,0x4e69e2a1u,0x65daf4cdu,0x0605bed5u,0xd134621fu,0xc4a6fe8au,
0x342e539du,0xa2f355a0u,0x058ae132u,0xa4f6eb75u,0x0b83ec39u,0x4060efaau,0x5e719f06u,0xbd6e1051u,
0x3e218af9u,0x96dd063du,0xdd3e05aeu,0x4de6bd46u,0x91548db5u,0x71c45d05u,0x0406d46fu,0x605015ffu,
0x1998fb24u,0xd6bde997u,0x894043ccu,0x67d99e77u,0xb0e842bdu,0x07898b88u,0xe7195b38u,0x79c8eedbu,
0xa17c0a47u,0x7c420fe9u,0xf8841ec9u,0x00000000u,0x09808683u,0x322bed48u,0x1e1170acu,0x6c5a724eu,
0xfd0efffbu,0x0f853856u,0x3daed51eu,0x362d3927u,0x0a0fd964u,0x685ca621u,0x9b5b54d1u,0x24362e3au,
0x0c0a67b1u,0x9357e70fu,0xb4ee96d2u,0x1b9b919eu,0x80c0c54fu,0x61dc20a2u,0x5a774b69u,0x1c121a16u,
0xe293ba0au,0xc0a02ae5u,0x3c22e043u,0x121b171du,0x0e090d0bu,0xf28bc7adu,0x2db6a8b9u,0x141ea9c8u,
0x57f11985u,0xaf75074cu,0xee99ddbbu,0xa37f60fdu,0xf701269fu,0x5c72f5bcu,0x44663bc5u,0x5bfb7e34u,
0x8b432976u,0xcb23c6dcu,0xb6edfc68u,0xb8e4f163u,0xd731dccau,0x42638510u,0x13972240u,0x84c61120u,
0x854a247du,0xd2bb3df8u,0xaef93211u,0xc729a16du,0x1d9e2f4bu,0xdcb230f3u,0x0d8652ecu,0x77c1e3d0u,
0x2bb3166cu,0xa970b999u,0x119448fau,0x47e96422u,0xa8fc8cc4u,0xa0f03f1au,0x567d2cd8u,0x223390efu,
0x87494ec7u,0xd938d1c1u,0x8ccaa2feu,0x98d40b36u,0xa6f581cfu,0xa57ade28u,0xdab78e26u,0x3fadbfa4u,
0x2c3a9de4u,0x5078920du,0x6a5fcc9bu,0x547e4662u,0xf68d13c2u,0x90d8b8e8u,0x2e39f75eu,0x82c3aff5u,
0x9f5d80beu,0x69d0937cu,0x6fd52da9u,0xcf2512b3u,0xc8ac993bu,0x10187da7u,0xe89c636eu,0xdb3bbb7bu,
0xcd267809u,0x6e5918f4u,0xec9ab701u,0x834f9aa8u,0xe6956e65u,0xaaffe67eu,0x21bccf08u,0xef15e8e6u,
0xbae79bd9u,0x4a6f36ceu,0xea9f09d4u,0x29b07cd6u,0x31a4b2afu,0x2a3f2331u,0xc6a59430u,0x35a266c0u,
0x744ebc37u,0xfc82caa6u,0xe090d0b0u,0x33a7d815u,0xf104984au,0x41ecdaf7u,0x7fcd500eu,0x1791f62fu,
0x764dd68du,0x43efb04du,0xccaa4d54u,0xe49604dfu,0x9ed1b5e3u,0x4c6a881bu,0xc12c1fb8u,0x4665517fu,
0x9d5eea04u,0x018c355du,0xfa877473u,0xfb0b412eu,0xb3671d5au,0x92dbd252u,0xe9105633u,0x6dd64713u,
0x9ad7618cu,0x37a10c7au,0x59f8148eu,0xeb133c89u,0xcea927eeu,0xb761c935u,0xe11ce5edu,0x7a47b13cu,
0x9cd2df59u,0x55f2733fu,0x1814ce79u,0x73c737bfu,0x53f7cdeau,0x5ffdaa5bu,0xdf3d6f14u,0x7844db86u,
0xcaaff381u,0xb968c43eu,0x3824342cu,0xc2a3405fu,0x161dc372u,0xbce2250cu,0x283c498bu,0xff0d9541u,
0x39a80171u,0x080cb3deu,0xd8b4e49cu,0x6456c190u,0x7bcb8461u,0xd532b670u,0x486c5c74u,0xd0b85742u };

/* ---------------------------------------------------------------------------
 * Portable fast AES-128 (T-tables + Equivalent Inverse Cipher)
 * -----------------------------------------------------------------------*/

static inline uint8_t xtime(uint8_t a) { return (uint8_t)((a << 1) ^ ((a & 0x80) ? 0x1B : 0)); }

static void aes128_expand_sw(const uint8_t key[16], uint8_t rk[176])
{
    memcpy(rk, key, 16);
    uint8_t rcon = 1;
    for (int i = 16; i < 176; i += 4) {
        uint8_t t0 = rk[i - 4], t1 = rk[i - 3], t2 = rk[i - 2], t3 = rk[i - 1];
        if ((i & 15) == 0) {
            uint8_t tmp = t0;
            t0 = (uint8_t)(AES_SBOX[t1] ^ rcon);
            t1 = AES_SBOX[t2];
            t2 = AES_SBOX[t3];
            t3 = AES_SBOX[tmp];
            rcon = xtime(rcon);
        }
        rk[i + 0] = (uint8_t)(rk[i - 16 + 0] ^ t0);
        rk[i + 1] = (uint8_t)(rk[i - 16 + 1] ^ t1);
        rk[i + 2] = (uint8_t)(rk[i - 16 + 2] ^ t2);
        rk[i + 3] = (uint8_t)(rk[i - 16 + 3] ^ t3);
    }
}

static inline void aes128_load_rk_words(const uint8_t rk[176], uint32_t w[44])
{
    for (int i = 0; i < 44; i++) w[i] = be32(rk + i * 4);
}

static void aes128_prepare_dec_sw(const uint8_t rk[176], uint32_t dw[44])
{
    for (int i = 0; i < 4; i++) dw[i] = be32(rk + 160 + i * 4);
    for (int r = 9; r >= 1; r--) {
        const uint8_t* p = rk + r * 16;
        uint32_t* o = dw + (10 - r) * 4;
        for (int c = 0; c < 4; c++) {
            uint32_t v = be32(p + c * 4);
            o[c] = AES_TD0[AES_SBOX[(v >> 24) & 0xFF]] ^
                   ror32(AES_TD0[AES_SBOX[(v >> 16) & 0xFF]], 8) ^
                   ror32(AES_TD0[AES_SBOX[(v >>  8) & 0xFF]], 16) ^
                   ror32(AES_TD0[AES_SBOX[ v        & 0xFF]], 24);
        }
    }
    for (int i = 0; i < 4; i++) dw[40 + i] = be32(rk + i * 4);
}

/* Round loop and final SubBytes/ShiftRows/AddRoundKey in host-endian words.
 * The initial AddRoundKey is folded into the caller so block/CMAC/CBC loops
 * can keep their state and chaining words in registers across blocks. */
static EDAT_FORCEINLINE void aes128_encrypt_rounds_sw(const uint32_t w[44],
    uint32_t s0, uint32_t s1, uint32_t s2, uint32_t s3,
    uint32_t* o0, uint32_t* o1, uint32_t* o2, uint32_t* o3)
{
    for (int r = 1; r <= 9; r++) {
        const uint32_t* k = w + r * 4;
        uint32_t t0 = AES_TE0[(s0 >> 24) & 0xFF] ^ ror32(AES_TE0[(s1 >> 16) & 0xFF], 8) ^
                      ror32(AES_TE0[(s2 >>  8) & 0xFF], 16) ^ ror32(AES_TE0[s3 & 0xFF], 24) ^ k[0];
        uint32_t t1 = AES_TE0[(s1 >> 24) & 0xFF] ^ ror32(AES_TE0[(s2 >> 16) & 0xFF], 8) ^
                      ror32(AES_TE0[(s3 >>  8) & 0xFF], 16) ^ ror32(AES_TE0[s0 & 0xFF], 24) ^ k[1];
        uint32_t t2 = AES_TE0[(s2 >> 24) & 0xFF] ^ ror32(AES_TE0[(s3 >> 16) & 0xFF], 8) ^
                      ror32(AES_TE0[(s0 >>  8) & 0xFF], 16) ^ ror32(AES_TE0[s1 & 0xFF], 24) ^ k[2];
        uint32_t t3 = AES_TE0[(s3 >> 24) & 0xFF] ^ ror32(AES_TE0[(s0 >> 16) & 0xFF], 8) ^
                      ror32(AES_TE0[(s1 >>  8) & 0xFF], 16) ^ ror32(AES_TE0[s2 & 0xFF], 24) ^ k[3];
        s0 = t0; s1 = t1; s2 = t2; s3 = t3;
    }
    const uint32_t* kf = w + 40;
    *o0 = (((uint32_t)AES_SBOX[(s0 >> 24) & 0xFF] << 24) | ((uint32_t)AES_SBOX[(s1 >> 16) & 0xFF] << 16) |
           ((uint32_t)AES_SBOX[(s2 >>  8) & 0xFF] <<  8) |  (uint32_t)AES_SBOX[ s3        & 0xFF]) ^ kf[0];
    *o1 = (((uint32_t)AES_SBOX[(s1 >> 24) & 0xFF] << 24) | ((uint32_t)AES_SBOX[(s2 >> 16) & 0xFF] << 16) |
           ((uint32_t)AES_SBOX[(s3 >>  8) & 0xFF] <<  8) |  (uint32_t)AES_SBOX[ s0        & 0xFF]) ^ kf[1];
    *o2 = (((uint32_t)AES_SBOX[(s2 >> 24) & 0xFF] << 24) | ((uint32_t)AES_SBOX[(s3 >> 16) & 0xFF] << 16) |
           ((uint32_t)AES_SBOX[(s0 >>  8) & 0xFF] <<  8) |  (uint32_t)AES_SBOX[ s1        & 0xFF]) ^ kf[2];
    *o3 = (((uint32_t)AES_SBOX[(s3 >> 24) & 0xFF] << 24) | ((uint32_t)AES_SBOX[(s0 >> 16) & 0xFF] << 16) |
           ((uint32_t)AES_SBOX[(s1 >>  8) & 0xFF] <<  8) |  (uint32_t)AES_SBOX[ s2        & 0xFF]) ^ kf[3];
}

static EDAT_FORCEINLINE void aes128_decrypt_rounds_sw(const uint32_t dw[44],
    uint32_t s0, uint32_t s1, uint32_t s2, uint32_t s3,
    uint32_t* o0, uint32_t* o1, uint32_t* o2, uint32_t* o3)
{
    for (int r = 1; r <= 9; r++) {
        const uint32_t* k = dw + r * 4;
        uint32_t t0 = AES_TD0[(s0 >> 24) & 0xFF] ^ ror32(AES_TD0[(s3 >> 16) & 0xFF], 8) ^
                      ror32(AES_TD0[(s2 >>  8) & 0xFF], 16) ^ ror32(AES_TD0[s1 & 0xFF], 24) ^ k[0];
        uint32_t t1 = AES_TD0[(s1 >> 24) & 0xFF] ^ ror32(AES_TD0[(s0 >> 16) & 0xFF], 8) ^
                      ror32(AES_TD0[(s3 >>  8) & 0xFF], 16) ^ ror32(AES_TD0[s2 & 0xFF], 24) ^ k[1];
        uint32_t t2 = AES_TD0[(s2 >> 24) & 0xFF] ^ ror32(AES_TD0[(s1 >> 16) & 0xFF], 8) ^
                      ror32(AES_TD0[(s0 >>  8) & 0xFF], 16) ^ ror32(AES_TD0[s3 & 0xFF], 24) ^ k[2];
        uint32_t t3 = AES_TD0[(s3 >> 24) & 0xFF] ^ ror32(AES_TD0[(s2 >> 16) & 0xFF], 8) ^
                      ror32(AES_TD0[(s1 >>  8) & 0xFF], 16) ^ ror32(AES_TD0[s0 & 0xFF], 24) ^ k[3];
        s0 = t0; s1 = t1; s2 = t2; s3 = t3;
    }
    const uint32_t* kf = dw + 40;
    *o0 = (((uint32_t)AES_ISBOX[(s0 >> 24) & 0xFF] << 24) | ((uint32_t)AES_ISBOX[(s3 >> 16) & 0xFF] << 16) |
           ((uint32_t)AES_ISBOX[(s2 >>  8) & 0xFF] <<  8) |  (uint32_t)AES_ISBOX[ s1        & 0xFF]) ^ kf[0];
    *o1 = (((uint32_t)AES_ISBOX[(s1 >> 24) & 0xFF] << 24) | ((uint32_t)AES_ISBOX[(s0 >> 16) & 0xFF] << 16) |
           ((uint32_t)AES_ISBOX[(s3 >>  8) & 0xFF] <<  8) |  (uint32_t)AES_ISBOX[ s2        & 0xFF]) ^ kf[1];
    *o2 = (((uint32_t)AES_ISBOX[(s2 >> 24) & 0xFF] << 24) | ((uint32_t)AES_ISBOX[(s1 >> 16) & 0xFF] << 16) |
           ((uint32_t)AES_ISBOX[(s0 >>  8) & 0xFF] <<  8) |  (uint32_t)AES_ISBOX[ s3        & 0xFF]) ^ kf[2];
    *o3 = (((uint32_t)AES_ISBOX[(s3 >> 24) & 0xFF] << 24) | ((uint32_t)AES_ISBOX[(s2 >> 16) & 0xFF] << 16) |
           ((uint32_t)AES_ISBOX[(s1 >>  8) & 0xFF] <<  8) |  (uint32_t)AES_ISBOX[ s0        & 0xFF]) ^ kf[3];
}

static void aes128_encrypt_words_sw(const uint32_t w[44], const uint8_t in[16], uint8_t out[16])
{
    uint32_t o0, o1, o2, o3;
    aes128_encrypt_rounds_sw(w,
        be32(in +  0) ^ w[0], be32(in +  4) ^ w[1],
        be32(in +  8) ^ w[2], be32(in + 12) ^ w[3],
        &o0, &o1, &o2, &o3);
    put_be32(out +  0, o0);
    put_be32(out +  4, o1);
    put_be32(out +  8, o2);
    put_be32(out + 12, o3);
}

static void aes128_decrypt_words_sw(const uint32_t dw[44], const uint8_t in[16], uint8_t out[16])
{
    uint32_t o0, o1, o2, o3;
    aes128_decrypt_rounds_sw(dw,
        be32(in +  0) ^ dw[0], be32(in +  4) ^ dw[1],
        be32(in +  8) ^ dw[2], be32(in + 12) ^ dw[3],
        &o0, &o1, &o2, &o3);
    put_be32(out +  0, o0);
    put_be32(out +  4, o1);
    put_be32(out +  8, o2);
    put_be32(out + 12, o3);
}

/* Two independent blocks through the same inverse round keys, interleaved so
 * the T-table load latency of one block overlaps the other. Inputs are the
 * ciphertext words and outputs are the decrypted words (CBC chaining is left
 * to the caller). */
static EDAT_FORCEINLINE void aes128_decrypt2_sw(const uint32_t dw[44],
    uint32_t a[4], uint32_t b[4])
{
    uint32_t a0 = a[0] ^ dw[0], a1 = a[1] ^ dw[1];
    uint32_t a2 = a[2] ^ dw[2], a3 = a[3] ^ dw[3];
    uint32_t b0 = b[0] ^ dw[0], b1 = b[1] ^ dw[1];
    uint32_t b2 = b[2] ^ dw[2], b3 = b[3] ^ dw[3];
    for (int r = 1; r <= 9; r++) {
        const uint32_t* k = dw + r * 4;
        uint32_t ta0 = AES_TD0[(a0 >> 24) & 0xFF] ^ ror32(AES_TD0[(a3 >> 16) & 0xFF], 8) ^
                       ror32(AES_TD0[(a2 >>  8) & 0xFF], 16) ^ ror32(AES_TD0[a1 & 0xFF], 24) ^ k[0];
        uint32_t tb0 = AES_TD0[(b0 >> 24) & 0xFF] ^ ror32(AES_TD0[(b3 >> 16) & 0xFF], 8) ^
                       ror32(AES_TD0[(b2 >>  8) & 0xFF], 16) ^ ror32(AES_TD0[b1 & 0xFF], 24) ^ k[0];
        uint32_t ta1 = AES_TD0[(a1 >> 24) & 0xFF] ^ ror32(AES_TD0[(a0 >> 16) & 0xFF], 8) ^
                       ror32(AES_TD0[(a3 >>  8) & 0xFF], 16) ^ ror32(AES_TD0[a2 & 0xFF], 24) ^ k[1];
        uint32_t tb1 = AES_TD0[(b1 >> 24) & 0xFF] ^ ror32(AES_TD0[(b0 >> 16) & 0xFF], 8) ^
                       ror32(AES_TD0[(b3 >>  8) & 0xFF], 16) ^ ror32(AES_TD0[b2 & 0xFF], 24) ^ k[1];
        uint32_t ta2 = AES_TD0[(a2 >> 24) & 0xFF] ^ ror32(AES_TD0[(a1 >> 16) & 0xFF], 8) ^
                       ror32(AES_TD0[(a0 >>  8) & 0xFF], 16) ^ ror32(AES_TD0[a3 & 0xFF], 24) ^ k[2];
        uint32_t tb2 = AES_TD0[(b2 >> 24) & 0xFF] ^ ror32(AES_TD0[(b1 >> 16) & 0xFF], 8) ^
                       ror32(AES_TD0[(b0 >>  8) & 0xFF], 16) ^ ror32(AES_TD0[b3 & 0xFF], 24) ^ k[2];
        uint32_t ta3 = AES_TD0[(a3 >> 24) & 0xFF] ^ ror32(AES_TD0[(a2 >> 16) & 0xFF], 8) ^
                       ror32(AES_TD0[(a1 >>  8) & 0xFF], 16) ^ ror32(AES_TD0[a0 & 0xFF], 24) ^ k[3];
        uint32_t tb3 = AES_TD0[(b3 >> 24) & 0xFF] ^ ror32(AES_TD0[(b2 >> 16) & 0xFF], 8) ^
                       ror32(AES_TD0[(b1 >>  8) & 0xFF], 16) ^ ror32(AES_TD0[b0 & 0xFF], 24) ^ k[3];
        a0 = ta0; a1 = ta1; a2 = ta2; a3 = ta3;
        b0 = tb0; b1 = tb1; b2 = tb2; b3 = tb3;
    }
    const uint32_t* kf = dw + 40;
    a[0] = (((uint32_t)AES_ISBOX[(a0 >> 24) & 0xFF] << 24) | ((uint32_t)AES_ISBOX[(a3 >> 16) & 0xFF] << 16) |
            ((uint32_t)AES_ISBOX[(a2 >>  8) & 0xFF] <<  8) |  (uint32_t)AES_ISBOX[ a1        & 0xFF]) ^ kf[0];
    a[1] = (((uint32_t)AES_ISBOX[(a1 >> 24) & 0xFF] << 24) | ((uint32_t)AES_ISBOX[(a0 >> 16) & 0xFF] << 16) |
            ((uint32_t)AES_ISBOX[(a3 >>  8) & 0xFF] <<  8) |  (uint32_t)AES_ISBOX[ a2        & 0xFF]) ^ kf[1];
    a[2] = (((uint32_t)AES_ISBOX[(a2 >> 24) & 0xFF] << 24) | ((uint32_t)AES_ISBOX[(a1 >> 16) & 0xFF] << 16) |
            ((uint32_t)AES_ISBOX[(a0 >>  8) & 0xFF] <<  8) |  (uint32_t)AES_ISBOX[ a3        & 0xFF]) ^ kf[2];
    a[3] = (((uint32_t)AES_ISBOX[(a3 >> 24) & 0xFF] << 24) | ((uint32_t)AES_ISBOX[(a2 >> 16) & 0xFF] << 16) |
            ((uint32_t)AES_ISBOX[(a1 >>  8) & 0xFF] <<  8) |  (uint32_t)AES_ISBOX[ a0        & 0xFF]) ^ kf[3];
    b[0] = (((uint32_t)AES_ISBOX[(b0 >> 24) & 0xFF] << 24) | ((uint32_t)AES_ISBOX[(b3 >> 16) & 0xFF] << 16) |
            ((uint32_t)AES_ISBOX[(b2 >>  8) & 0xFF] <<  8) |  (uint32_t)AES_ISBOX[ b1        & 0xFF]) ^ kf[0];
    b[1] = (((uint32_t)AES_ISBOX[(b1 >> 24) & 0xFF] << 24) | ((uint32_t)AES_ISBOX[(b0 >> 16) & 0xFF] << 16) |
            ((uint32_t)AES_ISBOX[(b3 >>  8) & 0xFF] <<  8) |  (uint32_t)AES_ISBOX[ b2        & 0xFF]) ^ kf[1];
    b[2] = (((uint32_t)AES_ISBOX[(b2 >> 24) & 0xFF] << 24) | ((uint32_t)AES_ISBOX[(b1 >> 16) & 0xFF] << 16) |
            ((uint32_t)AES_ISBOX[(b0 >>  8) & 0xFF] <<  8) |  (uint32_t)AES_ISBOX[ b3        & 0xFF]) ^ kf[2];
    b[3] = (((uint32_t)AES_ISBOX[(b3 >> 24) & 0xFF] << 24) | ((uint32_t)AES_ISBOX[(b2 >> 16) & 0xFF] << 16) |
            ((uint32_t)AES_ISBOX[(b1 >>  8) & 0xFF] <<  8) |  (uint32_t)AES_ISBOX[ b0        & 0xFF]) ^ kf[3];
}

static void aes128_encrypt_block_sw(const uint8_t rk[176], const uint8_t in[16], uint8_t out[16])
{
    uint32_t w[44];
    aes128_load_rk_words(rk, w);
    aes128_encrypt_words_sw(w, in, out);
}

static void aes128_decrypt_block_sw(const uint8_t rk[176], const uint8_t in[16], uint8_t out[16])
{
    uint32_t dw[44];
    aes128_prepare_dec_sw(rk, dw);
    aes128_decrypt_words_sw(dw, in, out);
}

static inline void xor16(uint8_t out[16], const uint8_t a[16], const uint8_t b[16])
{
    uint64_t a0, a1, b0, b1;
    memcpy(&a0, a, 8); memcpy(&a1, a + 8, 8);
    memcpy(&b0, b, 8); memcpy(&b1, b + 8, 8);
    a0 ^= b0; a1 ^= b1;
    memcpy(out, &a0, 8); memcpy(out + 8, &a1, 8);
}

static void aes128_cbc_decrypt_rk_sw(const uint8_t rk[176], const uint8_t iv[16],
                                     const uint8_t* in, uint8_t* out, size_t len)
{
    uint32_t dw[44];
    aes128_prepare_dec_sw(rk, dw);
    uint32_t p0 = be32(iv +  0), p1 = be32(iv +  4);
    uint32_t p2 = be32(iv +  8), p3 = be32(iv + 12);
    size_t off = 0;
    for (; off + 32 <= len; off += 32) {
        const uint8_t* q = in + off;
        uint32_t ca[4] = { be32(q +  0), be32(q +  4), be32(q +  8), be32(q + 12) };
        uint32_t cb[4] = { be32(q + 16), be32(q + 20), be32(q + 24), be32(q + 28) };
        uint32_t a[4] = { ca[0], ca[1], ca[2], ca[3] };
        uint32_t b[4] = { cb[0], cb[1], cb[2], cb[3] };
        aes128_decrypt2_sw(dw, a, b);
        put_be32(out + off +  0, a[0] ^ p0);
        put_be32(out + off +  4, a[1] ^ p1);
        put_be32(out + off +  8, a[2] ^ p2);
        put_be32(out + off + 12, a[3] ^ p3);
        put_be32(out + off + 16, b[0] ^ ca[0]);
        put_be32(out + off + 20, b[1] ^ ca[1]);
        put_be32(out + off + 24, b[2] ^ ca[2]);
        put_be32(out + off + 28, b[3] ^ ca[3]);
        p0 = cb[0]; p1 = cb[1]; p2 = cb[2]; p3 = cb[3];
    }
    for (; off + 16 <= len; off += 16) {
        const uint32_t c0 = be32(in + off +  0), c1 = be32(in + off +  4);
        const uint32_t c2 = be32(in + off +  8), c3 = be32(in + off + 12);
        uint32_t o0, o1, o2, o3;
        aes128_decrypt_rounds_sw(dw,
            c0 ^ dw[0], c1 ^ dw[1], c2 ^ dw[2], c3 ^ dw[3],
            &o0, &o1, &o2, &o3);
        put_be32(out + off +  0, o0 ^ p0);
        put_be32(out + off +  4, o1 ^ p1);
        put_be32(out + off +  8, o2 ^ p2);
        put_be32(out + off + 12, o3 ^ p3);
        p0 = c0; p1 = c1; p2 = c2; p3 = c3;
    }
}

/* AES-CMAC (RFC 4493). */
static void cmac_shift_left(const uint8_t in[16], uint8_t out[16])
{
    const uint64_t hi = be64(in), lo = be64(in + 8);
    put_be64(out, (hi << 1) | (lo >> 63));
    put_be64(out + 8, lo << 1);
}

#define AES_CMAC_STEP_SW(w, p, x0, x1, x2, x3) do { \
    uint32_t _co0, _co1, _co2, _co3; \
    aes128_encrypt_rounds_sw((w), \
        ((x0) ^ be32((p) +  0)) ^ (w)[0], ((x1) ^ be32((p) +  4)) ^ (w)[1], \
        ((x2) ^ be32((p) +  8)) ^ (w)[2], ((x3) ^ be32((p) + 12)) ^ (w)[3], \
        &_co0, &_co1, &_co2, &_co3); \
    (x0) = _co0; (x1) = _co1; (x2) = _co2; (x3) = _co3; \
} while (0)

static void aes128_cmac_rk_sw(const uint8_t rk[176], const uint8_t* msg, size_t len, uint8_t mac[16])
{
    uint32_t w[44];
    aes128_load_rk_words(rk, w);
    uint8_t zero[16] = {0}, L[16], K1[16], K2[16], blk[16];
    aes128_encrypt_words_sw(w, zero, L);
    cmac_shift_left(L, K1);  if (L[0]  & 0x80) K1[15] ^= 0x87;
    cmac_shift_left(K1, K2); if (K1[0] & 0x80) K2[15] ^= 0x87;

    size_t n = (len + 15) / 16;
    int complete = (n != 0) && ((len & 15) == 0);
    if (n == 0) n = 1;

    uint32_t x0 = 0, x1 = 0, x2 = 0, x3 = 0;
    const uint8_t* p = msg;
    for (size_t i = 0; i + 1 < n; i++, p += 16)
        AES_CMAC_STEP_SW(w, p, x0, x1, x2, x3);
    uint32_t b0, b1, b2, b3;
    if (complete) {
        b0 = be32(p +  0) ^ be32(K1 +  0);
        b1 = be32(p +  4) ^ be32(K1 +  4);
        b2 = be32(p +  8) ^ be32(K1 +  8);
        b3 = be32(p + 12) ^ be32(K1 + 12);
    } else {
        size_t rem = len & 15;
        memset(blk, 0, 16);
        if (rem) memcpy(blk, p, rem);
        blk[rem] = 0x80;
        b0 = be32(blk +  0) ^ be32(K2 +  0);
        b1 = be32(blk +  4) ^ be32(K2 +  4);
        b2 = be32(blk +  8) ^ be32(K2 +  8);
        b3 = be32(blk + 12) ^ be32(K2 + 12);
    }
    uint32_t o0, o1, o2, o3;
    aes128_encrypt_rounds_sw(w,
        (x0 ^ b0) ^ w[0], (x1 ^ b1) ^ w[1],
        (x2 ^ b2) ^ w[2], (x3 ^ b3) ^ w[3],
        &o0, &o1, &o2, &o3);
    put_be32(mac +  0, o0);
    put_be32(mac +  4, o1);
    put_be32(mac +  8, o2);
    put_be32(mac + 12, o3);
}

/* Portable fused CMAC+CBC decrypt: same result as aes128_cmac_rk_sw followed
 * by aes128_cbc_decrypt_rk_sw, but expands the key once, reads the ciphertext
 * once, and overlaps 2-block CBC interleaving with the CMAC chain. */
static void aes128_cmac_cbc_rk_sw(const uint8_t rk[176], const uint8_t iv[16],
                                  const uint8_t* in, uint8_t* out, size_t len, uint8_t mac[16])
{
    uint32_t w[44], dw[44];
    aes128_load_rk_words(rk, w);
    aes128_prepare_dec_sw(rk, dw);
    uint8_t zero[16] = {0}, L[16], K1[16], K2[16], blk[16];
    aes128_encrypt_words_sw(w, zero, L);
    cmac_shift_left(L, K1);  if (L[0]  & 0x80) K1[15] ^= 0x87;
    cmac_shift_left(K1, K2); if (K1[0] & 0x80) K2[15] ^= 0x87;

    size_t n = (len + 15) / 16;
    const int complete = (n != 0) && ((len & 15) == 0);
    if (n == 0) n = 1;
    const size_t prefix = n - 1;

    uint32_t x0 = 0, x1 = 0, x2 = 0, x3 = 0;
    uint32_t p0 = be32(iv +  0), p1 = be32(iv +  4);
    uint32_t p2 = be32(iv +  8), p3 = be32(iv + 12);
    size_t i = 0;

    for (; i + 4 <= prefix; i += 4) {
        const uint8_t* q = in + i * 16;
        AES_CMAC_STEP_SW(w, q +  0, x0, x1, x2, x3);
        AES_CMAC_STEP_SW(w, q + 16, x0, x1, x2, x3);
        AES_CMAC_STEP_SW(w, q + 32, x0, x1, x2, x3);
        AES_CMAC_STEP_SW(w, q + 48, x0, x1, x2, x3);
        for (int half = 0; half < 2; half++) {
            const uint8_t* h = q + half * 32;
            uint32_t c0 = be32(h +  0), c1 = be32(h +  4), c2 = be32(h +  8), c3 = be32(h + 12);
            uint32_t d0 = be32(h + 16), d1 = be32(h + 20), d2 = be32(h + 24), d3 = be32(h + 28);
            uint32_t a[4] = { c0, c1, c2, c3 };
            uint32_t b[4] = { d0, d1, d2, d3 };
            aes128_decrypt2_sw(dw, a, b);
            uint8_t* o = out + (i + (size_t)half * 2) * 16;
            put_be32(o +  0, a[0] ^ p0);
            put_be32(o +  4, a[1] ^ p1);
            put_be32(o +  8, a[2] ^ p2);
            put_be32(o + 12, a[3] ^ p3);
            put_be32(o + 16, b[0] ^ c0);
            put_be32(o + 20, b[1] ^ c1);
            put_be32(o + 24, b[2] ^ c2);
            put_be32(o + 28, b[3] ^ c3);
            p0 = d0; p1 = d1; p2 = d2; p3 = d3;
        }
    }

    for (; i < prefix; i++) {
        const uint8_t* q = in + i * 16;
        uint32_t c0 = be32(q +  0), c1 = be32(q +  4), c2 = be32(q +  8), c3 = be32(q + 12);
        AES_CMAC_STEP_SW(w, q, x0, x1, x2, x3);
        uint32_t o0, o1, o2, o3;
        aes128_decrypt_rounds_sw(dw,
            c0 ^ dw[0], c1 ^ dw[1], c2 ^ dw[2], c3 ^ dw[3],
            &o0, &o1, &o2, &o3);
        put_be32(out + i * 16 +  0, o0 ^ p0);
        put_be32(out + i * 16 +  4, o1 ^ p1);
        put_be32(out + i * 16 +  8, o2 ^ p2);
        put_be32(out + i * 16 + 12, o3 ^ p3);
        p0 = c0; p1 = c1; p2 = c2; p3 = c3;
    }

    const uint8_t* p = in + prefix * 16;
    uint32_t b0, b1, b2, b3;
    if (complete) {
        b0 = be32(p +  0) ^ be32(K1 +  0);
        b1 = be32(p +  4) ^ be32(K1 +  4);
        b2 = be32(p +  8) ^ be32(K1 +  8);
        b3 = be32(p + 12) ^ be32(K1 + 12);
    } else {
        const size_t rem = len & 15;
        memset(blk, 0, 16);
        if (rem) memcpy(blk, p, rem);
        blk[rem] = 0x80;
        b0 = be32(blk +  0) ^ be32(K2 +  0);
        b1 = be32(blk +  4) ^ be32(K2 +  4);
        b2 = be32(blk +  8) ^ be32(K2 +  8);
        b3 = be32(blk + 12) ^ be32(K2 + 12);
    }
    uint32_t o0, o1, o2, o3;
    aes128_encrypt_rounds_sw(w,
        (x0 ^ b0) ^ w[0], (x1 ^ b1) ^ w[1],
        (x2 ^ b2) ^ w[2], (x3 ^ b3) ^ w[3],
        &o0, &o1, &o2, &o3);
    put_be32(mac +  0, o0);
    put_be32(mac +  4, o1);
    put_be32(mac +  8, o2);
    put_be32(mac + 12, o3);

    if (complete) {
        uint32_t c0 = be32(p +  0), c1 = be32(p +  4), c2 = be32(p +  8), c3 = be32(p + 12);
        aes128_decrypt_rounds_sw(dw,
            c0 ^ dw[0], c1 ^ dw[1], c2 ^ dw[2], c3 ^ dw[3],
            &o0, &o1, &o2, &o3);
        put_be32(out + prefix * 16 +  0, o0 ^ p0);
        put_be32(out + prefix * 16 +  4, o1 ^ p1);
        put_be32(out + prefix * 16 +  8, o2 ^ p2);
        put_be32(out + prefix * 16 + 12, o3 ^ p3);
    }
}

/* ---------------------------------------------------------------------------
 * Hardware AES kernels (runtime-dispatched AES-NI / ARMv8 Crypto Extensions)
 * -----------------------------------------------------------------------*/

#if EDAT_X86_64

EDAT_TARGET_AES
static inline __m128i aes128_key_expand_step(__m128i key, __m128i assist)
{
    assist = _mm_shuffle_epi32(assist, _MM_SHUFFLE(3, 3, 3, 3));
    key = _mm_xor_si128(key, _mm_slli_si128(key, 4));
    key = _mm_xor_si128(key, _mm_slli_si128(key, 4));
    key = _mm_xor_si128(key, _mm_slli_si128(key, 4));
    return _mm_xor_si128(key, assist);
}

EDAT_TARGET_AES
static void aes128_expand_hw(const uint8_t key[16], uint8_t rk[176])
{
    __m128i k = _mm_loadu_si128((const __m128i*)key);
    _mm_storeu_si128((__m128i*)(rk +   0), k);
    k = aes128_key_expand_step(k, _mm_aeskeygenassist_si128(k, 0x01)); _mm_storeu_si128((__m128i*)(rk +  16), k);
    k = aes128_key_expand_step(k, _mm_aeskeygenassist_si128(k, 0x02)); _mm_storeu_si128((__m128i*)(rk +  32), k);
    k = aes128_key_expand_step(k, _mm_aeskeygenassist_si128(k, 0x04)); _mm_storeu_si128((__m128i*)(rk +  48), k);
    k = aes128_key_expand_step(k, _mm_aeskeygenassist_si128(k, 0x08)); _mm_storeu_si128((__m128i*)(rk +  64), k);
    k = aes128_key_expand_step(k, _mm_aeskeygenassist_si128(k, 0x10)); _mm_storeu_si128((__m128i*)(rk +  80), k);
    k = aes128_key_expand_step(k, _mm_aeskeygenassist_si128(k, 0x20)); _mm_storeu_si128((__m128i*)(rk +  96), k);
    k = aes128_key_expand_step(k, _mm_aeskeygenassist_si128(k, 0x40)); _mm_storeu_si128((__m128i*)(rk + 112), k);
    k = aes128_key_expand_step(k, _mm_aeskeygenassist_si128(k, 0x80)); _mm_storeu_si128((__m128i*)(rk + 128), k);
    k = aes128_key_expand_step(k, _mm_aeskeygenassist_si128(k, 0x1B)); _mm_storeu_si128((__m128i*)(rk + 144), k);
    k = aes128_key_expand_step(k, _mm_aeskeygenassist_si128(k, 0x36)); _mm_storeu_si128((__m128i*)(rk + 160), k);
}

EDAT_TARGET_AES
static EDAT_FORCEINLINE __m128i aes128_enc_m128(const __m128i k[11], __m128i x)
{
    x = _mm_xor_si128(x, k[0]);
    x = _mm_aesenc_si128(x, k[1]);
    x = _mm_aesenc_si128(x, k[2]);
    x = _mm_aesenc_si128(x, k[3]);
    x = _mm_aesenc_si128(x, k[4]);
    x = _mm_aesenc_si128(x, k[5]);
    x = _mm_aesenc_si128(x, k[6]);
    x = _mm_aesenc_si128(x, k[7]);
    x = _mm_aesenc_si128(x, k[8]);
    x = _mm_aesenc_si128(x, k[9]);
    return _mm_aesenclast_si128(x, k[10]);
}

EDAT_TARGET_AES
static void aes128_encrypt_block_hw(const uint8_t rk[176], const uint8_t in[16], uint8_t out[16])
{
    __m128i k[11];
    for (int i = 0; i < 11; i++) k[i] = _mm_loadu_si128((const __m128i*)(rk + i * 16));
    __m128i x = _mm_loadu_si128((const __m128i*)in);
    _mm_storeu_si128((__m128i*)out, aes128_enc_m128(k, x));
}

EDAT_TARGET_AES
static void aes128_prepare_dec_hw(const uint8_t rk[176], uint8_t drk[176])
{
    _mm_storeu_si128((__m128i*)(drk + 0), _mm_loadu_si128((const __m128i*)(rk + 160)));
    for (int r = 9; r >= 1; r--) {
        __m128i v = _mm_aesimc_si128(_mm_loadu_si128((const __m128i*)(rk + r * 16)));
        _mm_storeu_si128((__m128i*)(drk + (10 - r) * 16), v);
    }
    _mm_storeu_si128((__m128i*)(drk + 160), _mm_loadu_si128((const __m128i*)(rk + 0)));
}

EDAT_TARGET_AES
static void aes128_decrypt_block_hw_drk(const uint8_t drk[176], const uint8_t in[16], uint8_t out[16])
{
    __m128i s = _mm_xor_si128(_mm_loadu_si128((const __m128i*)in),
                              _mm_loadu_si128((const __m128i*)(drk + 0)));
    for (int r = 1; r <= 9; r++)
        s = _mm_aesdec_si128(s, _mm_loadu_si128((const __m128i*)(drk + r * 16)));
    s = _mm_aesdeclast_si128(s, _mm_loadu_si128((const __m128i*)(drk + 160)));
    _mm_storeu_si128((__m128i*)out, s);
}

EDAT_TARGET_AES
static void aes128_decrypt_block_hw(const uint8_t rk[176], const uint8_t in[16], uint8_t out[16])
{
    uint8_t drk[176];
    aes128_prepare_dec_hw(rk, drk);
    aes128_decrypt_block_hw_drk(drk, in, out);
}

EDAT_TARGET_AES
static void aes128_cbc_decrypt_rk_hw(const uint8_t rk[176], const uint8_t iv[16],
                                     const uint8_t* in, uint8_t* out, size_t len)
{
    __m128i d[11];
    d[0] = _mm_loadu_si128((const __m128i*)(rk + 160));
    for (int r = 1; r <= 9; r++)
        d[r] = _mm_aesimc_si128(_mm_loadu_si128((const __m128i*)(rk + (10 - r) * 16)));
    d[10] = _mm_loadu_si128((const __m128i*)(rk + 0));

    __m128i prev = _mm_loadu_si128((const __m128i*)iv);
    size_t off = 0;

    /* 4-block interleaved pipeline fits all state, ciphertext, and round key
     * temporaries in 16 XMM registers (zero stack spills) while saturating both
     * Zen 2 AES pipes and staying safe for in-place decryption. */
    for (; off + 64 <= len; off += 64) {
        __m128i c0 = _mm_loadu_si128((const __m128i*)(in + off +  0));
        __m128i c1 = _mm_loadu_si128((const __m128i*)(in + off + 16));
        __m128i c2 = _mm_loadu_si128((const __m128i*)(in + off + 32));
        __m128i c3 = _mm_loadu_si128((const __m128i*)(in + off + 48));

        __m128i s0 = _mm_xor_si128(c0, d[0]);
        __m128i s1 = _mm_xor_si128(c1, d[0]);
        __m128i s2 = _mm_xor_si128(c2, d[0]);
        __m128i s3 = _mm_xor_si128(c3, d[0]);

        for (int r = 1; r <= 9; r++) {
            __m128i dk = d[r];
            s0 = _mm_aesdec_si128(s0, dk);
            s1 = _mm_aesdec_si128(s1, dk);
            s2 = _mm_aesdec_si128(s2, dk);
            s3 = _mm_aesdec_si128(s3, dk);
        }

        s0 = _mm_xor_si128(_mm_aesdeclast_si128(s0, d[10]), prev);
        s1 = _mm_xor_si128(_mm_aesdeclast_si128(s1, d[10]), c0);
        s2 = _mm_xor_si128(_mm_aesdeclast_si128(s2, d[10]), c1);
        s3 = _mm_xor_si128(_mm_aesdeclast_si128(s3, d[10]), c2);
        prev = c3;

        _mm_storeu_si128((__m128i*)(out + off +  0), s0);
        _mm_storeu_si128((__m128i*)(out + off + 16), s1);
        _mm_storeu_si128((__m128i*)(out + off + 32), s2);
        _mm_storeu_si128((__m128i*)(out + off + 48), s3);
    }

    for (; off + 16 <= len; off += 16) {
        __m128i c = _mm_loadu_si128((const __m128i*)(in + off));
        __m128i s = _mm_xor_si128(c, d[0]);
        for (int r = 1; r <= 9; r++) s = _mm_aesdec_si128(s, d[r]);
        s = _mm_xor_si128(_mm_aesdeclast_si128(s, d[10]), prev);
        prev = c;
        _mm_storeu_si128((__m128i*)(out + off), s);
    }
}

EDAT_TARGET_AES
static void aes128_cmac_rk_hw(const uint8_t rk[176], const uint8_t* msg, size_t len, uint8_t mac[16])
{
    __m128i k[11];
    for (int i = 0; i < 11; i++) k[i] = _mm_loadu_si128((const __m128i*)(rk + i * 16));

    uint8_t L[16], K1[16], K2[16];
    _mm_storeu_si128((__m128i*)L, aes128_enc_m128(k, _mm_setzero_si128()));
    cmac_shift_left(L, K1);  if (L[0]  & 0x80) K1[15] ^= 0x87;
    cmac_shift_left(K1, K2); if (K1[0] & 0x80) K2[15] ^= 0x87;

    size_t n = (len + 15) / 16;
    int complete = (n != 0) && ((len & 15) == 0);
    if (n == 0) n = 1;

    __m128i x = _mm_setzero_si128();
    const uint8_t* p = msg;
    for (size_t i = 0; i + 1 < n; i++, p += 16) {
        x = _mm_xor_si128(x, _mm_loadu_si128((const __m128i*)p));
        x = _mm_xor_si128(x, k[0]);
        x = _mm_aesenc_si128(x, k[1]);
        x = _mm_aesenc_si128(x, k[2]);
        x = _mm_aesenc_si128(x, k[3]);
        x = _mm_aesenc_si128(x, k[4]);
        x = _mm_aesenc_si128(x, k[5]);
        x = _mm_aesenc_si128(x, k[6]);
        x = _mm_aesenc_si128(x, k[7]);
        x = _mm_aesenc_si128(x, k[8]);
        x = _mm_aesenc_si128(x, k[9]);
        x = _mm_aesenclast_si128(x, k[10]);
    }

    __m128i last;
    if (complete) {
        last = _mm_xor_si128(_mm_loadu_si128((const __m128i*)p),
                             _mm_loadu_si128((const __m128i*)K1));
    } else {
        uint8_t blk[16];
        size_t rem = len & 15;
        memset(blk, 0, 16);
        if (rem) memcpy(blk, p, rem);
        blk[rem] = 0x80;
        last = _mm_xor_si128(_mm_loadu_si128((const __m128i*)blk),
                             _mm_loadu_si128((const __m128i*)K2));
    }
    x = aes128_enc_m128(k, _mm_xor_si128(x, last));
    _mm_storeu_si128((__m128i*)mac, x);
}

/* Default EDAT mode (CMAC hash, same key for hash and CBC): fuse the two passes
 * over each ciphertext block so the latency-bound CMAC chain overlaps with the
 * 4-block CBC decrypt pipeline and the ciphertext is read once. Output is bit
 * identical to aes128_cmac_rk_hw + aes128_cbc_decrypt_rk_hw; a hash mismatch
 * still prevents the caller from storing the decrypted buffer. */
EDAT_TARGET_AES
static void aes128_cmac_cbc_rk_hw(const uint8_t rk[176], const uint8_t iv[16],
                                  const uint8_t* in, uint8_t* out, size_t len, uint8_t mac[16])
{
    __m128i k[11], d[11];
    for (int i = 0; i < 11; i++) k[i] = _mm_loadu_si128((const __m128i*)(rk + i * 16));
    d[0] = k[10];
    for (int r = 1; r <= 9; r++) d[r] = _mm_aesimc_si128(k[10 - r]);
    d[10] = k[0];

    uint8_t L[16], K1[16], K2[16];
    _mm_storeu_si128((__m128i*)L, aes128_enc_m128(k, _mm_setzero_si128()));
    cmac_shift_left(L, K1);  if (L[0]  & 0x80) K1[15] ^= 0x87;
    cmac_shift_left(K1, K2); if (K1[0] & 0x80) K2[15] ^= 0x87;

    size_t n = (len + 15) / 16;
    const int complete = (n != 0) && ((len & 15) == 0);
    if (n == 0) n = 1;
    const size_t prefix = n - 1;

    __m128i x = _mm_setzero_si128();
    __m128i prev = _mm_loadu_si128((const __m128i*)iv);
    size_t i = 0;

    for (; i + 4 <= prefix; i += 4) {
        __m128i c0 = _mm_loadu_si128((const __m128i*)(in + (i + 0) * 16));
        __m128i c1 = _mm_loadu_si128((const __m128i*)(in + (i + 1) * 16));
        __m128i c2 = _mm_loadu_si128((const __m128i*)(in + (i + 2) * 16));
        __m128i c3 = _mm_loadu_si128((const __m128i*)(in + (i + 3) * 16));

        x = aes128_enc_m128(k, _mm_xor_si128(x, c0));
        x = aes128_enc_m128(k, _mm_xor_si128(x, c1));
        x = aes128_enc_m128(k, _mm_xor_si128(x, c2));
        x = aes128_enc_m128(k, _mm_xor_si128(x, c3));

        __m128i s0 = _mm_xor_si128(c0, d[0]);
        __m128i s1 = _mm_xor_si128(c1, d[0]);
        __m128i s2 = _mm_xor_si128(c2, d[0]);
        __m128i s3 = _mm_xor_si128(c3, d[0]);
        for (int r = 1; r <= 9; r++) {
            __m128i dk = d[r];
            s0 = _mm_aesdec_si128(s0, dk);
            s1 = _mm_aesdec_si128(s1, dk);
            s2 = _mm_aesdec_si128(s2, dk);
            s3 = _mm_aesdec_si128(s3, dk);
        }
        s0 = _mm_xor_si128(_mm_aesdeclast_si128(s0, d[10]), prev);
        s1 = _mm_xor_si128(_mm_aesdeclast_si128(s1, d[10]), c0);
        s2 = _mm_xor_si128(_mm_aesdeclast_si128(s2, d[10]), c1);
        s3 = _mm_xor_si128(_mm_aesdeclast_si128(s3, d[10]), c2);
        prev = c3;

        _mm_storeu_si128((__m128i*)(out + (i + 0) * 16), s0);
        _mm_storeu_si128((__m128i*)(out + (i + 1) * 16), s1);
        _mm_storeu_si128((__m128i*)(out + (i + 2) * 16), s2);
        _mm_storeu_si128((__m128i*)(out + (i + 3) * 16), s3);
    }

    for (; i < prefix; i++) {
        __m128i c = _mm_loadu_si128((const __m128i*)(in + i * 16));
        x = aes128_enc_m128(k, _mm_xor_si128(x, c));
        __m128i s = _mm_xor_si128(c, d[0]);
        for (int r = 1; r <= 9; r++) s = _mm_aesdec_si128(s, d[r]);
        s = _mm_xor_si128(_mm_aesdeclast_si128(s, d[10]), prev);
        prev = c;
        _mm_storeu_si128((__m128i*)(out + i * 16), s);
    }

    if (complete) {
        __m128i c = _mm_loadu_si128((const __m128i*)(in + prefix * 16));
        __m128i last = _mm_xor_si128(c, _mm_loadu_si128((const __m128i*)K1));
        x = aes128_enc_m128(k, _mm_xor_si128(x, last));
        __m128i s = _mm_xor_si128(c, d[0]);
        for (int r = 1; r <= 9; r++) s = _mm_aesdec_si128(s, d[r]);
        s = _mm_xor_si128(_mm_aesdeclast_si128(s, d[10]), prev);
        _mm_storeu_si128((__m128i*)(out + prefix * 16), s);
    } else {
        uint8_t blk[16];
        const size_t rem = len & 15;
        memset(blk, 0, 16);
        if (rem) memcpy(blk, in + prefix * 16, rem);
        blk[rem] = 0x80;
        __m128i last = _mm_xor_si128(_mm_loadu_si128((const __m128i*)blk),
                                     _mm_loadu_si128((const __m128i*)K2));
        x = aes128_enc_m128(k, _mm_xor_si128(x, last));
    }
    _mm_storeu_si128((__m128i*)mac, x);
}

#elif EDAT_ARM64

/* ARMv8 Crypto Extensions kernels. AESE/AESD take the round key before the
 * S-box (the inverse of the x86 AESENC ordering), and AESMC/AESIMC are
 * separate instructions; the equivalent-inverse-cipher key order in the drk
 * array matches the x86 path byte for byte. */

EDAT_TARGET_AES
static EDAT_FORCEINLINE uint8x16_t aes128_enc_m128_arm(const uint8x16_t k[11], uint8x16_t x)
{
    x = vaeseq_u8(x, k[0]);
    for (int r = 1; r <= 9; r++)
        x = vaeseq_u8(vaesmcq_u8(x), k[r]);
    return veorq_u8(x, k[10]);
}

EDAT_TARGET_AES
static EDAT_FORCEINLINE uint8x16_t aes128_dec_m128_arm(const uint8x16_t d[11], uint8x16_t x)
{
    x = vaesdq_u8(x, d[0]);
    for (int r = 1; r <= 9; r++)
        x = vaesdq_u8(vaesimcq_u8(x), d[r]);
    return veorq_u8(x, d[10]);
}

EDAT_TARGET_AES
static void aes128_expand_hw(const uint8_t key[16], uint8_t rk[176])
{
    aes128_expand_sw(key, rk);
}

EDAT_TARGET_AES
static void aes128_encrypt_block_hw(const uint8_t rk[176], const uint8_t in[16], uint8_t out[16])
{
    uint8x16_t k[11];
    for (int i = 0; i < 11; i++) k[i] = vld1q_u8(rk + i * 16);
    vst1q_u8(out, aes128_enc_m128_arm(k, vld1q_u8(in)));
}

EDAT_TARGET_AES
static void aes128_prepare_dec_hw(const uint8_t rk[176], uint8_t drk[176])
{
    vst1q_u8(drk + 0, vld1q_u8(rk + 160));
    for (int r = 1; r <= 9; r++)
        vst1q_u8(drk + r * 16, vaesimcq_u8(vld1q_u8(rk + (10 - r) * 16)));
    vst1q_u8(drk + 160, vld1q_u8(rk + 0));
}

EDAT_TARGET_AES
static void aes128_decrypt_block_hw_drk(const uint8_t drk[176], const uint8_t in[16], uint8_t out[16])
{
    uint8x16_t d[11];
    for (int i = 0; i < 11; i++) d[i] = vld1q_u8(drk + i * 16);
    vst1q_u8(out, aes128_dec_m128_arm(d, vld1q_u8(in)));
}

EDAT_TARGET_AES
static void aes128_decrypt_block_hw(const uint8_t rk[176], const uint8_t in[16], uint8_t out[16])
{
    uint8_t drk[176];
    aes128_prepare_dec_hw(rk, drk);
    aes128_decrypt_block_hw_drk(drk, in, out);
}

EDAT_TARGET_AES
static void aes128_cbc_decrypt_rk_hw(const uint8_t rk[176], const uint8_t iv[16],
                                     const uint8_t* in, uint8_t* out, size_t len)
{
    uint8x16_t d[11];
    d[0] = vld1q_u8(rk + 160);
    for (int r = 1; r <= 9; r++)
        d[r] = vaesimcq_u8(vld1q_u8(rk + (10 - r) * 16));
    d[10] = vld1q_u8(rk + 0);

    uint8x16_t prev = vld1q_u8(iv);
    size_t off = 0;
    for (; off + 64 <= len; off += 64) {
        uint8x16_t c0 = vld1q_u8(in + off +  0);
        uint8x16_t c1 = vld1q_u8(in + off + 16);
        uint8x16_t c2 = vld1q_u8(in + off + 32);
        uint8x16_t c3 = vld1q_u8(in + off + 48);
        uint8x16_t s0 = vaesdq_u8(c0, d[0]);
        uint8x16_t s1 = vaesdq_u8(c1, d[0]);
        uint8x16_t s2 = vaesdq_u8(c2, d[0]);
        uint8x16_t s3 = vaesdq_u8(c3, d[0]);
        for (int r = 1; r <= 9; r++) {
            uint8x16_t dk = d[r];
            s0 = vaesdq_u8(vaesimcq_u8(s0), dk);
            s1 = vaesdq_u8(vaesimcq_u8(s1), dk);
            s2 = vaesdq_u8(vaesimcq_u8(s2), dk);
            s3 = vaesdq_u8(vaesimcq_u8(s3), dk);
        }
        s0 = veorq_u8(veorq_u8(s0, d[10]), prev);
        s1 = veorq_u8(veorq_u8(s1, d[10]), c0);
        s2 = veorq_u8(veorq_u8(s2, d[10]), c1);
        s3 = veorq_u8(veorq_u8(s3, d[10]), c2);
        prev = c3;
        vst1q_u8(out + off +  0, s0);
        vst1q_u8(out + off + 16, s1);
        vst1q_u8(out + off + 32, s2);
        vst1q_u8(out + off + 48, s3);
    }
    for (; off + 16 <= len; off += 16) {
        uint8x16_t c = vld1q_u8(in + off);
        uint8x16_t s = vaesdq_u8(c, d[0]);
        for (int r = 1; r <= 9; r++)
            s = vaesdq_u8(vaesimcq_u8(s), d[r]);
        s = veorq_u8(veorq_u8(s, d[10]), prev);
        prev = c;
        vst1q_u8(out + off, s);
    }
}

EDAT_TARGET_AES
static void aes128_cmac_rk_hw(const uint8_t rk[176], const uint8_t* msg, size_t len, uint8_t mac[16])
{
    uint8x16_t k[11];
    for (int i = 0; i < 11; i++) k[i] = vld1q_u8(rk + i * 16);

    uint8_t L[16], K1[16], K2[16];
    vst1q_u8(L, aes128_enc_m128_arm(k, vdupq_n_u8(0)));
    cmac_shift_left(L, K1);  if (L[0]  & 0x80) K1[15] ^= 0x87;
    cmac_shift_left(K1, K2); if (K1[0] & 0x80) K2[15] ^= 0x87;

    size_t n = (len + 15) / 16;
    int complete = (n != 0) && ((len & 15) == 0);
    if (n == 0) n = 1;

    uint8x16_t x = vdupq_n_u8(0);
    const uint8_t* p = msg;
    for (size_t i = 0; i + 1 < n; i++, p += 16)
        x = aes128_enc_m128_arm(k, veorq_u8(x, vld1q_u8(p)));

    uint8x16_t last;
    if (complete) {
        last = veorq_u8(vld1q_u8(p), vld1q_u8(K1));
    } else {
        uint8_t blk[16];
        size_t rem = len & 15;
        memset(blk, 0, 16);
        if (rem) memcpy(blk, p, rem);
        blk[rem] = 0x80;
        last = veorq_u8(vld1q_u8(blk), vld1q_u8(K2));
    }
    x = aes128_enc_m128_arm(k, veorq_u8(x, last));
    vst1q_u8(mac, x);
}

EDAT_TARGET_AES
static void aes128_cmac_cbc_rk_hw(const uint8_t rk[176], const uint8_t iv[16],
                                  const uint8_t* in, uint8_t* out, size_t len, uint8_t mac[16])
{
    uint8x16_t k[11], d[11];
    for (int i = 0; i < 11; i++) k[i] = vld1q_u8(rk + i * 16);
    d[0] = k[10];
    for (int r = 1; r <= 9; r++) d[r] = vaesimcq_u8(k[10 - r]);
    d[10] = k[0];

    uint8_t L[16], K1[16], K2[16];
    vst1q_u8(L, aes128_enc_m128_arm(k, vdupq_n_u8(0)));
    cmac_shift_left(L, K1);  if (L[0]  & 0x80) K1[15] ^= 0x87;
    cmac_shift_left(K1, K2); if (K1[0] & 0x80) K2[15] ^= 0x87;

    size_t n = (len + 15) / 16;
    const int complete = (n != 0) && ((len & 15) == 0);
    if (n == 0) n = 1;
    const size_t prefix = n - 1;

    uint8x16_t x = vdupq_n_u8(0);
    uint8x16_t prev = vld1q_u8(iv);
    size_t i = 0;
    for (; i + 4 <= prefix; i += 4) {
        uint8x16_t c0 = vld1q_u8(in + (i + 0) * 16);
        uint8x16_t c1 = vld1q_u8(in + (i + 1) * 16);
        uint8x16_t c2 = vld1q_u8(in + (i + 2) * 16);
        uint8x16_t c3 = vld1q_u8(in + (i + 3) * 16);
        x = aes128_enc_m128_arm(k, veorq_u8(x, c0));
        x = aes128_enc_m128_arm(k, veorq_u8(x, c1));
        x = aes128_enc_m128_arm(k, veorq_u8(x, c2));
        x = aes128_enc_m128_arm(k, veorq_u8(x, c3));

        uint8x16_t s0 = vaesdq_u8(c0, d[0]);
        uint8x16_t s1 = vaesdq_u8(c1, d[0]);
        uint8x16_t s2 = vaesdq_u8(c2, d[0]);
        uint8x16_t s3 = vaesdq_u8(c3, d[0]);
        for (int r = 1; r <= 9; r++) {
            uint8x16_t dk = d[r];
            s0 = vaesdq_u8(vaesimcq_u8(s0), dk);
            s1 = vaesdq_u8(vaesimcq_u8(s1), dk);
            s2 = vaesdq_u8(vaesimcq_u8(s2), dk);
            s3 = vaesdq_u8(vaesimcq_u8(s3), dk);
        }
        s0 = veorq_u8(veorq_u8(s0, d[10]), prev);
        s1 = veorq_u8(veorq_u8(s1, d[10]), c0);
        s2 = veorq_u8(veorq_u8(s2, d[10]), c1);
        s3 = veorq_u8(veorq_u8(s3, d[10]), c2);
        prev = c3;
        vst1q_u8(out + (i + 0) * 16, s0);
        vst1q_u8(out + (i + 1) * 16, s1);
        vst1q_u8(out + (i + 2) * 16, s2);
        vst1q_u8(out + (i + 3) * 16, s3);
    }
    for (; i < prefix; i++) {
        uint8x16_t c = vld1q_u8(in + i * 16);
        x = aes128_enc_m128_arm(k, veorq_u8(x, c));
        uint8x16_t s = vaesdq_u8(c, d[0]);
        for (int r = 1; r <= 9; r++)
            s = vaesdq_u8(vaesimcq_u8(s), d[r]);
        s = veorq_u8(veorq_u8(s, d[10]), prev);
        prev = c;
        vst1q_u8(out + i * 16, s);
    }

    if (complete) {
        uint8x16_t c = vld1q_u8(in + prefix * 16);
        uint8x16_t last = veorq_u8(c, vld1q_u8(K1));
        x = aes128_enc_m128_arm(k, veorq_u8(x, last));
        uint8x16_t s = vaesdq_u8(c, d[0]);
        for (int r = 1; r <= 9; r++)
            s = vaesdq_u8(vaesimcq_u8(s), d[r]);
        s = veorq_u8(veorq_u8(s, d[10]), prev);
        vst1q_u8(out + prefix * 16, s);
    } else {
        uint8_t blk[16];
        const size_t rem = len & 15;
        memset(blk, 0, 16);
        if (rem) memcpy(blk, in + prefix * 16, rem);
        blk[rem] = 0x80;
        uint8x16_t last = veorq_u8(vld1q_u8(blk), vld1q_u8(K2));
        x = aes128_enc_m128_arm(k, veorq_u8(x, last));
    }
    vst1q_u8(mac, x);
}

#endif /* EDAT_X86_64 / EDAT_ARM64 */

/* ---------------------------------------------------------------------------
 * AES-128 dispatch wrappers
 * -----------------------------------------------------------------------*/

static void aes128_expand(const uint8_t key[16], uint8_t rk[176])
{
#if EDAT_HW_AES
    if (edat_cpu_features() & EDAT_CPU_AES) { aes128_expand_hw(key, rk); return; }
#endif
    aes128_expand_sw(key, rk);
}

static void aes128_encrypt_block(const uint8_t rk[176], const uint8_t in[16], uint8_t out[16])
{
#if EDAT_HW_AES
    if (edat_cpu_features() & EDAT_CPU_AES) { aes128_encrypt_block_hw(rk, in, out); return; }
#endif
    aes128_encrypt_block_sw(rk, in, out);
}

static void aes128_decrypt_block(const uint8_t rk[176], const uint8_t in[16], uint8_t out[16])
{
#if EDAT_HW_AES
    if (edat_cpu_features() & EDAT_CPU_AES) { aes128_decrypt_block_hw(rk, in, out); return; }
#endif
    aes128_decrypt_block_sw(rk, in, out);
}

static void aes128_cmac_rk(const uint8_t rk[176], const uint8_t* msg, size_t len, uint8_t mac[16])
{
#if EDAT_HW_AES
    if (edat_cpu_features() & EDAT_CPU_AES) { aes128_cmac_rk_hw(rk, msg, len, mac); return; }
#endif
    aes128_cmac_rk_sw(rk, msg, len, mac);
}

static void aes128_cmac(const uint8_t key[16], const uint8_t* msg, size_t len, uint8_t mac[16])
{
    uint8_t rk[176];
    aes128_expand(key, rk);
    aes128_cmac_rk(rk, msg, len, mac);
}

/* Dispatch-free entry points for the per-block EDAT loop: the CPU capability
 * decision is made once per file and the wrapper calls disappear. */
static EDAT_FORCEINLINE void aes128_expand_fast(int use_aes_hw, const uint8_t key[16], uint8_t rk[176])
{
#if EDAT_HW_AES
    if (use_aes_hw) { aes128_expand_hw(key, rk); return; }
#else
    (void)use_aes_hw;
#endif
    aes128_expand_sw(key, rk);
}

static EDAT_FORCEINLINE void aes128_encrypt_block_prepared(int use_aes_hw, const uint8_t rk[176],
                                                          const uint32_t w_sw[44],
                                                          const uint8_t in[16], uint8_t out[16])
{
#if EDAT_HW_AES
    if (use_aes_hw) { aes128_encrypt_block_hw(rk, in, out); return; }
    (void)w_sw;
#else
    (void)use_aes_hw; (void)rk;
#endif
    aes128_encrypt_words_sw(w_sw, in, out);
}

static EDAT_FORCEINLINE void aes128_cmac_rk_fast(int use_aes_hw, const uint8_t rk[176],
                                                 const uint8_t* msg, size_t len, uint8_t mac[16])
{
#if EDAT_HW_AES
    if (use_aes_hw) { aes128_cmac_rk_hw(rk, msg, len, mac); return; }
#else
    (void)use_aes_hw;
#endif
    aes128_cmac_rk_sw(rk, msg, len, mac);
}

static EDAT_FORCEINLINE void aes128_cbc_decrypt_rk_fast(int use_aes_hw, const uint8_t rk[176],
                                                        const uint8_t iv[16], const uint8_t* in,
                                                        uint8_t* out, size_t len)
{
#if EDAT_HW_AES
    if (use_aes_hw) { aes128_cbc_decrypt_rk_hw(rk, iv, in, out, len); return; }
#else
    (void)use_aes_hw;
#endif
    aes128_cbc_decrypt_rk_sw(rk, iv, in, out, len);
}

/* ---------------------------------------------------------------------------
 * SHA-1 / HMAC-SHA1 (runtime-dispatched SHA-NI + fast unrolled portable)
 * -----------------------------------------------------------------------*/

typedef struct { uint32_t h[5]; uint64_t len; uint8_t buf[64]; size_t n; } sha1_ctx;

#define SHA1_R(w, s) ((w)[(s) & 15] = rol32((w)[((s) + 13) & 15] ^ (w)[((s) + 8) & 15] ^ \
                                            (w)[((s) +  2) & 15] ^ (w)[(s) & 15], 1))

/* Fully unrolled 5-round groups keep the 16-word schedule in constant-index
 * slots and rotate the a..e argument mapping instead of copying 5 words each
 * round. Groups align with the SHA-1 phase boundaries (20/40/60). */
#define SHA1_F1(b, c, d) ((d) ^ ((b) & ((c) ^ (d))))
#define SHA1_F2(b, c, d) ((b) ^ (c) ^ (d))
#define SHA1_F3(b, c, d) (((b) & (c)) | ((d) & ((b) | (c))))
#define SHA1_F4(b, c, d) ((b) ^ (c) ^ (d))
#define SHA1_WORD(w, i) ((((i) < 16) ? (w)[(i) & 15] : SHA1_R(w, (i))))
#define SHA1_STEP(a, b, c, d, e, F, k, wv) do { \
        (e) += rol32((a), 5) + F((b), (c), (d)) + (k) + (wv); \
        (b) = rol32((b), 30); \
    } while (0)
#define SHA1_FIVE(a, b, c, d, e, F, k, i) do { \
        SHA1_STEP(a, b, c, d, e, F, k, SHA1_WORD(w, (i) + 0)); \
        SHA1_STEP(e, a, b, c, d, F, k, SHA1_WORD(w, (i) + 1)); \
        SHA1_STEP(d, e, a, b, c, F, k, SHA1_WORD(w, (i) + 2)); \
        SHA1_STEP(c, d, e, a, b, F, k, SHA1_WORD(w, (i) + 3)); \
        SHA1_STEP(b, c, d, e, a, F, k, SHA1_WORD(w, (i) + 4)); \
    } while (0)

static void sha1_blocks_sw(uint32_t h[5], const uint8_t* p, size_t nblocks)
{
    while (nblocks--) {
        uint32_t w[16];
        for (int i = 0; i < 16; i++) w[i] = be32(p + i * 4);
        p += 64;

        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4];
        SHA1_FIVE(a, b, c, d, e, SHA1_F1, 0x5A827999u,  0);
        SHA1_FIVE(a, b, c, d, e, SHA1_F1, 0x5A827999u,  5);
        SHA1_FIVE(a, b, c, d, e, SHA1_F1, 0x5A827999u, 10);
        SHA1_FIVE(a, b, c, d, e, SHA1_F1, 0x5A827999u, 15);
        SHA1_FIVE(a, b, c, d, e, SHA1_F2, 0x6ED9EBA1u, 20);
        SHA1_FIVE(a, b, c, d, e, SHA1_F2, 0x6ED9EBA1u, 25);
        SHA1_FIVE(a, b, c, d, e, SHA1_F2, 0x6ED9EBA1u, 30);
        SHA1_FIVE(a, b, c, d, e, SHA1_F2, 0x6ED9EBA1u, 35);
        SHA1_FIVE(a, b, c, d, e, SHA1_F3, 0x8F1BBCDCu, 40);
        SHA1_FIVE(a, b, c, d, e, SHA1_F3, 0x8F1BBCDCu, 45);
        SHA1_FIVE(a, b, c, d, e, SHA1_F3, 0x8F1BBCDCu, 50);
        SHA1_FIVE(a, b, c, d, e, SHA1_F3, 0x8F1BBCDCu, 55);
        SHA1_FIVE(a, b, c, d, e, SHA1_F4, 0xCA62C1D6u, 60);
        SHA1_FIVE(a, b, c, d, e, SHA1_F4, 0xCA62C1D6u, 65);
        SHA1_FIVE(a, b, c, d, e, SHA1_F4, 0xCA62C1D6u, 70);
        SHA1_FIVE(a, b, c, d, e, SHA1_F4, 0xCA62C1D6u, 75);
        h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e;
    }
}

#undef SHA1_FIVE
#undef SHA1_STEP
#undef SHA1_WORD
#undef SHA1_F4
#undef SHA1_F3
#undef SHA1_F2
#undef SHA1_F1

#if EDAT_X86_64

EDAT_TARGET_SHA
static void sha1_blocks_hw(uint32_t h[5], const uint8_t* p, size_t nblocks)
{
    const __m128i bswap_mask = _mm_set_epi64x(0x0001020304050607ULL,
                                              0x08090a0b0c0d0e0fULL);
    __m128i abcd = _mm_loadu_si128((const __m128i*)h);
    abcd = _mm_shuffle_epi32(abcd, 0x1B);
    __m128i e0 = _mm_set_epi32((int)h[4], 0, 0, 0);

    while (nblocks--) {
        __m128i abcd_save = abcd;
        __m128i e0_save = e0;

        __m128i msg0 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(p +  0)), bswap_mask);
        __m128i msg1 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(p + 16)), bswap_mask);
        __m128i msg2 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(p + 32)), bswap_mask);
        __m128i msg3 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(p + 48)), bswap_mask);
        p += 64;

        /* Rounds 0..3 */
        e0 = _mm_add_epi32(e0, msg0);
        __m128i e1 = abcd;
        abcd = _mm_sha1rnds4_epu32(abcd, e0, 0);

        /* Rounds 4..7 */
        e1 = _mm_sha1nexte_epu32(e1, msg1);
        e0 = abcd;
        abcd = _mm_sha1rnds4_epu32(abcd, e1, 0);
        msg0 = _mm_sha1msg1_epu32(msg0, msg1);

        /* Rounds 8..11 */
        e0 = _mm_sha1nexte_epu32(e0, msg2);
        e1 = abcd;
        abcd = _mm_sha1rnds4_epu32(abcd, e0, 0);
        msg1 = _mm_sha1msg1_epu32(msg1, msg2);
        msg0 = _mm_xor_si128(msg0, msg2);

        /* Rounds 12..15 */
        e1 = _mm_sha1nexte_epu32(e1, msg3);
        e0 = abcd;
        abcd = _mm_sha1rnds4_epu32(abcd, e1, 0);
        msg0 = _mm_sha1msg2_epu32(msg0, msg3);
        msg2 = _mm_sha1msg1_epu32(msg2, msg3);
        msg1 = _mm_xor_si128(msg1, msg3);

        /* Rounds 16..19 */
        e0 = _mm_sha1nexte_epu32(e0, msg0);
        e1 = abcd;
        abcd = _mm_sha1rnds4_epu32(abcd, e0, 0);
        msg1 = _mm_sha1msg2_epu32(msg1, msg0);
        msg3 = _mm_sha1msg1_epu32(msg3, msg0);
        msg2 = _mm_xor_si128(msg2, msg0);

        /* Rounds 20..23 */
        e1 = _mm_sha1nexte_epu32(e1, msg1);
        e0 = abcd;
        abcd = _mm_sha1rnds4_epu32(abcd, e1, 1);
        msg2 = _mm_sha1msg2_epu32(msg2, msg1);
        msg0 = _mm_sha1msg1_epu32(msg0, msg1);
        msg3 = _mm_xor_si128(msg3, msg1);

        /* Rounds 24..27 */
        e0 = _mm_sha1nexte_epu32(e0, msg2);
        e1 = abcd;
        abcd = _mm_sha1rnds4_epu32(abcd, e0, 1);
        msg3 = _mm_sha1msg2_epu32(msg3, msg2);
        msg1 = _mm_sha1msg1_epu32(msg1, msg2);
        msg0 = _mm_xor_si128(msg0, msg2);

        /* Rounds 28..31 */
        e1 = _mm_sha1nexte_epu32(e1, msg3);
        e0 = abcd;
        abcd = _mm_sha1rnds4_epu32(abcd, e1, 1);
        msg0 = _mm_sha1msg2_epu32(msg0, msg3);
        msg2 = _mm_sha1msg1_epu32(msg2, msg3);
        msg1 = _mm_xor_si128(msg1, msg3);

        /* Rounds 32..35 */
        e0 = _mm_sha1nexte_epu32(e0, msg0);
        e1 = abcd;
        abcd = _mm_sha1rnds4_epu32(abcd, e0, 1);
        msg1 = _mm_sha1msg2_epu32(msg1, msg0);
        msg3 = _mm_sha1msg1_epu32(msg3, msg0);
        msg2 = _mm_xor_si128(msg2, msg0);

        /* Rounds 36..39 */
        e1 = _mm_sha1nexte_epu32(e1, msg1);
        e0 = abcd;
        abcd = _mm_sha1rnds4_epu32(abcd, e1, 1);
        msg2 = _mm_sha1msg2_epu32(msg2, msg1);
        msg0 = _mm_sha1msg1_epu32(msg0, msg1);
        msg3 = _mm_xor_si128(msg3, msg1);

        /* Rounds 40..43 */
        e0 = _mm_sha1nexte_epu32(e0, msg2);
        e1 = abcd;
        abcd = _mm_sha1rnds4_epu32(abcd, e0, 2);
        msg3 = _mm_sha1msg2_epu32(msg3, msg2);
        msg1 = _mm_sha1msg1_epu32(msg1, msg2);
        msg0 = _mm_xor_si128(msg0, msg2);

        /* Rounds 44..47 */
        e1 = _mm_sha1nexte_epu32(e1, msg3);
        e0 = abcd;
        abcd = _mm_sha1rnds4_epu32(abcd, e1, 2);
        msg0 = _mm_sha1msg2_epu32(msg0, msg3);
        msg2 = _mm_sha1msg1_epu32(msg2, msg3);
        msg1 = _mm_xor_si128(msg1, msg3);

        /* Rounds 48..51 */
        e0 = _mm_sha1nexte_epu32(e0, msg0);
        e1 = abcd;
        abcd = _mm_sha1rnds4_epu32(abcd, e0, 2);
        msg1 = _mm_sha1msg2_epu32(msg1, msg0);
        msg3 = _mm_sha1msg1_epu32(msg3, msg0);
        msg2 = _mm_xor_si128(msg2, msg0);

        /* Rounds 52..55 */
        e1 = _mm_sha1nexte_epu32(e1, msg1);
        e0 = abcd;
        abcd = _mm_sha1rnds4_epu32(abcd, e1, 2);
        msg2 = _mm_sha1msg2_epu32(msg2, msg1);
        msg0 = _mm_sha1msg1_epu32(msg0, msg1);
        msg3 = _mm_xor_si128(msg3, msg1);

        /* Rounds 56..59 */
        e0 = _mm_sha1nexte_epu32(e0, msg2);
        e1 = abcd;
        abcd = _mm_sha1rnds4_epu32(abcd, e0, 2);
        msg3 = _mm_sha1msg2_epu32(msg3, msg2);
        msg1 = _mm_sha1msg1_epu32(msg1, msg2);
        msg0 = _mm_xor_si128(msg0, msg2);

        /* Rounds 60..63 */
        e1 = _mm_sha1nexte_epu32(e1, msg3);
        e0 = abcd;
        abcd = _mm_sha1rnds4_epu32(abcd, e1, 3);
        msg0 = _mm_sha1msg2_epu32(msg0, msg3);
        msg2 = _mm_sha1msg1_epu32(msg2, msg3);
        msg1 = _mm_xor_si128(msg1, msg3);

        /* Rounds 64..67 */
        e0 = _mm_sha1nexte_epu32(e0, msg0);
        e1 = abcd;
        abcd = _mm_sha1rnds4_epu32(abcd, e0, 3);
        msg1 = _mm_sha1msg2_epu32(msg1, msg0);
        msg3 = _mm_sha1msg1_epu32(msg3, msg0);
        msg2 = _mm_xor_si128(msg2, msg0);

        /* Rounds 68..71 */
        e1 = _mm_sha1nexte_epu32(e1, msg1);
        e0 = abcd;
        abcd = _mm_sha1rnds4_epu32(abcd, e1, 3);
        msg2 = _mm_sha1msg2_epu32(msg2, msg1);
        msg3 = _mm_xor_si128(msg3, msg1);

        /* Rounds 72..75 */
        e0 = _mm_sha1nexte_epu32(e0, msg2);
        e1 = abcd;
        abcd = _mm_sha1rnds4_epu32(abcd, e0, 3);
        msg3 = _mm_sha1msg2_epu32(msg3, msg2);

        /* Rounds 76..79 */
        e1 = _mm_sha1nexte_epu32(e1, msg3);
        e0 = abcd;
        abcd = _mm_sha1rnds4_epu32(abcd, e1, 3);

        /* Combine state */
        e0 = _mm_sha1nexte_epu32(e0, e0_save);
        abcd = _mm_add_epi32(abcd, abcd_save);
    }

    abcd = _mm_shuffle_epi32(abcd, 0x1B);
    _mm_storeu_si128((__m128i*)h, abcd);
    h[4] = (uint32_t)_mm_extract_epi32(e0, 3);
}

#elif EDAT_ARM64

/* One 4-round group: choose/parity/majority op updates the abcd vector, then
 * SHA1H derives the next e from lane 0 of the previous abcd. The optional
 * SHA1SU0/SU1 pair extends the 16-word message schedule four words at a time. */
#define EDAT_SHA1_ARM_GROUP(op, kval, W, W1, W2, W3, sched) do { \
        uint32x4_t _wk = vaddq_u32((W), (kval)); \
        uint32x4_t _old = abcd; \
        abcd = op(abcd, e, _wk); \
        e = vsha1h_u32(vgetq_lane_u32(_old, 0)); \
        if (sched) { \
            (W) = vsha1su1q_u32(vsha1su0q_u32((W), (W1), (W2)), (W3)); \
        } \
    } while (0)

EDAT_TARGET_SHA
static void sha1_blocks_hw(uint32_t h[5], const uint8_t* p, size_t nblocks)
{
    if (nblocks == 0) return;
    uint32x4_t abcd = vld1q_u32(h);
    uint32_t e = h[4];
    const uint32x4_t k0 = vdupq_n_u32(0x5A827999u);
    const uint32x4_t k1 = vdupq_n_u32(0x6ED9EBA1u);
    const uint32x4_t k2 = vdupq_n_u32(0x8F1BBCDCu);
    const uint32x4_t k3 = vdupq_n_u32(0xCA62C1D6u);

    while (nblocks--) {
        uint32x4_t abcd_save = abcd;
        uint32_t e_save = e;
        uint32x4_t w0 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p +  0)));
        uint32x4_t w1 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p + 16)));
        uint32x4_t w2 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p + 32)));
        uint32x4_t w3 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p + 48)));
        p += 64;

        /* Rounds 0..19 (choose) */
        EDAT_SHA1_ARM_GROUP(vsha1cq_u32, k0, w0, w1, w2, w3, 1);
        EDAT_SHA1_ARM_GROUP(vsha1cq_u32, k0, w1, w2, w3, w0, 1);
        EDAT_SHA1_ARM_GROUP(vsha1cq_u32, k0, w2, w3, w0, w1, 1);
        EDAT_SHA1_ARM_GROUP(vsha1cq_u32, k0, w3, w0, w1, w2, 1);
        EDAT_SHA1_ARM_GROUP(vsha1cq_u32, k0, w0, w1, w2, w3, 1);

        /* Rounds 20..39 (parity) */
        EDAT_SHA1_ARM_GROUP(vsha1pq_u32, k1, w1, w2, w3, w0, 1);
        EDAT_SHA1_ARM_GROUP(vsha1pq_u32, k1, w2, w3, w0, w1, 1);
        EDAT_SHA1_ARM_GROUP(vsha1pq_u32, k1, w3, w0, w1, w2, 1);
        EDAT_SHA1_ARM_GROUP(vsha1pq_u32, k1, w0, w1, w2, w3, 1);
        EDAT_SHA1_ARM_GROUP(vsha1pq_u32, k1, w1, w2, w3, w0, 1);

        /* Rounds 40..59 (majority) */
        EDAT_SHA1_ARM_GROUP(vsha1mq_u32, k2, w2, w3, w0, w1, 1);
        EDAT_SHA1_ARM_GROUP(vsha1mq_u32, k2, w3, w0, w1, w2, 1);
        EDAT_SHA1_ARM_GROUP(vsha1mq_u32, k2, w0, w1, w2, w3, 1);
        EDAT_SHA1_ARM_GROUP(vsha1mq_u32, k2, w1, w2, w3, w0, 1);
        EDAT_SHA1_ARM_GROUP(vsha1mq_u32, k2, w2, w3, w0, w1, 1);

        /* Rounds 60..79 (parity) */
        EDAT_SHA1_ARM_GROUP(vsha1pq_u32, k3, w3, w0, w1, w2, 1);
        EDAT_SHA1_ARM_GROUP(vsha1pq_u32, k3, w0, w1, w2, w3, 0);
        EDAT_SHA1_ARM_GROUP(vsha1pq_u32, k3, w1, w2, w3, w0, 0);
        EDAT_SHA1_ARM_GROUP(vsha1pq_u32, k3, w2, w3, w0, w1, 0);
        EDAT_SHA1_ARM_GROUP(vsha1pq_u32, k3, w3, w0, w1, w2, 0);

        e += e_save;
        abcd = vaddq_u32(abcd, abcd_save);
    }

    vst1q_u32(h, abcd);
    h[4] = e;
}

#undef EDAT_SHA1_ARM_GROUP

#endif /* EDAT_X86_64 / EDAT_ARM64 */

static void sha1_init(sha1_ctx* c)
{
    c->h[0] = 0x67452301u; c->h[1] = 0xEFCDAB89u; c->h[2] = 0x98BADCFEu;
    c->h[3] = 0x10325476u; c->h[4] = 0xC3D2E1F0u;
    c->len = 0; c->n = 0;
}

static void sha1_update_fn(sha1_ctx* c, const uint8_t* p, size_t n,
                           void (*blocks_fn)(uint32_t[5], const uint8_t*, size_t))
{
    c->len += n;
    if (c->n > 0) {
        size_t take = 64 - c->n;
        if (take > n) {
            memcpy(c->buf + c->n, p, n);
            c->n += n;
            return;
        }
        memcpy(c->buf + c->n, p, take);
        blocks_fn(c->h, c->buf, 1);
        c->n = 0;
        p += take;
        n -= take;
    }
    if (n >= 64) {
        size_t nblk = n >> 6;
        blocks_fn(c->h, p, nblk);
        p += nblk << 6;
        n &= 63;
    }
    if (n > 0) {
        memcpy(c->buf, p, n);
        c->n = n;
    }
}

static void sha1_final_fn(sha1_ctx* c, uint8_t out[20],
                          void (*blocks_fn)(uint32_t[5], const uint8_t*, size_t))
{
    uint64_t bits = c->len * 8;
    size_t n = c->n;
    c->buf[n++] = 0x80;
    if (n > 56) {
        if (n < 64) memset(c->buf + n, 0, 64 - n);
        blocks_fn(c->h, c->buf, 1);
        n = 0;
    }
    if (n < 56) memset(c->buf + n, 0, 56 - n);
    put_be64(c->buf + 56, bits);
    blocks_fn(c->h, c->buf, 1);
    for (int i = 0; i < 5; i++) put_be32(out + i * 4, c->h[i]);
}

static void sha1_update(sha1_ctx* c, const uint8_t* p, size_t n)
{
#if EDAT_HW_SHA
    if (edat_cpu_features() & EDAT_CPU_SHA) { sha1_update_fn(c, p, n, sha1_blocks_hw); return; }
#endif
    sha1_update_fn(c, p, n, sha1_blocks_sw);
}

static void sha1_final(sha1_ctx* c, uint8_t out[20])
{
#if EDAT_HW_SHA
    if (edat_cpu_features() & EDAT_CPU_SHA) { sha1_final_fn(c, out, sha1_blocks_hw); return; }
#endif
    sha1_final_fn(c, out, sha1_blocks_sw);
}

/* HMAC-SHA1. The EDAT key lengths (0x10, 0x14) are both under the 64-byte block
 * size, so the key is only zero-padded, never hashed down. */
static void hmac_sha1_fn(const uint8_t* key, size_t keylen,
                         const uint8_t* msg, size_t msglen, uint8_t out[20],
                         void (*blocks_fn)(uint32_t[5], const uint8_t*, size_t))
{
    uint64_t k[8] = {0}, ipad[8], opad[8];
    uint8_t inner[20];
    if (keylen > 64) {
        sha1_ctx t;
        sha1_init(&t);
        sha1_update_fn(&t, key, keylen, blocks_fn);
        sha1_final_fn(&t, (uint8_t*)k, blocks_fn);
    } else if (keylen > 0) {
        memcpy(k, key, keylen);
    }
    for (int i = 0; i < 8; i++) {
        ipad[i] = k[i] ^ 0x3636363636363636ull;
        opad[i] = k[i] ^ 0x5C5C5C5C5C5C5C5Cull;
    }

    sha1_ctx c;
    sha1_init(&c);
    c.len = 64;
    blocks_fn(c.h, (const uint8_t*)ipad, 1);
    sha1_update_fn(&c, msg, msglen, blocks_fn);
    sha1_final_fn(&c, inner, blocks_fn);

    sha1_init(&c);
    c.len = 64 + 20;
    blocks_fn(c.h, (const uint8_t*)opad, 1);
    memcpy(c.buf, inner, 20);
    c.buf[20] = 0x80;
    memset(c.buf + 21, 0, 35);
    put_be64(c.buf + 56, (64ull + 20ull) * 8ull);
    blocks_fn(c.h, c.buf, 1);
    for (int i = 0; i < 5; i++) put_be32(out + i * 4, c.h[i]);
}

static void hmac_sha1(const uint8_t* key, size_t keylen,
                      const uint8_t* msg, size_t msglen, uint8_t out[20])
{
#if EDAT_HW_SHA
    if (edat_cpu_features() & EDAT_CPU_SHA) {
        hmac_sha1_fn(key, keylen, msg, msglen, out, sha1_blocks_hw);
        return;
    }
#endif
    hmac_sha1_fn(key, keylen, msg, msglen, out, sha1_blocks_sw);
}

/* ---------------------------------------------------------------------------
 * NPDRM constants (the published set)
 * -----------------------------------------------------------------------*/

static const uint8_t EDAT_KEY_0[16] = {
    0xBE,0x95,0x9C,0xA8,0x30,0x8D,0xEF,0xA2,0xE5,0xE1,0x80,0xC6,0x37,0x12,0xA9,0xAE };
static const uint8_t EDAT_KEY_1[16] = {
    0x4C,0xA9,0xC1,0x4B,0x01,0xC9,0x53,0x09,0x96,0x9B,0xEC,0x68,0xAA,0x0B,0xC0,0x81 };

static const struct { const char* name; uint8_t key[16]; } KLIC_CANDIDATES[] = {
    { "NP_PSX_KEY",   { 0x52,0xC0,0xB5,0xCA,0x76,0xD6,0x13,0x4B,
                        0xB4,0x5F,0xC6,0x6C,0xA6,0x37,0xF2,0xC1 } },  /* PSOne Classics */
    { "NP_KLIC_FREE", { 0x72,0xF9,0x90,0x78,0x8F,0x9C,0xFF,0x74,
                        0x57,0x25,0xF0,0x8E,0x4C,0x12,0x83,0x87 } },  /* free content   */
    { "NP_PSP_KEY_1", { 0x2A,0x6A,0xFB,0xCF,0x43,0xD1,0x57,0x9F,
                        0x7D,0x73,0x87,0x41,0xA1,0x3B,0xD4,0x2E } },  /* PSP Minis      */
    { "NP_PSP_KEY_2", { 0x0D,0xB8,0x57,0x32,0x36,0x6C,0xD7,0x34,
                        0xFC,0x87,0x9E,0x74,0x33,0x43,0xBB,0x4F } },  /* PSP Remasters  */
};

static const uint8_t NP_OMAC_KEY_2[16] = {
    0x6B,0xA5,0x29,0x76,0xEF,0xDA,0x16,0xEF,0x3C,0x33,0x9F,0xB2,0x97,0x1E,0x25,0x6B };
static const uint8_t SDAT_KEY[16] = {
    0x0D,0x65,0x5E,0xF8,0xE6,0x74,0xA9,0x8A,0xB8,0x50,0x5C,0xFA,0x7D,0x01,0x29,0x33 };

#define SDAT_FLAG               0x01000000u
#define EDAT_COMPRESSED_FLAG    0x00000001u
#define EDAT_FLAG_0x02          0x00000002u
#define EDAT_ENCRYPTED_KEY_FLAG 0x00000008u
#define EDAT_FLAG_0x10          0x00000010u
#define EDAT_FLAG_0x20          0x00000020u
#define EDAT_DEBUG_DATA_FLAG    0x80000000u

/* ---------------------------------------------------------------------------
 * Self-test
 * -----------------------------------------------------------------------*/
int edat_selftest(void)
{
    /* FIPS-197 AES-128 */
    static const uint8_t k[16] = {0x00,0x01,0x02,0x03,0x04,0x05,0x06,0x07,
                                  0x08,0x09,0x0a,0x0b,0x0c,0x0d,0x0e,0x0f};
    static const uint8_t p[16] = {0x00,0x11,0x22,0x33,0x44,0x55,0x66,0x77,
                                  0x88,0x99,0xaa,0xbb,0xcc,0xdd,0xee,0xff};
    static const uint8_t c[16] = {0x69,0xc4,0xe0,0xd8,0x6a,0x7b,0x04,0x30,
                                  0xd8,0xcd,0xb7,0x80,0x70,0xb4,0xc5,0x5a};
    uint8_t rk[176], out[16];
    aes128_expand(k, rk);
    aes128_encrypt_block(rk, p, out);
    if (memcmp(out, c, 16) != 0) return -1;
    aes128_decrypt_block(rk, c, out);
    if (memcmp(out, p, 16) != 0) return -2;

    /* RFC 4493 AES-CMAC, empty message */
    static const uint8_t ck[16] = {0x2b,0x7e,0x15,0x16,0x28,0xae,0xd2,0xa6,
                                   0xab,0xf7,0x15,0x88,0x09,0xcf,0x4f,0x3c};
    static const uint8_t cm[16] = {0xbb,0x1d,0x69,0x29,0xe9,0x59,0x37,0x28,
                                   0x7f,0xa3,0x7d,0x12,0x9b,0x75,0x67,0x46};
    uint8_t mac[16];
    aes128_cmac(ck, NULL, 0, mac);
    if (memcmp(mac, cm, 16) != 0) return -3;

    /* FIPS-180 SHA-1("abc") */
    static const uint8_t sv[20] = {0xa9,0x99,0x3e,0x36,0x47,0x06,0x81,0x6a,0xba,0x3e,
                                   0x25,0x71,0x78,0x50,0xc2,0x6c,0x9c,0xd0,0xd8,0x9d};
    uint8_t sd[20]; sha1_ctx sc;
    sha1_init(&sc); sha1_update(&sc, (const uint8_t*)"abc", 3); sha1_final(&sc, sd);
    if (memcmp(sd, sv, 20) != 0) return -4;

    /* RFC 2202 HMAC-SHA1 case 1 */
    static const uint8_t hk[20] = {0x0b,0x0b,0x0b,0x0b,0x0b,0x0b,0x0b,0x0b,0x0b,0x0b,
                                   0x0b,0x0b,0x0b,0x0b,0x0b,0x0b,0x0b,0x0b,0x0b,0x0b};
    static const uint8_t hv[20] = {0xb6,0x17,0x31,0x86,0x55,0x05,0x72,0x64,0xe2,0x8b,
                                   0xc0,0xb6,0xfb,0x37,0x8c,0x8e,0xf1,0x46,0xbe,0x00};
    uint8_t hd[20];
    hmac_sha1(hk, 20, (const uint8_t*)"Hi There", 8, hd);
    if (memcmp(hd, hv, 20) != 0) return -5;
    return 0;
}

/* ---------------------------------------------------------------------------
 * EDAT
 * -----------------------------------------------------------------------*/
int edat_is_npd(const char* host_path)
{
    FILE* f = fopen(host_path, "rb");
    if (!f) return 0;
    uint8_t m[4] = {0};
    size_t n = fread(m, 1, 4, f);
    fclose(f);
    return n == 4 && m[0] == 'N' && m[1] == 'P' && m[2] == 'D' && m[3] == 0;
}

/* The RIF key for a license-type-1/2 EDAT: $PS3_RIF_KEY as 32 hex chars, else
 * the 16 raw bytes of a <file>.rifkey sidecar. */
static int edat_rif_key(const char* in_path, uint8_t out[16])
{
    const char* e = getenv("PS3_RIF_KEY");
    if (e) {
        int n = 0;
        for (; n < 16 && e[n*2] && e[n*2+1]; n++) {
            char b[3] = { e[n*2], e[n*2+1], 0 };
            char* end = NULL;
            long v = strtol(b, &end, 16);
            if (end != b + 2) break;
            out[n] = (uint8_t)v;
        }
        if (n == 16) return 1;
        fprintf(stderr, "[edat] PS3_RIF_KEY is not 32 hex chars -- ignoring\n");
    }
    char side[1100];
    if ((size_t)snprintf(side, sizeof side, "%s.rifkey", in_path) >= sizeof side) return 0;
    FILE* f = fopen(side, "rb");
    if (!f) return 0;
    size_t n = fread(out, 1, 16, f);
    fclose(f);
    if (n == 16) { fprintf(stderr, "[edat] RIF key from %s\n", side); return 1; }
    return 0;
}

int edat_decrypt_file(const char* in_path, const char* out_path)
{
    static int checked = 0;
    if (!EDAT_LOAD_RLX32(&checked)) {
        int rc = edat_selftest();
        EDAT_STORE_RLX32(&checked, 1);
        if (rc != 0) {
            fprintf(stderr, "[edat] SELF-TEST FAILED (%d) -- refusing to decrypt; the "
                            "AES/CMAC primitives are wrong and would silently produce "
                            "garbage\n", rc);
            return -100;
        }
    }

    FILE* in = fopen(in_path, "rb");
    if (!in) return -1;
    setvbuf(in, NULL, _IOFBF, 65536);

    uint8_t hdr[0x100];
    if (fread(hdr, 1, sizeof hdr, in) != sizeof hdr) { fclose(in); return -2; }

    uint32_t version  = be32(hdr + 0x04);
    uint32_t license  = be32(hdr + 0x08);
    const uint8_t* digest   = hdr + 0x40;
    const uint8_t* dev_hash = hdr + 0x60;
    uint32_t flags      = be32(hdr + 0x80);
    uint32_t block_size = be32(hdr + 0x84);
    uint64_t file_size  = be64(hdr + 0x88);

    fprintf(stderr, "[edat] %s: version=%u license=%u flags=0x%08X block=0x%X size=%llu\n",
            in_path, version, license, flags, block_size,
            (unsigned long long)file_size);

    if (flags & (EDAT_COMPRESSED_FLAG | EDAT_DEBUG_DATA_FLAG)) {
        fprintf(stderr, "[edat] unsupported flags 0x%08X (per-block zlib compression "
                        "and debug data are not implemented)\n", flags);
        fclose(in); return -3;
    }
    if (block_size == 0 || block_size > (16u << 20)) { fclose(in); return -4; }

    uint8_t key[16];
    int have_key = 0;
    if (flags & SDAT_FLAG) {
        xor16(key, dev_hash, SDAT_KEY);
        fprintf(stderr, "[edat] SDAT: key derived from dev_hash\n");
        have_key = 1;
    } else {
        int found = -1;
        for (int c = 0; c < (int)(sizeof KLIC_CANDIDATES / sizeof KLIC_CANDIDATES[0]); c++) {
            uint8_t ck[16], mac[16];
            xor16(ck, KLIC_CANDIDATES[c].key, NP_OMAC_KEY_2);
            aes128_cmac(ck, hdr, 0x60, mac);
            if (memcmp(mac, dev_hash, 16) == 0) { found = c; break; }
        }
        if (found >= 0 && (license & 3) == 3) {
            memcpy(key, KLIC_CANDIDATES[found].key, 16);
            have_key = 1;
            fprintf(stderr, "[edat] klicensee %s verified against dev_hash\n",
                    KLIC_CANDIDATES[found].name);
        } else if (edat_rif_key(in_path, key)) {
            have_key = 1;
            fprintf(stderr, "[edat] license type %u: using the supplied RIF key%s\n",
                    license, found >= 0 ? "" : " (dev_hash names an unknown klicensee)");
        }
        if (!have_key) {
            fprintf(stderr,
                "[edat] license type %u needs a RIF key and none was supplied.\n"
                "[edat]   set PS3_RIF_KEY=<32 hex chars>, or put the 16 raw bytes in\n"
                "[edat]   %s.rifkey -- it is derived from your own .rap for this\n"
                "[edat]   content id, which this runtime deliberately cannot do for you.\n",
                license, in_path);
            fclose(in); return -6;
        }
    }

    uint32_t total_blocks = (uint32_t)((file_size + block_size - 1) / block_size);

    const uint32_t meta_size = (flags & (EDAT_COMPRESSED_FLAG | EDAT_FLAG_0x20)) ? 0x20 : 0x10;
    const int      meta_leads = (flags & EDAT_FLAG_0x20) != 0;
    const uint64_t data_base  = 0x100 + (uint64_t)total_blocks * meta_size;

    const int enc_key  = (flags & EDAT_ENCRYPTED_KEY_FLAG) != 0;
    const int flag_0x10 = (flags & EDAT_FLAG_0x10) != 0;
    const int hash_alg = !flag_0x10 ? 2 : (!(flags & EDAT_FLAG_0x20) ? 4 : 1);
    const uint8_t* erk = (version == 4) ? EDAT_KEY_1 : EDAT_KEY_0;

    FILE* out = fopen(out_path, "wb");
    if (!out) { fclose(in); return -7; }
    setvbuf(out, NULL, _IOFBF, 65536);

    uint8_t* enc = (uint8_t*)malloc(block_size + 16);
    uint8_t* dec = (uint8_t*)malloc(block_size + 16);
    /* Batch-read metadata table when !meta_leads to eliminate 2 fseek/block. */
    const uint32_t meta_batch = (!meta_leads && total_blocks > 0)
                                    ? (total_blocks < 4096u ? total_blocks : 4096u)
                                    : 0u;
    uint8_t* meta_buf = meta_batch ? (uint8_t*)malloc((size_t)meta_batch * meta_size) : NULL;
    if (!enc || !dec || (meta_batch && !meta_buf)) {
        free(enc); free(dec); free(meta_buf);
        fclose(in); fclose(out);
        return -8;
    }

    const int cpu_caps = edat_cpu_features();
    const int use_aes_hw = (cpu_caps & EDAT_CPU_AES) != 0;
#if EDAT_HW_SHA
    const int use_sha_hw = (cpu_caps & EDAT_CPU_SHA) != 0;
#endif

    uint8_t rk_file[176];
    aes128_expand_fast(use_aes_hw, key, rk_file);
    uint32_t w_file_sw[44];
    aes128_load_rk_words(rk_file, w_file_sw);

    /* Expand the constant ERK wrapper key once outside the block loop. */
    uint8_t rk_erk[176];
#if EDAT_HW_AES
    uint8_t drk_erk_hw[176];
#endif
    uint32_t dw_erk_sw[44];
    if (enc_key) {
        aes128_expand_fast(use_aes_hw, erk, rk_erk);
#if EDAT_HW_AES
        if (use_aes_hw) aes128_prepare_dec_hw(rk_erk, drk_erk_hw);
        else
#endif
            aes128_prepare_dec_sw(rk_erk, dw_erk_sw);
    }

    static const uint8_t zero_iv[16] = {0};
    const uint8_t* cbc_iv = (version <= 1) ? zero_iv : digest;
    const size_t hmac_key_len = (hash_alg == 1) ? 20u : 16u;

    uint8_t bk[16] = {0};
    if (version > 1) memcpy(bk, dev_hash, 12);

    uint64_t cur_pos = 0x100;
    uint32_t meta_batch_start = 0, meta_batch_count = 0;

    int rc = 0;
    uint64_t written = 0;
    for (uint32_t b = 0; b < total_blocks; b++) {
        uint8_t meta_inline[0x20];
        const uint8_t* meta = meta_inline;
        if (meta_leads) {
            uint64_t meta_off = 0x100 + (uint64_t)b * (meta_size + block_size);
            if (cur_pos != meta_off) {
                if (EDAT_FSEEK(in, meta_off) != 0) { rc = -9; break; }
                cur_pos = meta_off;
            }
            if (fread(meta_inline, 1, meta_size, in) != meta_size) { rc = -9; break; }
            cur_pos += meta_size;
        } else {
            if (b >= meta_batch_start + meta_batch_count) {
                uint32_t rem_blk = total_blocks - b;
                uint32_t cnt = rem_blk < meta_batch ? rem_blk : meta_batch;
                uint64_t meta_off = 0x100 + (uint64_t)b * meta_size;
                if (cur_pos != meta_off) {
                    if (EDAT_FSEEK(in, meta_off) != 0) { rc = -9; break; }
                    cur_pos = meta_off;
                }
                size_t want = (size_t)cnt * meta_size;
                if (fread(meta_buf, 1, want, in) != want) { rc = -9; break; }
                cur_pos += want;
                meta_batch_start = b;
                meta_batch_count = cnt;
            }
            meta = meta_buf + (size_t)(b - meta_batch_start) * meta_size;
        }

        uint8_t block_hash[16];
        if (meta_size == 0x20) xor16(block_hash, meta, meta + 16);
        else                   memcpy(block_hash, meta, 16);

        uint64_t len = block_size;
        if (b == total_blocks - 1 && (file_size % block_size))
            len = file_size % block_size;
        uint64_t padded = (len + 15) & ~(uint64_t)15;

        uint64_t data_off = meta_leads
            ? (0x100 + (uint64_t)b * (meta_size + block_size) + meta_size)
            : (data_base + (uint64_t)b * block_size);
        if (cur_pos != data_off) {
            if (EDAT_FSEEK(in, data_off) != 0) { rc = -10; break; }
            cur_pos = data_off;
        }
        if (fread(enc, 1, (size_t)padded, in) != padded) { rc = -10; break; }
        cur_pos += padded;

        /* Derive block key and hash seed. */
        put_be32(bk + 12, b);
        uint8_t kres[16], hseed[16], ckey[16], hkey[20];
        aes128_encrypt_block_prepared(use_aes_hw, rk_file, w_file_sw, bk, kres);
        if (flag_0x10) aes128_encrypt_block_prepared(use_aes_hw, rk_file, w_file_sw, kres, hseed);
        else           memcpy(hseed, kres, 16);

        if (enc_key) {
#if EDAT_HW_AES
            if (use_aes_hw) {
                aes128_decrypt_block_hw_drk(drk_erk_hw, kres,  ckey);
                aes128_decrypt_block_hw_drk(drk_erk_hw, hseed, hkey);
            } else
#endif
            {
                aes128_decrypt_words_sw(dw_erk_sw, kres,  ckey);
                aes128_decrypt_words_sw(dw_erk_sw, hseed, hkey);
            }
        } else {
            memcpy(ckey, kres, 16);
            memcpy(hkey, hseed, 16);
        }
        if (hmac_key_len > 16u) memset(hkey + 16, 0, 4);

        uint8_t mac[20];
        uint8_t rk_c[176];
        int have_rk_c = 0;
        int fused_cbc = 0;

        if (hash_alg == 2) {
            if (!flag_0x10) {
                /* ckey == hkey: expand once and reuse for both CMAC and CBC. */
                aes128_expand_fast(use_aes_hw, ckey, rk_c);
                have_rk_c = 1;
#if EDAT_HW_AES
                if (use_aes_hw) {
                    aes128_cmac_cbc_rk_hw(rk_c, cbc_iv, enc, dec, (size_t)padded, mac);
                } else
#endif
                {
                    aes128_cmac_cbc_rk_sw(rk_c, cbc_iv, enc, dec, (size_t)padded, mac);
                }
                fused_cbc = 1;
            } else {
                aes128_expand_fast(use_aes_hw, hkey, rk_c);
                aes128_cmac_rk_fast(use_aes_hw, rk_c, enc, (size_t)padded, mac);
            }
        } else {
#if EDAT_HW_SHA
            if (use_sha_hw) hmac_sha1_fn(hkey, hmac_key_len, enc, (size_t)padded, mac, sha1_blocks_hw);
            else
#endif
                hmac_sha1_fn(hkey, hmac_key_len, enc, (size_t)padded, mac, sha1_blocks_sw);
        }
        if (memcmp(mac, block_hash, 16) != 0) {
            fprintf(stderr, "[edat] block %u hash mismatch -- wrong key or corrupt "
                            "file; stopping rather than writing garbage\n", b);
            rc = -11; break;
        }

        if (!fused_cbc) {
            if (!have_rk_c) aes128_expand_fast(use_aes_hw, ckey, rk_c);
            aes128_cbc_decrypt_rk_fast(use_aes_hw, rk_c, cbc_iv, enc, dec, (size_t)padded);
        }
        if (fwrite(dec, 1, (size_t)len, out) != len) { rc = -12; break; }
        written += len;
    }

    (void)cpu_caps;
    free(meta_buf);
    free(enc);
    free(dec);
    fclose(in);
    fclose(out);

    if (rc == 0)
        fprintf(stderr, "[edat] decrypted %llu bytes -> %s\n",
                (unsigned long long)written, out_path);
    else
        remove(out_path);   /* never leave a half-written cache behind */
    return rc;
}

const char* edat_resolve(const char* host_path, char* buf, size_t cap)
{
    static int enabled = -1;
    int en = EDAT_LOAD_RLX32(&enabled);
    if (en < 0) {
        const char* e = getenv("PS3_EDAT");
        en = (e && e[0] == '0') ? 0 : 1;
        EDAT_STORE_RLX32(&enabled, en);
    }
    if (!en || !host_path || !edat_is_npd(host_path)) return host_path;

    if ((size_t)snprintf(buf, cap, "%s.dec", host_path) >= cap) return host_path;

    struct stat ss, ds;
    if (stat(host_path, &ss) == 0 && stat(buf, &ds) == 0 && ds.st_mtime >= ss.st_mtime)
        return buf;                                    /* cache still valid */

    if (edat_decrypt_file(host_path, buf) != 0) return host_path;
    return buf;
}
