/*
 * SDATA/EDAT (NPD) decryption for cellFsSdataOpen.
 *
 * PS3 titles store protected data (LBP: its SPU job code modules) in .sdat
 * files -- an NPD container encrypted per 0x4000-byte block with AES-128. SDATA
 * (the SDAT_FLAG variant) is self-decryptable with fixed keys, no NPDRM
 * license. Algorithm verified against RPCS3 Crypto/unedat.cpp and validated by
 * decrypting LBP's data.sdat to its plaintext "FSHb" container.
 *
 * Per block n:
 *   crypt_key  = dev_hash ^ SDAT_KEY
 *   b_key      = dev_hash[0:12] || be32(n)
 *   key_result = AES_ECB_encrypt(crypt_key, b_key)
 *   key_final  = (flags & 0x08 ENCRYPTED_KEY) ? AES_CBC_decrypt(EDAT_KEY_0, 0, key_result)
 *                                             : key_result
 *   plaintext  = AES_CBC_decrypt(key_final, iv=npd.digest, ciphertext)
 *
 * Self-contained AES-128: hardware AES-NI (8-way interleaved CBC, compile-time
 * __AES__ or runtime CPUID-dispatched on GCC/Clang x86-64) with a thread-safe
 * Equivalent Inverse Cipher T-table fallback (no lazy rsbox init race, no
 * bit-by-bit GF(2^8) multiply loops).
 */
#ifndef SDATA_DECRYPT_H
#define SDATA_DECRYPT_H

#include <stdint.h>
#include <string.h>
#include <stdlib.h>

#if defined(__AES__) && defined(__SSE4_1__)
#  define SD_HAVE_STATIC_AESNI 1
#  include <wmmintrin.h>
#  include <smmintrin.h>
#else
#  define SD_HAVE_STATIC_AESNI 0
#endif

#if !SD_HAVE_STATIC_AESNI && (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#  define SD_HAVE_DYN_AESNI 1
#  if defined(_MSC_VER)
#    include <intrin.h>
#  else
#    include <cpuid.h>
#  endif
#  include <wmmintrin.h>
#  include <smmintrin.h>
#else
#  define SD_HAVE_DYN_AESNI 0
#endif

#if defined(_MSC_VER) && !defined(__clang__)
#  define SD_BSWAP32(x) _byteswap_ulong((uint32_t)(x))
#  define SD_BSWAP64(x) _byteswap_uint64((uint64_t)(x))
#elif defined(__GNUC__) || defined(__clang__)
#  define SD_BSWAP32(x) __builtin_bswap32((uint32_t)(x))
#  define SD_BSWAP64(x) __builtin_bswap64((uint64_t)(x))
#else
static inline uint32_t sd_bswap32_p_(uint32_t v){
    v = ((v & 0x00FF00FFu) << 8) | ((v & 0xFF00FF00u) >> 8);
    return (v << 16) | (v >> 16);
}
static inline uint64_t sd_bswap64_p_(uint64_t v){
    return ((uint64_t)sd_bswap32_p_((uint32_t)v) << 32) | sd_bswap32_p_((uint32_t)(v >> 32));
}
#  define SD_BSWAP32(x) sd_bswap32_p_((uint32_t)(x))
#  define SD_BSWAP64(x) sd_bswap64_p_((uint64_t)(x))
#endif

/* ---- AES-128 tables (const .rodata, 100% thread-safe) ----------------- */
static const uint8_t SD_sbox[256] = {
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
0x8c,0xa1,0x89,0x0d,0xbf,0xe6,0x42,0x68,0x41,0x99,0x2d,0x0f,0xb0,0x54,0xbb,0x16};

static const uint8_t SD_rsbox[256] = {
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
0x17,0x2b,0x04,0x7e,0xba,0x77,0xd6,0x26,0xe1,0x69,0x14,0x63,0x55,0x21,0x0c,0x7d};

static const uint32_t SD_Td0[256] = {
0x50a7f451u,0x5365417eu,0xc3a4171au,0x965e273au,0xcb6bab3bu,0xf1459d1fu,0xab58faacu,0x9303e34bu,
0x55fa3020u,0xf66d76adu,0x9176cc88u,0x254c02f5u,0xfcd7e54fu,0xd7cb2ac5u,0x80443526u,0x8fa362b5u,
0x495ab1deu,0x671bba25u,0x980eea45u,0xe1c0fe5du,0x02752fc3u,0x12f04c81u,0xa397468du,0xc6f9d36bu,
0xe75f8f03u,0x959c9215u,0xeb7a6dbfu,0xda595295u,0x2d83bed4u,0xd3217458u,0x2969e049u,0x44c8c98eu,
0x6a89c275u,0x78798ef4u,0x6b3e5899u,0xdd71b927u,0xb64fe1beu,0x17ad88f0u,0x66ac20c9u,0xb43ace7du,
0x184adf63u,0x82311ae5u,0x60335197u,0x457f5362u,0xe07764b1u,0x84ae6bbbu,0x1ca081feu,0x942b08f9u,
0x58684870u,0x19fd458fu,0x876cde94u,0xb7f87b52u,0x23d373abu,0xe2024b72u,0x578f1fe3u,0x2aab5566u,
0x0728ebb2u,0x03c2b52fu,0x9a7bc586u,0xa50837d3u,0xf2872830u,0xb2a5bf23u,0xba6a0302u,0x5c8216edu,
0x2b1ccf8au,0x92b479a7u,0xf0f207f3u,0xa1e2694eu,0xcdf4da65u,0xd5be0506u,0x1f6234d1u,0x8afea6c4u,
0x9d532e34u,0xa055f3a2u,0x32e18a05u,0x75ebf6a4u,0x39ec830bu,0xaaef6040u,0x069f715eu,0x51106ebdu,
0xf98a213eu,0x3d06dd96u,0xae053eddu,0x46bde64du,0xb58d5491u,0x055dc471u,0x6fd40604u,0xff155060u,
0x24fb9819u,0x97e9bdd6u,0xcc434089u,0x779ed967u,0xbd42e8b0u,0x888b8907u,0x385b19e7u,0xdbeec879u,
0x470a7ca1u,0xe90f427cu,0xc91e84f8u,0x00000000u,0x83868009u,0x48ed2b32u,0xac70111eu,0x4e725a6cu,
0xfbff0efdu,0x5638850fu,0x1ed5ae3du,0x27392d36u,0x64d90f0au,0x21a65c68u,0xd1545b9bu,0x3a2e3624u,
0xb1670a0cu,0x0fe75793u,0xd296eeb4u,0x9e919b1bu,0x4fc5c080u,0xa220dc61u,0x694b775au,0x161a121cu,
0x0aba93e2u,0xe52aa0c0u,0x43e0223cu,0x1d171b12u,0x0b0d090eu,0xadc78bf2u,0xb9a8b62du,0xc8a91e14u,
0x8519f157u,0x4c0775afu,0xbbdd99eeu,0xfd607fa3u,0x9f2601f7u,0xbcf5725cu,0xc53b6644u,0x347efb5bu,
0x7629438bu,0xdcc623cbu,0x68fcedb6u,0x63f1e4b8u,0xcadc31d7u,0x10856342u,0x40229713u,0x2011c684u,
0x7d244a85u,0xf83dbbd2u,0x1132f9aeu,0x6da129c7u,0x4b2f9e1du,0xf330b2dcu,0xec52860du,0xd0e3c177u,
0x6c16b32bu,0x99b970a9u,0xfa489411u,0x2264e947u,0xc48cfca8u,0x1a3ff0a0u,0xd82c7d56u,0xef903322u,
0xc74e4987u,0xc1d138d9u,0xfea2ca8cu,0x360bd498u,0xcf81f5a6u,0x28de7aa5u,0x268eb7dau,0xa4bfad3fu,
0xe49d3a2cu,0x0d927850u,0x9bcc5f6au,0x62467e54u,0xc2138df6u,0xe8b8d890u,0x5ef7392eu,0xf5afc382u,
0xbe805d9fu,0x7c93d069u,0xa92dd56fu,0xb31225cfu,0x3b99acc8u,0xa77d1810u,0x6e639ce8u,0x7bbb3bdbu,
0x097826cdu,0xf418596eu,0x01b79aecu,0xa89a4f83u,0x656e95e6u,0x7ee6ffaau,0x08cfbc21u,0xe6e815efu,
0xd99be7bau,0xce366f4au,0xd4099feau,0xd67cb029u,0xafb2a431u,0x31233f2au,0x3094a5c6u,0xc066a235u,
0x37bc4e74u,0xa6ca82fcu,0xb0d090e0u,0x15d8a733u,0x4a9804f1u,0xf7daec41u,0x0e50cd7fu,0x2ff69117u,
0x8dd64d76u,0x4db0ef43u,0x544daaccu,0xdf0496e4u,0xe3b5d19eu,0x1b886a4cu,0xb81f2cc1u,0x7f516546u,
0x04ea5e9du,0x5d358c01u,0x737487fau,0x2e410bfbu,0x5a1d67b3u,0x52d2db92u,0x335610e9u,0x1347d66du,
0x8c61d79au,0x7a0ca137u,0x8e14f859u,0x893c13ebu,0xee27a9ceu,0x35c961b7u,0xede51ce1u,0x3cb1477au,
0x59dfd29cu,0x3f73f255u,0x79ce1418u,0xbf37c773u,0xeacdf753u,0x5baafd5fu,0x146f3ddfu,0x86db4478u,
0x81f3afcau,0x3ec468b9u,0x2c342438u,0x5f40a3c2u,0x72c31d16u,0x0c25e2bcu,0x8b493c28u,0x41950dffu,
0x7101a839u,0xdeb30c08u,0x9ce4b4d8u,0x90c15664u,0x6184cb7bu,0x70b632d5u,0x745c6c48u,0x4257b8d0u};

static const uint32_t SD_Te0[256] = {
0xa56363c6u,0x847c7cf8u,0x997777eeu,0x8d7b7bf6u,0x0df2f2ffu,0xbd6b6bd6u,0xb16f6fdeu,0x54c5c591u,
0x50303060u,0x03010102u,0xa96767ceu,0x7d2b2b56u,0x19fefee7u,0x62d7d7b5u,0xe6abab4du,0x9a7676ecu,
0x45caca8fu,0x9d82821fu,0x40c9c989u,0x877d7dfau,0x15fafaefu,0xeb5959b2u,0xc947478eu,0x0bf0f0fbu,
0xecadad41u,0x67d4d4b3u,0xfda2a25fu,0xeaafaf45u,0xbf9c9c23u,0xf7a4a453u,0x967272e4u,0x5bc0c09bu,
0xc2b7b775u,0x1cfdfde1u,0xae93933du,0x6a26264cu,0x5a36366cu,0x413f3f7eu,0x02f7f7f5u,0x4fcccc83u,
0x5c343468u,0xf4a5a551u,0x34e5e5d1u,0x08f1f1f9u,0x937171e2u,0x73d8d8abu,0x53313162u,0x3f15152au,
0x0c040408u,0x52c7c795u,0x65232346u,0x5ec3c39du,0x28181830u,0xa1969637u,0x0f05050au,0xb59a9a2fu,
0x0907070eu,0x36121224u,0x9b80801bu,0x3de2e2dfu,0x26ebebcdu,0x6927274eu,0xcdb2b27fu,0x9f7575eau,
0x1b090912u,0x9e83831du,0x742c2c58u,0x2e1a1a34u,0x2d1b1b36u,0xb26e6edcu,0xee5a5ab4u,0xfba0a05bu,
0xf65252a4u,0x4d3b3b76u,0x61d6d6b7u,0xceb3b37du,0x7b292952u,0x3ee3e3ddu,0x712f2f5eu,0x97848413u,
0xf55353a6u,0x68d1d1b9u,0x00000000u,0x2cededc1u,0x60202040u,0x1ffcfce3u,0xc8b1b179u,0xed5b5bb6u,
0xbe6a6ad4u,0x46cbcb8du,0xd9bebe67u,0x4b393972u,0xde4a4a94u,0xd44c4c98u,0xe85858b0u,0x4acfcf85u,
0x6bd0d0bbu,0x2aefefc5u,0xe5aaaa4fu,0x16fbfbedu,0xc5434386u,0xd74d4d9au,0x55333366u,0x94858511u,
0xcf45458au,0x10f9f9e9u,0x06020204u,0x817f7ffeu,0xf05050a0u,0x443c3c78u,0xba9f9f25u,0xe3a8a84bu,
0xf35151a2u,0xfea3a35du,0xc0404080u,0x8a8f8f05u,0xad92923fu,0xbc9d9d21u,0x48383870u,0x04f5f5f1u,
0xdfbcbc63u,0xc1b6b677u,0x75dadaafu,0x63212142u,0x30101020u,0x1affffe5u,0x0ef3f3fdu,0x6dd2d2bfu,
0x4ccdcd81u,0x140c0c18u,0x35131326u,0x2fececc3u,0xe15f5fbeu,0xa2979735u,0xcc444488u,0x3917172eu,
0x57c4c493u,0xf2a7a755u,0x827e7efcu,0x473d3d7au,0xac6464c8u,0xe75d5dbau,0x2b191932u,0x957373e6u,
0xa06060c0u,0x98818119u,0xd14f4f9eu,0x7fdcdca3u,0x66222244u,0x7e2a2a54u,0xab90903bu,0x8388880bu,
0xca46468cu,0x29eeeec7u,0xd3b8b86bu,0x3c141428u,0x79dedea7u,0xe25e5ebcu,0x1d0b0b16u,0x76dbdbadu,
0x3be0e0dbu,0x56323264u,0x4e3a3a74u,0x1e0a0a14u,0xdb494992u,0x0a06060cu,0x6c242448u,0xe45c5cb8u,
0x5dc2c29fu,0x6ed3d3bdu,0xefacac43u,0xa66262c4u,0xa8919139u,0xa4959531u,0x37e4e4d3u,0x8b7979f2u,
0x32e7e7d5u,0x43c8c88bu,0x5937376eu,0xb76d6ddau,0x8c8d8d01u,0x64d5d5b1u,0xd24e4e9cu,0xe0a9a949u,
0xb46c6cd8u,0xfa5656acu,0x07f4f4f3u,0x25eaeacfu,0xaf6565cau,0x8e7a7af4u,0xe9aeae47u,0x18080810u,
0xd5baba6fu,0x887878f0u,0x6f25254au,0x722e2e5cu,0x241c1c38u,0xf1a6a657u,0xc7b4b473u,0x51c6c697u,
0x23e8e8cbu,0x7cdddda1u,0x9c7474e8u,0x211f1f3eu,0xdd4b4b96u,0xdcbdbd61u,0x868b8b0du,0x858a8a0fu,
0x907070e0u,0x423e3e7cu,0xc4b5b571u,0xaa6666ccu,0xd8484890u,0x05030306u,0x01f6f6f7u,0x120e0e1cu,
0xa36161c2u,0x5f35356au,0xf95757aeu,0xd0b9b969u,0x91868617u,0x58c1c199u,0x271d1d3au,0xb99e9e27u,
0x38e1e1d9u,0x13f8f8ebu,0xb398982bu,0x33111122u,0xbb6969d2u,0x70d9d9a9u,0x898e8e07u,0xa7949433u,
0xb69b9b2du,0x221e1e3cu,0x92878715u,0x20e9e9c9u,0x49cece87u,0xff5555aau,0x78282850u,0x7adfdfa5u,
0x8f8c8c03u,0xf8a1a159u,0x80898909u,0x170d0d1au,0xdabfbf65u,0x31e6e6d7u,0xc6424284u,0xb86868d0u,
0xc3414182u,0xb0999929u,0x772d2d5au,0x110f0f1eu,0xcbb0b07bu,0xfc5454a8u,0xd6bbbb6du,0x3a16162cu};

static const uint8_t SD_rcon[11] = {0x00,0x01,0x02,0x04,0x08,0x10,0x20,0x40,0x80,0x1b,0x36};

static inline uint8_t sd_xtime(uint8_t x){ return (uint8_t)((x<<1) ^ ((x>>7)*0x1b)); }
static inline uint8_t sd_mul(uint8_t x, uint8_t y){
    uint8_t r=0; for(int i=0;i<8;i++){ if(y&1) r^=x; uint8_t hi=x&0x80; x<<=1; if(hi) x^=0x1b; y>>=1;} return r;
}

static inline uint32_t sd_rotl32_(uint32_t x, unsigned n){ return (x << n) | (x >> (32u - n)); }
static inline uint32_t sd_ld_u32_(const uint8_t* p){ uint32_t v; memcpy(&v, p, 4); return v; }
static inline void     sd_st_u32_(uint8_t* p, uint32_t v){ memcpy(p, &v, 4); }

static inline void sd_key_expand(const uint8_t key[16], uint8_t rk[176]){
    memcpy(rk, key, 16);
    for(int i=16;i<176;i+=4){
        uint8_t t[4]; memcpy(t, rk+i-4, 4);
        if(i%16==0){
            uint8_t tmp=t[0]; t[0]=SD_sbox[t[1]]^SD_rcon[i/16]; t[1]=SD_sbox[t[2]]; t[2]=SD_sbox[t[3]]; t[3]=SD_sbox[tmp];
        }
        for(int j=0;j<4;j++) rk[i+j]=rk[i-16+j]^t[j];
    }
}

/* Equivalent Inverse Cipher round-key transform using SD_Td0[SD_sbox[x]] == InvMixColumns(x). */
static inline void sd_inv_key_expand_(const uint8_t enc_rk[176], uint32_t drk[44]){
    for(int c=0;c<4;c++) drk[c] = sd_ld_u32_(enc_rk + 160 + c*4);
    for(int r=1;r<10;r++){
        const uint8_t* src = enc_rk + (10 - r) * 16;
        for(int c=0;c<4;c++){
            uint32_t w = sd_ld_u32_(src + c*4);
            drk[r*4 + c] = SD_Td0[SD_sbox[w & 0xFFu]]
                         ^ sd_rotl32_(SD_Td0[SD_sbox[(w >> 8) & 0xFFu]], 8u)
                         ^ sd_rotl32_(SD_Td0[SD_sbox[(w >> 16) & 0xFFu]], 16u)
                         ^ sd_rotl32_(SD_Td0[SD_sbox[w >> 24]], 24u);
        }
    }
    for(int c=0;c<4;c++) drk[40 + c] = sd_ld_u32_(enc_rk + c*4);
}

static inline void sd_encrypt_block(const uint8_t rk[176], const uint8_t in[16], uint8_t out[16]){
    uint32_t s0 = sd_ld_u32_(in +  0) ^ sd_ld_u32_(rk +  0);
    uint32_t s1 = sd_ld_u32_(in +  4) ^ sd_ld_u32_(rk +  4);
    uint32_t s2 = sd_ld_u32_(in +  8) ^ sd_ld_u32_(rk +  8);
    uint32_t s3 = sd_ld_u32_(in + 12) ^ sd_ld_u32_(rk + 12);
    for(int round=1;round<10;round++){
        const uint8_t* rkp = rk + round*16;
        uint32_t t0 = SD_Te0[s0 & 0xFFu] ^ sd_rotl32_(SD_Te0[(s1 >> 8) & 0xFFu], 8u)
                    ^ sd_rotl32_(SD_Te0[(s2 >> 16) & 0xFFu], 16u) ^ sd_rotl32_(SD_Te0[s3 >> 24], 24u) ^ sd_ld_u32_(rkp + 0);
        uint32_t t1 = SD_Te0[s1 & 0xFFu] ^ sd_rotl32_(SD_Te0[(s2 >> 8) & 0xFFu], 8u)
                    ^ sd_rotl32_(SD_Te0[(s3 >> 16) & 0xFFu], 16u) ^ sd_rotl32_(SD_Te0[s0 >> 24], 24u) ^ sd_ld_u32_(rkp + 4);
        uint32_t t2 = SD_Te0[s2 & 0xFFu] ^ sd_rotl32_(SD_Te0[(s3 >> 8) & 0xFFu], 8u)
                    ^ sd_rotl32_(SD_Te0[(s0 >> 16) & 0xFFu], 16u) ^ sd_rotl32_(SD_Te0[s1 >> 24], 24u) ^ sd_ld_u32_(rkp + 8);
        uint32_t t3 = SD_Te0[s3 & 0xFFu] ^ sd_rotl32_(SD_Te0[(s0 >> 8) & 0xFFu], 8u)
                    ^ sd_rotl32_(SD_Te0[(s1 >> 16) & 0xFFu], 16u) ^ sd_rotl32_(SD_Te0[s2 >> 24], 24u) ^ sd_ld_u32_(rkp + 12);
        s0=t0; s1=t1; s2=t2; s3=t3;
    }
    const uint8_t* rk10 = rk + 160;
    uint32_t o0 = ((uint32_t)SD_sbox[s0 & 0xFFu] | ((uint32_t)SD_sbox[(s1 >> 8) & 0xFFu] << 8)
                 | ((uint32_t)SD_sbox[(s2 >> 16) & 0xFFu] << 16) | ((uint32_t)SD_sbox[s3 >> 24] << 24)) ^ sd_ld_u32_(rk10 + 0);
    uint32_t o1 = ((uint32_t)SD_sbox[s1 & 0xFFu] | ((uint32_t)SD_sbox[(s2 >> 8) & 0xFFu] << 8)
                 | ((uint32_t)SD_sbox[(s3 >> 16) & 0xFFu] << 16) | ((uint32_t)SD_sbox[s0 >> 24] << 24)) ^ sd_ld_u32_(rk10 + 4);
    uint32_t o2 = ((uint32_t)SD_sbox[s2 & 0xFFu] | ((uint32_t)SD_sbox[(s3 >> 8) & 0xFFu] << 8)
                 | ((uint32_t)SD_sbox[(s0 >> 16) & 0xFFu] << 16) | ((uint32_t)SD_sbox[s1 >> 24] << 24)) ^ sd_ld_u32_(rk10 + 8);
    uint32_t o3 = ((uint32_t)SD_sbox[s3 & 0xFFu] | ((uint32_t)SD_sbox[(s0 >> 8) & 0xFFu] << 8)
                 | ((uint32_t)SD_sbox[(s1 >> 16) & 0xFFu] << 16) | ((uint32_t)SD_sbox[s2 >> 24] << 24)) ^ sd_ld_u32_(rk10 + 12);
    sd_st_u32_(out + 0, o0); sd_st_u32_(out + 4, o1); sd_st_u32_(out + 8, o2); sd_st_u32_(out + 12, o3);
}

static inline void sd_decrypt_block_drk_(const uint32_t drk[44], const uint8_t in[16], uint8_t out[16]){
    uint32_t s0 = sd_ld_u32_(in +  0) ^ drk[0];
    uint32_t s1 = sd_ld_u32_(in +  4) ^ drk[1];
    uint32_t s2 = sd_ld_u32_(in +  8) ^ drk[2];
    uint32_t s3 = sd_ld_u32_(in + 12) ^ drk[3];
    for(int round=1;round<10;round++){
        const uint32_t* rkp = drk + round*4;
        uint32_t t0 = SD_Td0[s0 & 0xFFu] ^ sd_rotl32_(SD_Td0[(s3 >> 8) & 0xFFu], 8u)
                    ^ sd_rotl32_(SD_Td0[(s2 >> 16) & 0xFFu], 16u) ^ sd_rotl32_(SD_Td0[s1 >> 24], 24u) ^ rkp[0];
        uint32_t t1 = SD_Td0[s1 & 0xFFu] ^ sd_rotl32_(SD_Td0[(s0 >> 8) & 0xFFu], 8u)
                    ^ sd_rotl32_(SD_Td0[(s3 >> 16) & 0xFFu], 16u) ^ sd_rotl32_(SD_Td0[s2 >> 24], 24u) ^ rkp[1];
        uint32_t t2 = SD_Td0[s2 & 0xFFu] ^ sd_rotl32_(SD_Td0[(s1 >> 8) & 0xFFu], 8u)
                    ^ sd_rotl32_(SD_Td0[(s0 >> 16) & 0xFFu], 16u) ^ sd_rotl32_(SD_Td0[s3 >> 24], 24u) ^ rkp[2];
        uint32_t t3 = SD_Td0[s3 & 0xFFu] ^ sd_rotl32_(SD_Td0[(s2 >> 8) & 0xFFu], 8u)
                    ^ sd_rotl32_(SD_Td0[(s1 >> 16) & 0xFFu], 16u) ^ sd_rotl32_(SD_Td0[s0 >> 24], 24u) ^ rkp[3];
        s0=t0; s1=t1; s2=t2; s3=t3;
    }
    uint32_t o0 = ((uint32_t)SD_rsbox[s0 & 0xFFu] | ((uint32_t)SD_rsbox[(s3 >> 8) & 0xFFu] << 8)
                 | ((uint32_t)SD_rsbox[(s2 >> 16) & 0xFFu] << 16) | ((uint32_t)SD_rsbox[s1 >> 24] << 24)) ^ drk[40];
    uint32_t o1 = ((uint32_t)SD_rsbox[s1 & 0xFFu] | ((uint32_t)SD_rsbox[(s0 >> 8) & 0xFFu] << 8)
                 | ((uint32_t)SD_rsbox[(s3 >> 16) & 0xFFu] << 16) | ((uint32_t)SD_rsbox[s2 >> 24] << 24)) ^ drk[41];
    uint32_t o2 = ((uint32_t)SD_rsbox[s2 & 0xFFu] | ((uint32_t)SD_rsbox[(s1 >> 8) & 0xFFu] << 8)
                 | ((uint32_t)SD_rsbox[(s0 >> 16) & 0xFFu] << 16) | ((uint32_t)SD_rsbox[s3 >> 24] << 24)) ^ drk[42];
    uint32_t o3 = ((uint32_t)SD_rsbox[s3 & 0xFFu] | ((uint32_t)SD_rsbox[(s2 >> 8) & 0xFFu] << 8)
                 | ((uint32_t)SD_rsbox[(s1 >> 16) & 0xFFu] << 16) | ((uint32_t)SD_rsbox[s0 >> 24] << 24)) ^ drk[43];
    sd_st_u32_(out + 0, o0); sd_st_u32_(out + 4, o1); sd_st_u32_(out + 8, o2); sd_st_u32_(out + 12, o3);
}

static inline void sd_decrypt_block(const uint8_t rk[176], const uint8_t in[16], uint8_t out[16]){
    uint32_t drk[44];
    sd_inv_key_expand_(rk, drk);
    sd_decrypt_block_drk_(drk, in, out);
}

static inline void sd_cbc_decrypt_sw_(const uint32_t drk[44], const uint8_t iv[16],
                                      const uint8_t* in, uint8_t* out, size_t len){
    uint32_t p0 = sd_ld_u32_(iv + 0), p1 = sd_ld_u32_(iv + 4);
    uint32_t p2 = sd_ld_u32_(iv + 8), p3 = sd_ld_u32_(iv + 12);
    for(size_t o=0;o+16<=len;o+=16){
        uint32_t c0 = sd_ld_u32_(in + o + 0), c1 = sd_ld_u32_(in + o + 4);
        uint32_t c2 = sd_ld_u32_(in + o + 8), c3 = sd_ld_u32_(in + o + 12);
        uint8_t dec[16];
        sd_decrypt_block_drk_(drk, in + o, dec);
        sd_st_u32_(out + o +  0, sd_ld_u32_(dec +  0) ^ p0);
        sd_st_u32_(out + o +  4, sd_ld_u32_(dec +  4) ^ p1);
        sd_st_u32_(out + o +  8, sd_ld_u32_(dec +  8) ^ p2);
        sd_st_u32_(out + o + 12, sd_ld_u32_(dec + 12) ^ p3);
        p0=c0; p1=c1; p2=c2; p3=c3;
    }
}

#if SD_HAVE_STATIC_AESNI || SD_HAVE_DYN_AESNI
#  if SD_HAVE_STATIC_AESNI
#    define SD_AESNI_ATTR static inline
#  else
#    define SD_AESNI_ATTR static __attribute__((noinline, target("aes,sse4.1")))
#  endif

SD_AESNI_ATTR __m128i sd_aesni_key_step_(__m128i k, __m128i r){
    r = _mm_shuffle_epi32(r, 0xFF);
    k = _mm_xor_si128(k, _mm_slli_si128(k, 4));
    k = _mm_xor_si128(k, _mm_slli_si128(k, 4));
    k = _mm_xor_si128(k, _mm_slli_si128(k, 4));
    return _mm_xor_si128(k, r);
}

SD_AESNI_ATTR void sd_aesni_key_expand_enc_xmm_(__m128i key, __m128i ek[11]){
    ek[0]  = key;
    ek[1]  = sd_aesni_key_step_(ek[0], _mm_aeskeygenassist_si128(ek[0], 0x01));
    ek[2]  = sd_aesni_key_step_(ek[1], _mm_aeskeygenassist_si128(ek[1], 0x02));
    ek[3]  = sd_aesni_key_step_(ek[2], _mm_aeskeygenassist_si128(ek[2], 0x04));
    ek[4]  = sd_aesni_key_step_(ek[3], _mm_aeskeygenassist_si128(ek[3], 0x08));
    ek[5]  = sd_aesni_key_step_(ek[4], _mm_aeskeygenassist_si128(ek[4], 0x10));
    ek[6]  = sd_aesni_key_step_(ek[5], _mm_aeskeygenassist_si128(ek[5], 0x20));
    ek[7]  = sd_aesni_key_step_(ek[6], _mm_aeskeygenassist_si128(ek[6], 0x40));
    ek[8]  = sd_aesni_key_step_(ek[7], _mm_aeskeygenassist_si128(ek[7], 0x80));
    ek[9]  = sd_aesni_key_step_(ek[8], _mm_aeskeygenassist_si128(ek[8], 0x1b));
    ek[10] = sd_aesni_key_step_(ek[9], _mm_aeskeygenassist_si128(ek[9], 0x36));
}

SD_AESNI_ATTR void sd_aesni_key_expand_enc_(const uint8_t key[16], __m128i ek[11]){
    sd_aesni_key_expand_enc_xmm_(_mm_loadu_si128((const __m128i*)key), ek);
}

SD_AESNI_ATTR void sd_aesni_enc_to_dec_(const __m128i ek[11], __m128i dk[11]){
    dk[0] = ek[10];
    for(int r=1;r<10;r++) dk[r] = _mm_aesimc_si128(ek[10 - r]);
    dk[10] = ek[0];
}

SD_AESNI_ATTR __m128i sd_aesni_enc_block_(const __m128i ek[11], __m128i s){
    s = _mm_xor_si128(s, ek[0]);
    for(int r=1;r<10;r++) s = _mm_aesenc_si128(s, ek[r]);
    return _mm_aesenclast_si128(s, ek[10]);
}

SD_AESNI_ATTR __m128i sd_aesni_dec_block_(const __m128i dk[11], __m128i s){
    s = _mm_xor_si128(s, dk[0]);
    for(int r=1;r<10;r++) s = _mm_aesdec_si128(s, dk[r]);
    return _mm_aesdeclast_si128(s, dk[10]);
}

/* 8-way interleaved AES-NI CBC decrypt: hides Zen 2's 4-cycle aesdec latency. */
SD_AESNI_ATTR void sd_aesni_cbc_decrypt_dk_(const __m128i dk[11], __m128i prev,
                                            const uint8_t* in, uint8_t* out, size_t len){
    size_t o = 0;
    for(; o + 128 <= len; o += 128){
        __m128i c0 = _mm_loadu_si128((const __m128i*)(in + o +   0));
        __m128i c1 = _mm_loadu_si128((const __m128i*)(in + o +  16));
        __m128i c2 = _mm_loadu_si128((const __m128i*)(in + o +  32));
        __m128i c3 = _mm_loadu_si128((const __m128i*)(in + o +  48));
        __m128i c4 = _mm_loadu_si128((const __m128i*)(in + o +  64));
        __m128i c5 = _mm_loadu_si128((const __m128i*)(in + o +  80));
        __m128i c6 = _mm_loadu_si128((const __m128i*)(in + o +  96));
        __m128i c7 = _mm_loadu_si128((const __m128i*)(in + o + 112));
        __m128i s0 = _mm_xor_si128(c0, dk[0]), s1 = _mm_xor_si128(c1, dk[0]);
        __m128i s2 = _mm_xor_si128(c2, dk[0]), s3 = _mm_xor_si128(c3, dk[0]);
        __m128i s4 = _mm_xor_si128(c4, dk[0]), s5 = _mm_xor_si128(c5, dk[0]);
        __m128i s6 = _mm_xor_si128(c6, dk[0]), s7 = _mm_xor_si128(c7, dk[0]);
        for(int r=1;r<10;r++){
            __m128i k = dk[r];
            s0 = _mm_aesdec_si128(s0, k); s1 = _mm_aesdec_si128(s1, k);
            s2 = _mm_aesdec_si128(s2, k); s3 = _mm_aesdec_si128(s3, k);
            s4 = _mm_aesdec_si128(s4, k); s5 = _mm_aesdec_si128(s5, k);
            s6 = _mm_aesdec_si128(s6, k); s7 = _mm_aesdec_si128(s7, k);
        }
        __m128i k10 = dk[10];
        s0 = _mm_aesdeclast_si128(s0, k10); s1 = _mm_aesdeclast_si128(s1, k10);
        s2 = _mm_aesdeclast_si128(s2, k10); s3 = _mm_aesdeclast_si128(s3, k10);
        s4 = _mm_aesdeclast_si128(s4, k10); s5 = _mm_aesdeclast_si128(s5, k10);
        s6 = _mm_aesdeclast_si128(s6, k10); s7 = _mm_aesdeclast_si128(s7, k10);
        _mm_storeu_si128((__m128i*)(out + o +   0), _mm_xor_si128(s0, prev));
        _mm_storeu_si128((__m128i*)(out + o +  16), _mm_xor_si128(s1, c0));
        _mm_storeu_si128((__m128i*)(out + o +  32), _mm_xor_si128(s2, c1));
        _mm_storeu_si128((__m128i*)(out + o +  48), _mm_xor_si128(s3, c2));
        _mm_storeu_si128((__m128i*)(out + o +  64), _mm_xor_si128(s4, c3));
        _mm_storeu_si128((__m128i*)(out + o +  80), _mm_xor_si128(s5, c4));
        _mm_storeu_si128((__m128i*)(out + o +  96), _mm_xor_si128(s6, c5));
        _mm_storeu_si128((__m128i*)(out + o + 112), _mm_xor_si128(s7, c6));
        prev = c7;
    }
    for(; o + 16 <= len; o += 16){
        __m128i c = _mm_loadu_si128((const __m128i*)(in + o));
        __m128i p = _mm_xor_si128(sd_aesni_dec_block_(dk, c), prev);
        _mm_storeu_si128((__m128i*)(out + o), p);
        prev = c;
    }
}

SD_AESNI_ATTR void sd_aesni_cbc_decrypt_(const uint8_t key[16], const uint8_t iv[16],
                                         const uint8_t* in, uint8_t* out, size_t len){
    __m128i ek[11], dk[11];
    sd_aesni_key_expand_enc_(key, ek);
    sd_aesni_enc_to_dec_(ek, dk);
    sd_aesni_cbc_decrypt_dk_(dk, _mm_loadu_si128((const __m128i*)iv), in, out, len);
}

SD_AESNI_ATTR int sd_aesni_sdata_decrypt_body_(const uint8_t* d, size_t n, uint8_t* out,
                                               const uint8_t digest[16], const uint8_t dev_hash[16],
                                               const uint8_t crypt_key[16], const uint8_t edat_key0[16],
                                               uint32_t block_size, uint64_t file_size,
                                               uint64_t total_blocks, int meta_0x20, int enc_key){
    __m128i crypt_ek[11], edat_dk[11];
    sd_aesni_key_expand_enc_(crypt_key, crypt_ek);
    if(enc_key){
        __m128i edat_ek[11];
        sd_aesni_key_expand_enc_(edat_key0, edat_ek);
        sd_aesni_enc_to_dec_(edat_ek, edat_dk);
    }
    __m128i iv = _mm_loadu_si128((const __m128i*)digest);
    uint8_t b_key[16];
    memcpy(b_key, dev_hash, 12);
    size_t written = 0;
    for(uint64_t bn=0; bn<total_blocks; bn++){
        uint64_t off = meta_0x20 ? 0x100 + bn*(0x20 + (uint64_t)block_size) + 0x20
                                 : 0x100 + total_blocks*0x10 + bn*block_size;
        uint32_t length = block_size;
        if(bn==total_blocks-1 && (file_size % block_size)) length = (uint32_t)(file_size % block_size);
        uint32_t padlen = (length + 15u) & ~15u;
        if(padlen > n || off > n - padlen) return 0;
        b_key[12]=(uint8_t)(bn>>24); b_key[13]=(uint8_t)(bn>>16);
        b_key[14]=(uint8_t)(bn>>8);  b_key[15]=(uint8_t)bn;
        __m128i key_res = sd_aesni_enc_block_(crypt_ek, _mm_loadu_si128((const __m128i*)b_key));
        __m128i key_fin = enc_key ? sd_aesni_dec_block_(edat_dk, key_res) : key_res;
        __m128i blk_ek[11], blk_dk[11];
        sd_aesni_key_expand_enc_xmm_(key_fin, blk_ek);
        sd_aesni_enc_to_dec_(blk_ek, blk_dk);
        sd_aesni_cbc_decrypt_dk_(blk_dk, iv, d + off, out + written, padlen);
        written += length;
    }
    return 1;
}
#endif

#if SD_HAVE_DYN_AESNI
static inline int sd_cpu_has_aesni_(void){
    static int s_state = 0; /* 0 = unknown, 1 = yes, -1 = no */
    int st = __atomic_load_n(&s_state, __ATOMIC_RELAXED);
    if(__builtin_expect(st == 0, 0)){
        int ok = 0;
#if defined(_MSC_VER)
        int regs[4] = {0, 0, 0, 0};
        __cpuid(regs, 1);
        ok = (((unsigned int)regs[2] & (1u << 25)) != 0) && (((unsigned int)regs[2] & (1u << 19)) != 0); /* AES + SSE4.1 */
#else
        unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
        if(__get_cpuid(1, &eax, &ebx, &ecx, &edx))
            ok = ((ecx & (1u << 25)) != 0) && ((ecx & (1u << 19)) != 0); /* AES + SSE4.1 */
#endif
        st = ok ? 1 : -1;
        __atomic_store_n(&s_state, st, __ATOMIC_RELAXED);
    }
    return st > 0;
}
#endif

static inline void sd_cbc_decrypt(const uint8_t key[16], const uint8_t iv[16],
                                  const uint8_t* in, uint8_t* out, size_t len){
#if SD_HAVE_STATIC_AESNI
    sd_aesni_cbc_decrypt_(key, iv, in, out, len);
#elif SD_HAVE_DYN_AESNI
    if(__builtin_expect(sd_cpu_has_aesni_(), 1)){
        sd_aesni_cbc_decrypt_(key, iv, in, out, len);
        return;
    }
    uint8_t rk[176]; uint32_t drk[44];
    sd_key_expand(key, rk);
    sd_inv_key_expand_(rk, drk);
    sd_cbc_decrypt_sw_(drk, iv, in, out, len);
#else
    uint8_t rk[176]; uint32_t drk[44];
    sd_key_expand(key, rk);
    sd_inv_key_expand_(rk, drk);
    sd_cbc_decrypt_sw_(drk, iv, in, out, len);
#endif
}

/* Read a big-endian value. */
static inline uint32_t sd_be32(const uint8_t* p){ uint32_t v; memcpy(&v, p, 4); return SD_BSWAP32(v); }
static inline uint64_t sd_be64(const uint8_t* p){ uint64_t v; memcpy(&v, p, 8); return SD_BSWAP64(v); }

/* Decrypt an in-memory SDATA/EDAT (NPD) file. Returns malloc'd plaintext of
 * *out_size bytes, or NULL if not NPD / unsupported (EDAT needing a license).
 * Caller frees. */
static inline uint8_t* sdata_decrypt(const uint8_t* d, size_t n, size_t* out_size){
    static const uint8_t SDAT_KEY[16]  = {0x0D,0x65,0x5E,0xF8,0xE6,0x74,0xA9,0x8A,0xB8,0x50,0x5C,0xFA,0x7D,0x01,0x29,0x33};
    static const uint8_t EDAT_KEY_0[16]= {0xBE,0x95,0x9C,0xA8,0x30,0x8D,0xEF,0xA2,0xE5,0xE1,0x80,0xC6,0x37,0x12,0xA9,0xAE};
    if(n < 0x100 || d[0]!='N' || d[1]!='P' || d[2]!='D') return NULL;
    const uint8_t* digest   = d + 0x40;
    const uint8_t* dev_hash = d + 0x60;
    uint32_t flags     = sd_be32(d + 0x80);
    uint32_t block_size= sd_be32(d + 0x84);
    uint64_t file_size = sd_be64(d + 0x88);
    if(!(flags & 0x01000000u)) return NULL;   /* not SDATA (would need NPDRM license) */
    if(block_size == 0 || file_size == 0 || file_size > (uint64_t)n) return NULL;
    /* Compression is still unsupported; bail (caller keeps ciphertext). */
    if(flags & 0x01/*COMPRESSED*/) return NULL;
    /* EDAT_FLAG_0x20 changes only the block LAYOUT: instead of one 0x10-byte
     * metadata table before the data, a 0x20-byte metadata record precedes
     * every block. The crypto below is identical. Twisted Metal's
     * tmxconfig.sdat is flags=0x0100003C, i.e. SDATA with 0x20 set, and
     * bailing here meant cellFsSdataOpen handed the title a success with no
     * handle and its config document never loaded. */
    const int meta_0x20 = (flags & 0x20) != 0;
    const int enc_key = (flags & 0x08) != 0;   /* EDAT_ENCRYPTED_KEY_FLAG */
    uint8_t crypt_key[16];
    for(int i=0;i<16;i++) crypt_key[i]=dev_hash[i]^SDAT_KEY[i];
    uint64_t total_blocks = (file_size + block_size - 1) / block_size;
    uint8_t* out = (uint8_t*)malloc((size_t)file_size + 16);
    if(!out) return NULL;

#if SD_HAVE_STATIC_AESNI
    if(!sd_aesni_sdata_decrypt_body_(d, n, out, digest, dev_hash, crypt_key, EDAT_KEY_0,
                                     block_size, file_size, total_blocks, meta_0x20, enc_key)){
        free(out); return NULL;
    }
    *out_size = (size_t)file_size;
    return out;
#elif SD_HAVE_DYN_AESNI
    if(__builtin_expect(sd_cpu_has_aesni_(), 1)){
        if(!sd_aesni_sdata_decrypt_body_(d, n, out, digest, dev_hash, crypt_key, EDAT_KEY_0,
                                         block_size, file_size, total_blocks, meta_0x20, enc_key)){
            free(out); return NULL;
        }
        *out_size = (size_t)file_size;
        return out;
    }
#endif
    {
        uint8_t crypt_rk[176];
        sd_key_expand(crypt_key, crypt_rk);
        uint32_t edat_drk[44];
        if(enc_key){
            uint8_t edat_rk[176];
            sd_key_expand(EDAT_KEY_0, edat_rk);
            sd_inv_key_expand_(edat_rk, edat_drk);
        }
        uint8_t b_key[16];
        memcpy(b_key, dev_hash, 12);
        size_t written = 0;
        for(uint64_t bn=0; bn<total_blocks; bn++){
            uint64_t off = meta_0x20 ? 0x100 + bn*(0x20 + (uint64_t)block_size) + 0x20
                                     : 0x100 + total_blocks*0x10 + bn*block_size;
            uint32_t length = block_size;
            if(bn==total_blocks-1 && (file_size % block_size)) length = (uint32_t)(file_size % block_size);
            uint32_t padlen = (length + 15u) & ~15u;
            if(padlen > n || off > n - padlen){ free(out); return NULL; }
            b_key[12]=(uint8_t)(bn>>24); b_key[13]=(uint8_t)(bn>>16); b_key[14]=(uint8_t)(bn>>8); b_key[15]=(uint8_t)bn;
            uint8_t key_result[16]; sd_encrypt_block(crypt_rk, b_key, key_result);
            uint8_t key_final[16];
            if(enc_key) sd_decrypt_block_drk_(edat_drk, key_result, key_final);
            else        memcpy(key_final, key_result, 16);
            uint8_t blk_rk[176]; uint32_t blk_drk[44];
            sd_key_expand(key_final, blk_rk);
            sd_inv_key_expand_(blk_rk, blk_drk);
            sd_cbc_decrypt_sw_(blk_drk, digest, d + off, out + written, padlen);
            written += length;
        }
    }
    *out_size = (size_t)file_size;
    return out;
}

#endif /* SDATA_DECRYPT_H */
