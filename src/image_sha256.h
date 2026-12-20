/* SPDX-License-Identifier: Apache-2.0
 * Original integer-only complete-image SHA-256. The caller provides accessible
 * source bytes and a writable32-byte digest outside the image/workspace. No
 * allocation, firmware, SIMD, controller or mutable global state is used.
 */
#ifndef MW_IMAGE_SHA256_H
#define MW_IMAGE_SHA256_H
#include <stdint.h>
#define MW_SHA_ABI __attribute__((sysv_abi))
int MW_SHA_ABI mw_image_sha256(const void *,uint64_t,uint8_t digest[32]);
#if defined(MW_ONE_FORWARD) || defined(MW_EFI_STREAM)
/* Feed a complete image in order. Intermediate slices must end on a SHA
 * block boundary. Zero-initialize state and finalize exactly once. */
typedef struct {uint32_t h[8];uint64_t bytes;} MwImageHash;
int MW_SHA_ABI mw_image_slice(MwImageHash *,const void *,uint64_t,uint8_t *final_digest);
#endif
#endif
