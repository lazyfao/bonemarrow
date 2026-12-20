/* SPDX-License-Identifier: Apache-2.0
 * The model drive as firmware presents it: an NVMe namespace, or a GPT
 * partition on one, with 512-byte sectors, whose sector 0 starts the raw image
 * written by tools/model.py. There is no map, name or serial number to
 * configure.
 *
 * Read-only by construction: only ReadBlocks is ever called. Never Reset,
 * WriteBlocks or FlushBlocks, and no controller command of our own. Media of
 * any other kind, other sector size or too small for the image are skipped
 * by their firmware description alone: none of their sectors is read.
 * The header test only selects a drive. It proves nothing about the weights;
 * the stream provider verifies every byte it lends.
 */
#ifndef MW_EFI_SOURCE_H
#define MW_EFI_SOURCE_H
#include "efi_firmware.h"
#include "text_owner.h"
enum { MW_SOURCE_WINDOW=128u<<10 };
/* Bind results. A firmware failure is in error. */
enum { MW_SOURCE_OK, MW_SOURCE_NONE, MW_SOURCE_AMBIGUOUS, MW_SOURCE_FIRMWARE };
typedef struct {
    MwEfiBlock *block;
    uint8_t *window;   /* caller's page-aligned MW_SOURCE_WINDOW bytes below 4 GiB */
    U bytes;           /* image length rounded up to whole sectors */
    U last_block;
    U error;           /* first refusal or firmware status. Latched: no retry */
    U calls,sectors;
    uint32_t media_id;
} MwSource;
/* Reads sector 0 of each eligible medium once. Exactly one must carry the
 * GGUF magic, version 3 and this tensor count, with the same media identity
 * and size before and after the read. Any failure leaves the source unbound. */
int mw_source_bind(MwSource *,Services *,uint8_t *window,U image_bytes,U tensors);
/* MwRead. Any byte range of the image, staged through the window in whole
 * sectors. The medium must be unchanged before and after every transfer. */
int MW_ABI mw_source_read(void *source,U offset,void *dst,U bytes);
#endif
