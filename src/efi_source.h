/* SPDX-License-Identifier: Apache-2.0
 * The model drive as firmware presents it: an NVMe namespace, or a GPT
 * partition on one, with 512-byte sectors, whose sector 0 starts the raw image
 * written by tools/model.py. There is no map, name or serial number to
 * configure.
 *
 * Read-only by construction: only ReadBlocks or ReadBlocksEx. Never Reset,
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
enum { MW_SOURCE_CHUNK=512u<<10, MW_SOURCE_WINDOW=2*MW_SOURCE_CHUNK };
/* UEFI Block I/O 2, EDK II stable202508 Protocol/BlockIo2.h. */
typedef struct { void *event; volatile U status; } MwReadToken;
typedef struct MwBlock2 MwBlock2;
struct MwBlock2 {
    MwEfiMedia *media;
    void *reset;
    U (MW_EFI *read)(MwBlock2 *,uint32_t,U,MwReadToken *,U,void *);
    void *write,*flush;
};
enum { MW_SMALL, MW_WIDE, MW_QUEUE, MW_DIRECT, MW_DIRECT_QUEUE, MW_MODES };
/* Bind results. A firmware failure is in error. */
enum { MW_SOURCE_OK, MW_SOURCE_NONE, MW_SOURCE_AMBIGUOUS, MW_SOURCE_FIRMWARE };
typedef struct {
    MwEfiBlock *block;
    uint8_t *window;   /* page aligned below 4 GiB; 128 KiB minimum, MW_SOURCE_WINDOW to tune */
    U bytes;           /* image length rounded up to whole sectors */
    U last_block;
    U error;           /* first refusal or firmware status. Latched: no retry */
    U calls,sectors;
    uint32_t media_id;
    Services *bs;
    MwBlock2 *io2;
    MwReadToken token[2];
    unsigned mode;
    U ticks[MW_MODES]; /* 16 MiB of setup samples each, zero if unavailable */
} MwSource;
/* Reads sector 0 of each eligible medium once. Exactly one must carry the
 * GGUF magic, version 3 and this tensor count, with the same media identity
 * and size before and after the read. Any failure leaves the source unbound. */
int mw_source_bind(MwSource *,Services *,uint8_t *window,U image_bytes,U tensors);
/* Sample the same shared-weight bytes into one empty slot before load. */
int mw_source_choose(MwSource *,U offset,void *slot,U room);
U mw_source_close(MwSource *);
/* MwRead. Synchronous to the caller. Partial sectors always go through
 * private low memory. Every submitted transfer is joined before return. */
int MW_ABI mw_source_read(void *source,U offset,void *dst,U bytes);
#endif
