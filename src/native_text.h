/* SPDX-License-Identifier: Apache-2.0
 * Typed disposable post-EBS model handoff. All owned memory is allocated
 * before exit. No EFI table/protocol/allocator pointer crosses this boundary.
 */
#ifndef MW_NATIVE_TEXT_H
#define MW_NATIVE_TEXT_H
#include "nvme_transport.h"
#include "native_text_io.h"
#include "smp_probe.h"
#include "tokenizer.h"

#include "stream_read.h"
#include "local_chat.h"
typedef struct {
    MwEbsPayload lifetime;
    MwNvme controller;
    MwNvmeTransport transport;
    MwNvmePmClock clock;
    MwText owner;
    /* image is the fixed arena, part[] the cache allocations. The controller
     * stays open; the loaded_* counters are its state when the fixed arena
     * was verified. */
    MwStreamRead io;
    MwChatLog log;
    uint8_t *image;
    uint64_t image_bytes,image_pages;
    uint8_t *part[MW_STREAM_PARTS];
    uint64_t loaded_requests,loaded_commands,loaded_dma,loaded_published;
    uint8_t *arena,*workspace;
    uint64_t arena_bytes,workspace_bytes,workspace_pages;
    uint64_t scopes;
    uint32_t sink_error;
    MwTokenizer live_codec;
    MwTokenWork live_input;
    uint32_t reserved; /* Preserve the handoff layout. */
    MwSmpPayload workers[MW_MAX_HELPERS];
#define MW_TEAM(p) ((p)->workers)
} MwNativeTextPayload;
uint64_t MW_EBS_ABI mw_native_text_workspace_bytes(void);
uint64_t MW_EBS_ABI mw_native_text_image_bytes(void);
/* Pages of cache allocation i; 0 from the first part the cache does not need. */
uint64_t MW_EBS_ABI mw_native_text_part_pages(unsigned);
void MW_EBS_ABI mw_native_text_enter(MwNativeTextPayload *) MW_EBS_NORETURN;
#endif
