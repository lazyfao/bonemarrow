/* SPDX-License-Identifier: Apache-2.0
 * Original bounded NVMe1.4 NVM reader; no firmware or PCI enumeration API.
 * The caller owns an identity-addressed, writable WB contiguous arena and an
 * effective-UC BAR; the named coherent PCI/DMA/clock profile is its obligation.
 * Ops and all buffers remain valid/disjoint for the entire controller lifetime.
 */
#ifndef MW_NVME_CORE_H
#define MW_NVME_CORE_H
#include <stdint.h>
#include <stddef.h>
#define MW_NVM_ABI __attribute__((sysv_abi))
#define MW_NVM_PAGE 4096u
#define MW_NVM_BOUNCE_BYTES (128u*1024u)
/* Both queue pairs keep one compile-time ring size. Only direct I/O may
 * have multiple outstanding commands. Each ring still fits its own page. */
#define MW_NVM_DEPTH 4u
#ifdef MW_STREAM_BATCH3
#define MW_NVM_WAVE 3u
#endif
#ifdef MW_NVM_WAVE
#if !defined(MW_STREAM_DIRECT_SLOTS) || !defined(MW_STREAM_WIDE_SLOTS)
#error "batched commands require wide direct slots"
#endif
/* The first PRP list has a dedicated page. The rest borrow idle bounce
 * pages while direct reads own the queue; CPU staging is never used. */
_Static_assert(MW_NVM_WAVE < MW_NVM_DEPTH && MW_NVM_DEPTH*64u <= MW_NVM_PAGE,"ring capacity");
_Static_assert((MW_NVM_WAVE-1u)*MW_NVM_PAGE <= MW_NVM_BOUNCE_BYTES,"PRP capacity");
#endif
#define MW_NVM_MAX_READ (4u*1024u*1024u+3u)
#define MW_NVM_STAGE_BYTES (4u*1024u*1024u+4096u)
#define MW_NVM_ARENA_BYTES (6u*MW_NVM_PAGE+MW_NVM_BOUNCE_BYTES+MW_NVM_STAGE_BYTES)
enum { MW_NVM_ARGUMENT=-1,MW_NVM_PROFILE=-2,MW_NVM_FATAL=-3,
       MW_NVM_TIMEOUT=-4,MW_NVM_COMPLETION=-5,MW_NVM_STATE=-6,
       MW_NVM_RANGE=-7 };
typedef struct {
    void *context;
    uint32_t (MW_NVM_ABI *read32)(void*,uint32_t);
    void (MW_NVM_ABI *write32)(void*,uint32_t,uint32_t);
    uint64_t (MW_NVM_ABI *ticks)(void*);
    void (MW_NVM_ABI *order)(void*); /* DMA publish/acquire + compiler ordering */
    /* Disable MSI and MSI-X; set PCI Command.INTx Disable; verify readback.
     * An enabled-but-masked MSI-X mode is NOT this postcondition: the core
     * subsequently uses INTMS. No interrupt source is relied on for polling. */
    int (MW_NVM_ABI *quiet_pci)(void*);
    uint64_t ticks_per_ms;
    uint32_t bar_bytes;
} MwNvmeOps;
typedef struct {
    uint32_t result,reserved;
    uint16_t sq_head,sq_id,cid,status;
} MwNvmeCompletion;
_Static_assert(sizeof(MwNvmeCompletion)==16 && offsetof(MwNvmeCompletion,status)==14,"NVMe CQ wire shape");
typedef struct {
    uint32_t *sq;
    volatile MwNvmeCompletion *cq;
    uint16_t tail,head,next_cid;
    uint8_t phase;
    uint64_t submitted,completed;
} MwNvmeQueue;
typedef struct {
    MwNvmeOps ops;
    uint8_t *arena,*identify,*prps,*bounce,*stage;
    MwNvmeQueue queues[2];
    uint64_t logical_bytes,namespace_blocks,namespace_bytes,cap,reset_ticks,command_ticks;
    uint64_t read_requests,read_commands,dma_bytes,published_bytes;
    uint32_t version,doorbell_step,max_transfer,mdts,allocated_queues; /* max_transfer bounds bounce reads */
    uint16_t last_status,last_cid,last_sq;
    uint8_t initialized,failed,outstanding,dma_pinned; /* outstanding: unconsumed command count */
} MwNvme;
_Static_assert(sizeof(void*)==8 && sizeof(size_t)==8,"AMD64 controller owner");
/* The existing non-I/O read admission, shared with an immutable read-through
 * provider. A hit is not a fresh device-health observation. Keep refusal order
 * identical to a native read; no counter, device, failure latch or buffer effect.
 * As for the native entry, c and its published arena describe a valid owner. */
static inline int mw_nvme_read_admit(const MwNvme *c,uint64_t off,const void *dst,uint64_t bytes){
    uint64_t d=(uint64_t)(uintptr_t)dst;
    if(!c||!dst||!bytes||bytes>MW_NVM_MAX_READ||off>c->logical_bytes||bytes>c->logical_bytes-off||
       bytes>UINT64_MAX-d)return MW_NVM_RANGE;
    if(!c->initialized||c->failed||c->outstanding)return MW_NVM_STATE;
    uint64_t a=(uint64_t)(uintptr_t)c->arena;
    if(d<a+MW_NVM_ARENA_BYTES&&d+bytes>a)return MW_NVM_ARGUMENT;
    return 0;
}
/* Initially zero-initialized c, or the same owner after successful quiescence;
 * validated caller profile and page-aligned arena.
 * Argument refusal is before effects. Once reset/enable has begun, an error
 * retains state/arena ownership. Do not release or reuse it until quiesce==0.
 * Only Identify, SetFeatures(queue count), CreateCQ/CreateSQ and NVM Read are
 * submitted; no medium-write/format/firmware/namespace-management opcode.
 */
int MW_NVM_ABI mw_nvme_open(MwNvme*,const MwNvmeOps*,void*,uint64_t,uint64_t);
/* Admitted read errors poison the owner. The destination is unchanged unless
 * ALL chunks complete: DMA goes only to bounce, then private staging; one final
 * CPU copy publishes success. No command is retried. Off/length refusals issue
 * no command and do not poison. Destination may not overlap any arena byte.
 */
int MW_NVM_ABI mw_nvme_read(MwNvme*,uint64_t,void*,uint64_t);
#ifdef MW_STREAM_DIRECT_SLOTS
/* Only direct regions can exceed the bounce-buffer cap. mw_nvme_open
 * requires MPSMIN=0. MDTS=0 means no advertised maximum. Even at 512 KiB
 * a page-aligned transfer uses just 127 entries in the single PRP list. */
static inline uint32_t mw_nvme_slot_limit(const MwNvme *c){
#ifdef MW_STREAM_WIDE_SLOTS
    if(!c->mdts||c->mdts>=7)return 512u*1024u;
    if(c->mdts==6)return 256u*1024u;
#endif
    return c->max_transfer;
}
/* One private page-aligned region per expert role. bytes is a logical length
 * in 1..MW_NVM_MAX_READ. The caller owns a writable WB identity mapping,
 * withholds the slot until all roles pass integrity checks, and keeps the
 * region owned and inaccessible after failure until quiesce observes RDY0.
 * Success places the logical bytes at region + (off mod 512). Prefix and
 * suffix sector padding may be overwritten, even on an admitted failure.
 * MW_STREAM_WIDE_SLOTS permits 512 KiB commands here only, subject to MDTS.
 * MW_STREAM_BATCH3/5 may submit three/five chunks of this same region at once.
 * Success still means the entire plane is ready. No early return on success. */
static inline uint64_t mw_nvme_slot_bytes(uint64_t bytes){
    return (bytes+511u+MW_NVM_PAGE-1u)&~(uint64_t)(MW_NVM_PAGE-1u);
}
int MW_NVM_ABI mw_nvme_read_slot(MwNvme*,uint64_t,void*,uint64_t,uint64_t);
#endif
/* Valid even after a failed command. Only observed RDY0 clears dma_pinned;
 * timeout/fatal/unknown completion never releases DMA buffers. */
int MW_NVM_ABI mw_nvme_quiesce(MwNvme*);
#endif
