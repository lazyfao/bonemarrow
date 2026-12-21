/* SPDX-License-Identifier: Apache-2.0
 * Stream8 provider: fixed roles resident or staged on firmware, routed experts read on demand.
 *
 * The caller owns one fixed arena and the expert cache. The cache is equal
 * slots spread over up to MW_STREAM_PARTS separate allocations of part_slots
 * slots each, the last one possibly shorter, so no single range has to hold
 * all of it. A slot holds gate, up and down of one (layer, expert). A miss reads
 * the three matrices into the least recently used slot and checks their
 * digest before any byte is lent. Direct slots give each role a private
 * page-aligned DMA region, including room for sector padding.
 * A hit is not hashed again. There is no preload and no second copy.
 *
 * Every refusal after bind latches first_error. Nothing is retried, and no
 * later call succeeds. A failed miss leaves its slot unmapped and the cache
 * remains owned through controller quiescence. Model clear keeps the cache
 * and the first error.
 *
 * A lent expert pointer is valid until the next miss. The owner's row hooks
 * are synchronous. The caller checks idle helpers on entry. Hash work drains before returning.
 */
#ifndef MW_STREAM_READ_H
#define MW_STREAM_READ_H
#include "nvme_core.h"
#include "text_owner.h"
#ifdef MW_EFI_STREAM
#if defined(MW_STREAM_DIRECT_SLOTS) || defined(MW_STREAM_PARALLEL_HASH) || !defined(MW_STREAM_SHA7)
#error "returning firmware owns its read schedule and uses the seven-segment expert digest"
#endif
/* The returning image supplies its own exact-read backend. Its low transfer
 * window is private. fetch never runs inside a pure scope. The expert digest
 * is the same seven-segment one the helpers share in a virtual machine.
 * hash is optional: write every item's SHA-256 on as many CPUs as the caller
 * has and return 0 only when all are written. Without it one CPU does them. */
typedef struct { const uint8_t *data; uint64_t bytes; uint8_t *digest; } MwStreamHash;
typedef struct {
    uint64_t logical_bytes;
    void *window,*ctx;
    MwRead fetch;
    int (MW_ABI *hash)(void *ctx,const MwStreamHash *,uint64_t count);
    uint64_t window_bytes;
} MwStreamSource;
#else
typedef MwNvme MwStreamSource;
#endif
#if defined(MW_STREAM_PARALLEL_HASH) && (!defined(MW_STREAM8) || !defined(MW_STREAM_DIRECT_SLOTS))
#error "parallel hashing requires Stream8 direct slots"
#endif
#if defined(MW_STREAM_SHA7) && !defined(MW_STREAM_PARALLEL_HASH) && !defined(MW_EFI_STREAM)
#error "seven-way hashing requires parallel hashing"
#endif
#ifdef MW_FLASH_NEXT
#define MW_STREAM_MAX_SPANS 2048u
#define MW_STREAM_MAX_EXPERTS 512u
#else
#define MW_STREAM_MAX_SPANS 1024u
#define MW_STREAM_MAX_EXPERTS 256u
#endif
#define MW_STREAM_MAX_KEYS (MW_TEXT_MAX_LAYERS*MW_STREAM_MAX_EXPERTS)
_Static_assert(MW_STREAM_MAX_KEYS<0xffffu,"16-bit cache keys and slots");
#ifdef MW_EFI_STREAM
/* As many separate allocations as a fragmented memory map is worth following. */
#define MW_STREAM_MAX_CHUNKS 8192u
#define MW_STREAM_PARTS 640u
#define MW_STREAM_EXTENTS 64u
#elif defined(MW_STREAM122)
#define MW_STREAM_PARTS 25u
#else
#define MW_STREAM_PARTS 8u
#endif
enum { MW_STREAM_RANGE=-21, MW_STREAM_STATE=-22, MW_STREAM_OVERFLOW=-23, MW_STREAM_INTEGRITY=-24 };
typedef struct { uint64_t offset,bytes; } MwStreamSpan;
typedef struct {
    const MwTextModel *model;      /* expert geometry: three roles per layer */
    const MwStreamSpan *spans;     /* fixed roles, sorted by file offset */
    uint64_t span_count;
    const uint8_t *fixed_sha;      /* [32] chain digest of all spans */
    const uint8_t *expert_sha;     /* [layers*experts][32] chain of gate, up, down */
    uint8_t *window;               /* 64-byte aligned fixed arena */
    uint64_t fixed_bytes,slot_bytes,slots;
    /* Slot s is slot s%part_slots of part[s/part_slots]. Each part is
     * page-aligned in direct builds, 64-byte aligned otherwise. Parts the
     * cache does not need are NULL. */
    uint64_t part_slots;
    uint8_t *part[MW_STREAM_PARTS];
#ifdef MW_EFI_STREAM
    /* Memory as the machine has it. window, fixed_bytes and part_slots are
     * unused and zero. Cache part i holds part_count[i] slots, the used parts
     * first, slots being their sum. The `pinned` smallest fixed spans stay in
     * the extents, placed by mw_stream_pack. The larger ones are streamed:
     * the verified load keeps a digest of each MW_STREAM_CHUNK of them, and a
     * later use reads just the chunks it touches into the stage and checks
     * them. The stage is two halves, so the two most recent requests stay
     * lent. A request of a streamed span is at most MW_STREAM_LEND bytes.
     * Extents and the stage are 64-byte aligned. */
    uint64_t part_count[MW_STREAM_PARTS];
    struct { uint8_t *at; uint64_t bytes; } extent[MW_STREAM_EXTENTS];
    uint64_t pinned;
    uint8_t *stage;                /* MW_STREAM_STAGE_BYTES */
#ifdef MW_FLASH_NEXT
    /* A table too large to load or keep: outside the spans and their chain.
     * Each use reads the MW_STREAM_BLOCKs it touches into the stage like a
     * streamed span and matches them against table_sha, which is linked into
     * the image. A request is at most MW_STREAM_BLOCK bytes. bytes 0: none. */
    MwStreamSpan table;
    const uint8_t *table_sha;      /* [ceil(table.bytes/MW_STREAM_BLOCK)][32] */
#endif
#endif
} MwStreamConfig;
typedef struct {
    const uint8_t *image;          /* the fixed arena, as the helpers map it */
    uint64_t source_bytes;         /* fixed arena bytes, not the file length */
    uint8_t *workspace;
    uint64_t workspace_bytes,calls,bytes;
    int first_error;
    uint32_t in_scope,ready;
    uint64_t borrowed,borrowed_bytes;
    MwStreamSource *controller;
    MwStreamConfig config;
    /* misses: expert loads, three native reads each. hits: gate requests
     * served from a slot. Both are cumulative and survive a model clear. */
    uint64_t loaded_bytes,hits,misses,evictions,read_bytes,used,tick;
    uint64_t turn_read_ticks; /* BSP: expert and staged weight reads; UINT64_MAX = clock fault */
    uint8_t digest[32];            /* observed fixed chain digest */
    uint64_t at[MW_STREAM_MAX_SPANS],stamp[MW_STREAM_MAX_KEYS];
    uint16_t slot_of[MW_STREAM_MAX_KEYS],key_of[MW_STREAM_MAX_KEYS];
#ifdef MW_EFI_STREAM
    /* at[] is the address of a pinned span.
     * staged[h] names what half h of the stage holds: span+1, first chunk,
     * chunks. staged_bytes counts every streamed byte read after the load. */
    uint64_t staged_bytes;
    uint32_t staged[2][3],staged_last,chunks;
    uint32_t chunk_at[MW_STREAM_MAX_SPANS]; /* 0 pinned, else first chunk + 1 */
    uint16_t order[MW_STREAM_MAX_SPANS];
    uint8_t span_sha[MW_STREAM_MAX_SPANS][32];
    uint8_t chunk_sha[MW_STREAM_MAX_CHUNKS][32];
    MwStreamHash item[MW_STREAM_MAX_SPANS];
#endif
} MwStreamRead;
#ifdef MW_EFI_STREAM
#define MW_STREAM_CHUNK (UINT64_C(1)<<20)
#define MW_STREAM_BLOCK (UINT64_C(128)<<10) /* = BLOCK in tools/next_storage.py */
#define MW_STREAM_LEND MW_TEXT_PACKED_MAX
/* Any MW_STREAM_LEND bytes touch at most LEND/CHUNK+1 chunks. */
#define MW_STREAM_STAGE_HALF (MW_STREAM_LEND+MW_STREAM_CHUNK+64u)
#define MW_STREAM_STAGE_BYTES (2*MW_STREAM_STAGE_HALF)
/* Span indices by size, smallest first, ties in file order. */
void MW_ABI mw_stream_order(const MwStreamSpan *,uint64_t count,uint16_t *order);
/* Bytes a span of this size takes wherever it is placed. */
#define MW_STREAM_SPAN_ROOM(bytes) (((uint64_t)(bytes)+127u)&~UINT64_C(63))
/* Place the `pinned` smallest spans, the largest of them first, each into the
 * first extent with room. used[i] is what extent i then holds. With at, at[s]
 * becomes the offset of pinned span s in its extent plus base of that extent.
 * Nonzero, outputs undefined, when one does not fit. Pure: bind repeats it. */
int MW_ABI mw_stream_pack(const MwStreamSpan *,const uint16_t *order,uint64_t pinned,
                          const uint64_t *room,unsigned extents,uint64_t *used,
                          const uint64_t *base,uint64_t *at);
#endif
#if defined(MW_STREAM_SHA7) && !defined(MW_EFI_STREAM)
/* BSP only, docs/STREAM122_SHA7.md. Seven helpers hash plane k of the next
 * miss as segments [n*j/7, n*(j+1)/7). Join every submitted plane, in lane
 * order, before the next submit or return, even after a failed read. */
void MW_ABI mw_stream_hash7_submit(MwStreamRead *,unsigned k,const void *,uint64_t);
int MW_ABI mw_stream_hash7_join(MwStreamRead *,unsigned k,uint8_t digest[7][32]);
#elif defined(MW_STREAM_PARALLEL_HASH)
/* BSP only. Submit gate/up or hash down locally. Drain even on a failed read. */
int MW_ABI mw_stream_hash_plane(MwStreamRead *,unsigned,const void *,uint64_t,uint8_t down[32]);
int MW_ABI mw_stream_hash_join(MwStreamRead *,unsigned,uint8_t digest[][32]);
#endif
/* No I/O. r is zeroed. The controller is open and healthy. Fixed arena, every
 * cache part, workspace, controller arena and r are valid, disjoint and stay
 * put. Refusal has no effect. */
int MW_ABI mw_stream_bind(MwStreamRead *,MwStreamSource *,const MwStreamConfig *,void *work,uint64_t work_bytes);
/* Read and verify every fixed span, once. ready only on complete success. */
int MW_ABI mw_stream_load(MwStreamRead *);
/* MwRead: copy into the registered workspace. */
int MW_ABI mw_stream_read(void *,uint64_t,void *,uint64_t);
/* Borrow: NULL is a latched failure, never a copy fallback. */
const void *MW_ABI mw_stream_span(void *,uint64_t,uint64_t);
#endif
