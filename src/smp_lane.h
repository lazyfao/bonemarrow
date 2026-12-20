/* SPDX-License-Identifier: Apache-2.0 */
#ifndef MW_SMP_LANE_H
#define MW_SMP_LANE_H
#include "gguf_math.h"
#include "text_owner.h"
/* One immutable job from RUN until DONE. The BSP alone publishes a job;
 * the AP only writes its disjoint output rows and completion. No queue or reuse
 * after STOP. Phase 5 is published by the existing assembly park entry. */
enum { MW_IDLE=1, MW_RUN=2, MW_DONE=3, MW_STOP=4, MW_PARKED=5, MW_FAULT=6 };
#ifdef MW_STREAM_PARALLEL_HASH
enum { MW_HASH_RUN=7, MW_HASH_BUSY=8, MW_HASH_DONE=9 };
#endif
#ifdef MW_STREAM8
#include "stream_read.h"
#define MW_LANE_PARTS MW_STREAM_PARTS
#endif
typedef struct MwLane {
    struct mw_gguf_matrix matrix;
    struct mw_gguf_matrix up;
    float *eu; /* NULL for ordinary rows; set before every release */
    const float *x;
    float *out;
    uint64_t split, issued, completed;
    uint64_t count;
    struct MwLane *next; /* immutable chain of up to seven private mailboxes */
    int status;
    volatile uint32_t *phase;
    uintptr_t base;
    uint64_t bytes;
    /* Only the packed matrix is allowed here, never x, output or scratch. */
    uintptr_t model;
    uint64_t model_bytes;
#ifdef MW_STREAM8
    /* Stream8: model is the fixed arena; these are the cache allocations.
     * A packed matrix lies wholly inside one range, never across two. */
    struct { uintptr_t at; uint64_t bytes; } part[MW_LANE_PARTS];
#ifdef MW_STREAM_PARALLEL_HASH
    /* Separate sequence, same phase word. No row descriptor or count changes. */
    const void *hash_data;
    uint64_t hash_bytes,hash_issued,hash_completed;
    uint8_t digest[32];
#endif
#endif
    MwScope scope;
    void *ctx;
} MwLane;
/* The waiting implementation uses the platform timer. Uncertain ownership
 * does not return to the owner, not even to report an arithmetic error. */
int MW_ABI mw_lane_wait(void *,unsigned);
extern const uint32_t mw_row_integer;
int MW_ABI mw_lane_control_ready(void *);
void MW_ABI mw_lane_quarantine(void) __attribute__((noreturn));
int MW_ABI mw_lane_rows(void *,const struct mw_gguf_matrix *,const float *,float *,float *);
extern const uint32_t mw_row_group;
int MW_ABI mw_lane_group(void *,const struct mw_gguf_matrix *,const struct mw_gguf_matrix *,
                         const float *,float *,float *,float *);
int MW_ABI mw_lane_poll(MwLane *,uint64_t *,float *,MwScope,void *);
void MW_ABI mw_lane_stop(MwLane *);
#endif
