/* SPDX-License-Identifier: Apache-2.0
 * One concrete MwRead adapter for the checked native NVMe owner. The caller
 * registers its ENTIRE valid model workspace, disjoint from the controller
 * arena, after qualifying both ranges. This is not arbitrary pointer auth.
 */
#ifndef MW_NATIVE_TEXT_IO_H
#define MW_NATIVE_TEXT_IO_H
#include "nvme_core.h"
#include "text_owner.h"
typedef struct { uint64_t offset,bytes; } MwRetainedSpan;
typedef struct { uint64_t offset,bytes,at; } MwRetainedRead;
typedef struct {
    /* Positively eligible immutable source spans, sorted and non-overlapping.
     * Embedding/expert spans are absent. All arrays and buffers are valid for
     * this single immutable source/controller lifetime, not pointer-auth data. */
    const MwRetainedSpan *spans;
    uint64_t span_count;
    uint8_t *arena;
    uint64_t arena_bytes,capacity;
    MwRetainedRead *entries;
    uint64_t entry_capacity;
} MwRetentionConfig;
typedef struct {
    MwRetentionConfig config;
    const MwNvme *controller;
    uint64_t source_bytes,used,count,hits,hit_bytes;
} MwNativeTextRetain;
typedef struct {
    MwNvme *controller;
    uint8_t *workspace;
    uint64_t workspace_bytes, calls, bytes;
    int first_error;
    uint32_t in_scope;
    MwNativeTextRetain *retained; /* NULL preserves the direct native path */
} MwNativeTextRead;
/* No I/O. Bind fresh zero-counter retention to an already initialized healthy
 * owner and its registered workspace. Configuration/arena/table/spans are valid
 * accessible objects; arena/table/workspace/controller arena are disjoint.
 * Refusal publishes nothing and clears no model/provider/controller error.
 * Reopening/rebinding a controller/source or changing the registered workspace
 * requires a fresh bind; maintain disjointness and immutable configuration for
 * the entire lifetime. Model clear alone keeps retained inputs. capacity may be zero
 * while the same full arena/table allocation remains registered for a control. */
int MW_ABI mw_native_text_retain_bind(MwNativeTextRead *,MwNativeTextRetain *,const MwRetentionConfig *);
/* Exact success only. No I/O inside a pure scope or after a prior callback
 * error. Native read errors retain their first typed status; the model owner
 * independently maps callback failure to its poisoned MW_TEXT_READ state.
 * A model clear does not clear this provider error or recover the controller.
 * With retention: a hit still runs native non-I/O admission, gives no new
 * device-health evidence, and copies bytes rather than lending owner pointers.
 * Successful misses commit entries last; insufficient space/table bypasses.
 * calls/bytes count successful logical callbacks. Native admitted attempts,
 * commands and published bytes remain the controller's separate counters.
 */
int MW_ABI mw_native_text_read(void *, uint64_t, void *, uint64_t);
#endif
