/* SPDX-License-Identifier: Apache-2.0
 * Bounded verification consumer, not another inference engine or tokenizer.
 * MwText owns all model arithmetic/state; callbacks observe before overwrite.
 */
#ifndef MW_TEXT_CYCLE_PROBE_H
#define MW_TEXT_CYCLE_PROBE_H
#include "text_owner.h"
enum { MW_CYCLE_PROMPT=0, MW_CYCLE_GENERATED=1, MW_CYCLE_REPLAY=2 };
typedef struct { uint32_t token, eog; } MwCycleChoice;
typedef struct {
    const uint32_t *prompt, *eog;
    uint32_t prompt_count, generated_limit, eligible_prefix, eog_count;
} MwCyclePlan;
typedef struct {
    uint32_t index, kind, input, position;
    const float *logits; const uint32_t *route;
} MwCycleStep;
typedef struct {
    void *ctx;
    int (MW_ABI *step)(void *, const MwCycleStep *);
    int (MW_ABI *choice)(void *, uint32_t index, const MwCycleChoice *);
    int (MW_ABI *cleared)(void *, uint32_t before_position,
                          uint32_t populated_families, uint64_t state_bytes);
} MwCycleSink;
typedef struct { uint32_t records, emitted, stopped_eog, clears; } MwCycleResult;
typedef struct { uint32_t position,populated; uint64_t bytes; } MwTextCleared;
/* Shared complete populated -> zeroed-state witness; no provider recovery. */
int MW_ABI mw_cycle_clear_checked(MwText *,MwTextCleared *);
/* Exactly this qualified artifact has one contiguous eligible prefix. Its host
 * producer must prove that property against all pinned vocabulary attributes;
 * it is NOT a general claim about GGUF vocabularies. All output scores finite.
 * Admission/data refusal leaves choice unchanged; lower ID wins a tie. */
int MW_ABI mw_cycle_choose(const float *logits, uint32_t vocab, uint32_t eligible,
                           const uint32_t *eog, uint32_t eog_count,
                           MwCycleChoice *choice);
/* Requires one initialized fresh owner, all three persistent state families,
 * a pre-admitted prompt+output bound and nonnull synchronous sinks. It consumes
 * every selected non-EOG token, including the last; never consumes EOG.
 * Then proves populated state -> complete clear -> raw first-token replay.
 * Sinks run AFTER step arithmetic; they may perform I/O. Any failure stops this
 * consumer. It does not hide an earlier read/transport failure or auto-retry.
 * Consumer-local selection/state-witness/sink errors do not independently
 * poison MwText; poisoning belongs to mw_text_step's documented failures.
 * Result is published only on complete success. */
int MW_ABI mw_cycle_run(MwText *, const MwCyclePlan *, const MwCycleSink *, MwCycleResult *);
#endif
