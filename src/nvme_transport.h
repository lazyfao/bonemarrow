/* SPDX-License-Identifier: Apache-2.0
 * The privileged adapter for the explicitly profiled single-CPU Q35 endpoint.
 * Snapshot/UC BAR and complete identity-WB arena admission precede its use.
 * No firmware pointer is retained after PM-clock admission. This explicit
 * Q35 clock replaces (does not weaken) the unusable invariant-TSC contract.
 */
#ifndef MW_NVME_TRANSPORT_H
#define MW_NVME_TRANSPORT_H
#include "nvme_core.h"
#include "nvme_platform.h"
#define MW_NVM_PM_PORT 0x608u
#define MW_NVM_PM_MASK 0xffffffu
#define MW_NVM_PM_HZ 3579545u
#define MW_NVM_PM_TICKS_PER_MS 3580u
#define MW_NVM_PM_MIN_PROBE 71591u
typedef struct {
    uint32_t lpc_id,pmbase,control,port,before,after,span;
} MwNvmePmClock;
typedef struct {
    uint64_t bar,ticks_per_ms,reads,writes,config_writes;
    MwNvmePci quiet_before,quiet_after;
    uint32_t quiet_checks;
    uint32_t pm_port,pm_last,pm_max_step,pm_started;
    uint64_t pm_elapsed,pm_reads,pm_wraps;
} MwNvmeTransport;
/* BEFORE the final memory-map/exit transaction only. Read-only LPC discovery
 * and progress across Stall20ms; Stall is NOT independent frequency evidence.
 * Returns EFI_STATUS; every failure with a valid output publishes all zeros. */
uint64_t MW_NVM_ABI mw_nvme_pm_clock_admit(void*,MwNvmePmClock*);
/* No firmware use: recheck unchanged LPC mapping and return one actual sample.
 * Software extension below reconstructs time only while consecutive samples
 * during a pending deadline are less than2^24 ticks apart (~4.687s). Whole
 * missed laps are undetectable. External bounded teardown is separate. */
int MW_NVM_ABI mw_nvme_pm_clock_recheck(const MwNvmePmClock*,uint32_t*);
/* No register access. The caller already qualified the complete BAR and DMA
 * profile. Returned callbacks are for this checked core, not arbitrary offsets. */
int MW_NVM_ABI mw_nvme_transport_ops(MwNvmeTransport*,uint64_t,const MwNvmePmClock*,MwNvmeOps*);
#endif
