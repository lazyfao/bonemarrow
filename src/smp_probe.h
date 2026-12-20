/* SPDX-License-Identifier: Apache-2.0
 * One disposable BSP+AP job. No allocator, firmware AP callback or reusable pool.
 */
#ifndef MW_SMP_PROBE_H
#define MW_SMP_PROBE_H
#include "ebs_payload.h"
#include "efi_mp.h"
#include "nvme_transport.h"
#include "smp_lane.h"
#ifdef MW_STREAM122
#define MW_SMP_GIB 48u /* 44 GiB of RAM plus the Q35 low MMIO hole */
#else
#define MW_SMP_GIB 32u /* high firmware image; low tables/stack/workspace */
#endif
#define MW_SMP_TABLE_PAGES (MW_SMP_GIB+3u)
#define MW_SMP_COLUMNS 512u
#define MW_SMP_ROWS 64u
#define MW_SMP_PACKED (MW_SMP_ROWS*(MW_SMP_COLUMNS/32)*34u)
/* The copied CR4 is loaded while PG=0. This first bootstrap supports four-level
 * paging and ordinary FXSAVE state only, not PCID/CET or access-key modes. It
 * refuses an unsupported BSP state; it does not change the serving BSP. */
static inline int mw_smp_bootstrap_cpu(const MwNvmeCpu *c){
    const uint64_t required_cr0=UINT64_C(0x80010023);
    const uint64_t forbidden_cr0=UINT64_C(0x6000000c);
    const uint64_t required_cr4=UINT64_C(0x620);
    const uint64_t forbidden_cr4=UINT64_C(0x1000)|(UINT64_C(1)<<17)|
        (UINT64_C(1)<<23)|MW_NVME_ACCESS_MODE_MASK;
    return c&&(c->cr0&required_cr0)==required_cr0&&!(c->cr0&forbidden_cr0)&&
        (c->cr4&required_cr4)==required_cr4&&!(c->cr4&forbidden_cr4)&&
        (c->efer&UINT64_C(0x500))==UINT64_C(0x500);
}
typedef struct {
    _Alignas(64) uint8_t before_fx[512],after_fx[512];
    uint64_t cr4_before,cr4_after,xcr_before,xcr_after,flags_before,flags_after;
    int64_t result;
    volatile uint64_t bad;
    uint32_t working_mxcsr;
} MwSmpVector;
_Static_assert(offsetof(MwSmpVector,cr4_before)==1024&&offsetof(MwSmpVector,bad)==1080&&
               offsetof(MwSmpVector,working_mxcsr)==1088,"private vector assembly ABI");
typedef struct {
    MwEbsPayload lifetime;
    MwMpPair pair;
    MwNvmePmClock clock;
    uint64_t low_page,image_base,image_bytes,apic_base;
    MwNvmeCpu bsp_cpu,ap_cpu;
    volatile uint32_t phase,error;
    uint32_t ap_id,ap_apic_writes;
    uint64_t bsp_ipi_writes;
    _Alignas(4096) uint64_t tables[MW_SMP_TABLE_PAGES*512];
    _Alignas(16) uint8_t stack[16384],idt[4096];
    _Alignas(16) uint8_t idtr[16];
    MwSmpVector bsp_vector,ap_vector;
    MwLane lane;
    uint32_t editor_wait;
    float ap_scratch[256];
} MwSmpPayload;
/* Caller owns valid disjoint arrays; invalid geometry changes no table byte. */
int MW_EBS_ABI mw_smp_identity_tables(uint64_t*,uint64_t physical,uint64_t apic);
uint64_t MW_EBS_ABI mw_smp_prepare(void *image,void *bs,MwSmpPayload*);
/* Scaling mode passes an array of MW_MAX_HELPERS zeroed payloads to
 * prepare. Each independently owns its startup page, map, stack and FX. */
static inline unsigned mw_smp_helpers(const MwSmpPayload *p){
    return (unsigned)p->pair.processors-1;
}
void MW_EBS_ABI mw_smp_start(MwSmpPayload*,const void*,uint64_t);
/* BSP after AP startup. Inspect this AP's actual snapshot and private map.
 * Return the number of covered leaves, or zero without binding on refusal. */
uint64_t MW_EBS_ABI mw_smp_allow_model(MwSmpPayload*,const void*,uint64_t);
int MW_EBS_ABI mw_smp_wait(MwSmpPayload*,unsigned);
void MW_EBS_ABI mw_smp_result(MwSmpPayload*);
void MW_EBS_ABI mw_smp_ap_main(MwSmpPayload*) MW_EBS_NORETURN;
int64_t MW_EBS_ABI mw_smp_vector(int64_t (MW_EBS_ABI *)(void*),void*,MwSmpVector*);
void MW_EBS_ABI mw_smp_halt(void) MW_EBS_NORETURN;
#endif
