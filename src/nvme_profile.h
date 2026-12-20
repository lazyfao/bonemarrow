/* SPDX-License-Identifier: Apache-2.0 */
#ifndef MW_NVME_PROFILE_H
#define MW_NVME_PROFILE_H
#include <stddef.h>
#include <stdint.h>
#if defined(__x86_64__) && defined(__GNUC__)
#define MW_NVME_ABI __attribute__((sysv_abi))
#else
#define MW_NVME_ABI
#endif
#define MW_NVME_MTRRS 32u
#define MW_NVME_FIXED_MTRRS 11u
#define MW_NVME_ACCESS_MODE_MASK ((UINT64_C(1)<<21)|(UINT64_C(1)<<22)|(UINT64_C(1)<<24))
/* Snapshot only: no helper writes CRs, MSRs, page tables or device registers.
 * flags: bit0 MTRR, bit1 PAT, bit2 1GiB pages. Only ordinary low-half,
 * four-level x64 paging with CR4.SMAP/PKE/PKS clear is supported. This is a
 * CPL0 ordinary-data-access profile, not a general access-rights interpreter.
 * The physical-table reader owns valid
 * bootstrap access to retained firmware tables; it is not an arbitrary-memory
 * authentication mechanism. Page-table and output storage must be accessible
 * and disjoint. A refusal publishes no mapping. */
typedef struct {uint64_t base,mask;} MwNvmeMtrr;
typedef struct {
    uint64_t cr0,cr3,cr4,efer,pat,mtrr_cap,mtrr_default;
    uint32_t maxphy,flags;
    MwNvmeMtrr variable[MW_NVME_MTRRS];
    uint64_t fixed[MW_NVME_FIXED_MTRRS];
    /* Exactly11 means all architectural fixed registers were captured. Zero
     * retains the earlier unknown-fixed-range refusal; never infer WB there. */
    uint32_t fixed_count;
} MwNvmeCpu;
typedef int (MW_NVME_ABI *MwNvmeTableRead)(void*,uint64_t,uint64_t*);
typedef struct {
    uint64_t physical,page_bytes,leaf_entry;
    uint32_t pat_index,pat_type,mtrr_type,effective_type,writable;
} MwNvmeMapping;
int MW_NVME_ABI mw_nvme_mapping(const MwNvmeCpu*,MwNvmeTableRead,void*,uint64_t,MwNvmeMapping*);
/* Supported profile: identity mapped, all ancestor R/W bits set with the above
 * access-control modes disabled, effective UC(0) for MMIO or
 * WB(6) for owned coherent DMA RAM. Check every used4KiB granule, at most1MiB.
 * PAT values other than UC/WB are deliberately outside this small profile.
 * Large mappings require a uniform MTRR type over the whole leaf unless PAT
 * itself selects UC. This does not establish PCI No-Snoop/IOMMU/device-address
 * ownership, which the caller must separately bind to the actual profile. */
int MW_NVME_ABI mw_nvme_identity_range(const MwNvmeCpu*,MwNvmeTableRead,void*,uint64_t,uint64_t,unsigned);
#endif
