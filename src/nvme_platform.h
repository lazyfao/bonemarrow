/* SPDX-License-Identifier: Apache-2.0 */
#ifndef MW_NVME_PLATFORM_H
#define MW_NVME_PLATFORM_H
#include "nvme_profile.h"
#include "ebs_payload.h"
/* One named disposable Q35 root-bus endpoint, NOT a PCI enumerator. */
#define MW_NVME_BDF 0x28u /* 0000:00:05.0, encoded bus/devfn */
#define MW_NVME_BAR_USED 8192u
/* Snapshot functions write observations, not device configuration. Partial PCI
 * observations on refusal are diagnostic only; seen_caps identifies fields.
 * Bits0..3: PM, PCIe, MSI, MSI-X. No reset or DMA command is issued here. */
typedef struct {
    uint32_t vendor_device,class_revision,command_status,header,bar0,bar1;
    uint32_t pm_control,pcie_device_control,msi_control,msix_control,seen_caps;
    uint32_t msi_offset,msix_offset; /* observed capability locations; no writes */
} MwNvmePci;
int MW_NVME_ABI mw_nvme_cpu_snapshot(MwNvmeCpu*);
int MW_NVME_ABI mw_nvme_pci_snapshot(MwNvmePci*);
/* Named retained-OVMF identity bootstrap, shared by both concrete consumers. */
int MW_NVME_ABI mw_nvme_table_read(void*,uint64_t,uint64_t*);
void MW_EBS_ABI mw_nvme_platform_enter(MwEbsPayload*) MW_EBS_NORETURN;
#endif
