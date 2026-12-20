/* SPDX-License-Identifier: Apache-2.0
 * Original narrow wire declarations for the boot-only PI MP Services protocol.
 * Source: EDK2 edk2-stable202502, MdePkg/Include/Protocol/MpService.h.
 * No firmware AP procedure or protocol pointer crosses EBS.
 */
#ifndef MW_EFI_MP_H
#define MW_EFI_MP_H
#include <stddef.h>
#include <stdint.h>
#if defined(__x86_64__) && defined(__GNUC__)
#define MW_MP_EFI __attribute__((ms_abi))
#define MW_MP_ABI __attribute__((sysv_abi))
#else
#define MW_MP_EFI
#define MW_MP_ABI
#endif
#define MW_MP_UNSUPPORTED (UINT64_C(0x8000000000000000)|3)
#define MW_MP_INVALID (UINT64_C(0x8000000000000000)|2)
typedef struct {
    uint64_t id;
    uint32_t status,package,core,thread,extended[6];
} MwMpInfo;
typedef struct MwMpServices MwMpServices;
struct MwMpServices {
    uint64_t (MW_MP_EFI *number)(MwMpServices*,uintptr_t*,uintptr_t*);
    uint64_t (MW_MP_EFI *info)(MwMpServices*,uintptr_t,MwMpInfo*);
    uint64_t (MW_MP_EFI *all)(MwMpServices*,void (MW_MP_EFI *)(void*),uint8_t,void*,uintptr_t,void*,uintptr_t**);
    void *unused[3];
    uint64_t (MW_MP_EFI *who)(MwMpServices*,uintptr_t*);
};
typedef struct {
    uint64_t processors,enabled,bsp_handle,ap_handle;
    uint32_t bsp_id,ap_id,bsp_status,ap_status;
} MwMpPair;
/* First experimental profile deliberately requires exactly TWO healthy enabled
 * CPUs. A handle is never an ICR destination. No partial result on refusal.
 * bsp_id is the caller's actual local xAPIC ID; mode/base admission is separate.
 */
uint64_t MW_MP_ABI mw_mp_pair(MwMpServices*,uint32_t bsp_id,MwMpPair*);
/* Enumerate 2, 4 or 8 healthy xAPIC CPUs in firmware handle order.
 * On success, publish n-1 distinct BSP/AP pairs. No partial publication. */
#define MW_MAX_HELPERS 7u
uint64_t MW_MP_ABI mw_mp_team(MwMpServices*,uint32_t,MwMpPair [MW_MAX_HELPERS]);
#endif
