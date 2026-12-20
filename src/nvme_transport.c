/* SPDX-License-Identifier: Apache-2.0
 * Original privileged transport, not a physical-platform or fence proof.
 * QEMU98f88efe ACPI PM timer: fixed Q35 LPC mapping,24bits,3579545Hz.
 * Stall progress is liveness only, not an independent rate calibration.
 * Configuration writes are16-bit so PCI Status W1C bits are never rewritten.
 */
#include "nvme_transport.h"
#include "efi_disk_reader.h"
typedef uint64_t U;
#ifdef MW_NVME_TRANSPORT_TEST
extern uint32_t mw_transport_test_in32(uint16_t);
extern void mw_transport_test_out32(uint16_t,uint32_t);
extern void mw_transport_test_out16(uint16_t,uint16_t);
extern uint32_t mw_transport_test_mmio_read(U,uint32_t);
extern void mw_transport_test_mmio_write(U,uint32_t,uint32_t);
extern void mw_transport_test_fence(void);
#define in32 mw_transport_test_in32
#define out32 mw_transport_test_out32
#define out16 mw_transport_test_out16
#else
static uint32_t in32(uint16_t p){uint32_t v;__asm__ volatile("inl %1,%0":"=a"(v):"Nd"(p):"memory");return v;}
static void out32(uint16_t p,uint32_t v){__asm__ volatile("outl %0,%1"::"a"(v),"Nd"(p):"memory");}
static void out16(uint16_t p,uint16_t v){__asm__ volatile("outw %0,%1"::"a"(v),"Nd"(p):"memory");}
#endif
static uint32_t MW_NVM_ABI read32(void *p,uint32_t off){
    MwNvmeTransport *t=p;t->reads++;
#ifdef MW_NVME_TRANSPORT_TEST
    return mw_transport_test_mmio_read(t->bar,off);
#else
    uint32_t v=*(const volatile uint32_t*)(uintptr_t)(t->bar+off);__asm__ volatile("":::"memory");return v;
#endif
}
static void MW_NVM_ABI write32(void *p,uint32_t off,uint32_t value){
    MwNvmeTransport *t=p;t->writes++;
#ifdef MW_NVME_TRANSPORT_TEST
    mw_transport_test_mmio_write(t->bar,off,value);
#else
    *(volatile uint32_t*)(uintptr_t)(t->bar+off)=value;__asm__ volatile("":::"memory");
#endif
}
static U MW_NVM_ABI ticks(void *p){
    MwNvmeTransport *t=p;uint32_t raw=in32((uint16_t)t->pm_port)&MW_NVM_PM_MASK;t->pm_reads++;
    if(t->pm_started){
        uint32_t step=(raw-t->pm_last)&MW_NVM_PM_MASK;
        t->pm_elapsed+=step;if(raw<t->pm_last)t->pm_wraps++;
        if(step>t->pm_max_step)t->pm_max_step=step;
    }else t->pm_started=1;
    t->pm_last=raw;return t->pm_elapsed;
}
static void MW_NVM_ABI order(void *p){
    (void)p;
#ifdef MW_NVME_TRANSPORT_TEST
    mw_transport_test_fence();
#else
    __asm__ volatile("mfence":::"memory");
#endif
}
static void configuration_write16(MwNvmeTransport *t,unsigned off,uint16_t value){
    uint32_t old=in32(0xcf8);out32(0xcf8,0x80000000u|(MW_NVME_BDF<<8)|(off&~3u));
    out16((uint16_t)(0xcfc+(off&2u)),value);out32(0xcf8,old);t->config_writes++;
}
static int MW_NVM_ABI quiet(void *p){
    MwNvmeTransport *t=p;MwNvmePci a,b;
    if(mw_nvme_pci_snapshot(&a))return -1;
    t->quiet_before=a;
    if((a.command_status&6)!=6)return -1;
    if(a.seen_caps&4)configuration_write16(t,a.msi_offset+2,(uint16_t)(a.msi_control&~1u));
    if(a.seen_caps&8)configuration_write16(t,a.msix_offset+2,(uint16_t)((a.msix_control&~0x8000u)|0x4000u));
    configuration_write16(t,4,(uint16_t)(a.command_status|0x400u));
    if(mw_nvme_pci_snapshot(&b))return -1;
    t->quiet_after=b;
    if(a.vendor_device!=b.vendor_device||a.bar0!=b.bar0||a.bar1!=b.bar1||a.seen_caps!=b.seen_caps||
       (b.command_status&0x406u)!=0x406u||(b.msi_control&1u)||(b.msix_control&0x8000u))return -1;
    t->quiet_checks++;return 0;
}
static uint32_t configuration_read(unsigned off){
    uint32_t old=in32(0xcf8);out32(0xcf8,0x80000000u|(0xf8u<<8)|(off&~3u));
    uint32_t v=in32(0xcfc);out32(0xcf8,old);return v;
}
static int clock_profile(const MwNvmePmClock *c){
    return c&&c->lpc_id==0x29188086u&&!(c->pmbase&0xffff0000u)&&(c->pmbase&0xff80u)==0x600u&&
        (c->pmbase&1u)&&(c->control&0x80u)&&c->port==MW_NVM_PM_PORT&&
        !(c->before&~MW_NVM_PM_MASK)&&!(c->after&~MW_NVM_PM_MASK)&&
        c->span==((c->after-c->before)&MW_NVM_PM_MASK)&&c->span>=MW_NVM_PM_MIN_PROBE&&c->span<(1u<<23);
}
U MW_NVM_ABI mw_nvme_pm_clock_admit(void *bs,MwNvmePmClock *out){
    if(!out)return MW_EFI_ERROR(2);
    *out=(MwNvmePmClock){0};if(!bs)return MW_EFI_ERROR(2);
    MwNvmePmClock c={0};c.lpc_id=configuration_read(0);c.pmbase=configuration_read(0x40);c.control=configuration_read(0x44);
    c.port=(c.pmbase&0xff80u)+8;
    if(c.lpc_id!=0x29188086u||(c.pmbase&0xffff0000u)||(c.pmbase&0xff80u)!=0x600u||!(c.pmbase&1u)||!(c.control&0x80u))return MW_EFI_ERROR(3);
    typedef U (MW_EFI *Stall)(U);Stall stall=*(Stall*)((uint8_t*)bs+248);
    if(!stall)return MW_EFI_ERROR(3);
    c.before=in32((uint16_t)c.port);if(c.before&~MW_NVM_PM_MASK)return MW_EFI_ERROR(24);
    U e=stall(20000);if(e)return e;
    c.after=in32((uint16_t)c.port);c.span=(c.after-c.before)&MW_NVM_PM_MASK;
    if(!clock_profile(&c))return MW_EFI_ERROR(24);
    *out=c;return 0;
}
int MW_NVM_ABI mw_nvme_pm_clock_recheck(const MwNvmePmClock *c,uint32_t *raw){
    if(!raw)return -1;
    *raw=0;if(!clock_profile(c)||configuration_read(0)!=c->lpc_id||configuration_read(0x40)!=c->pmbase||configuration_read(0x44)!=c->control)return -1;
    uint32_t v=in32((uint16_t)c->port);if(v&~MW_NVM_PM_MASK)return -1;
    *raw=v;return 0;
}
int MW_NVM_ABI mw_nvme_transport_ops(MwNvmeTransport *t,U bar,const MwNvmePmClock *c,MwNvmeOps *out){
    if(!t||!out||!bar||(bar&4095u)||bar>=(UINT64_C(1)<<47)||!clock_profile(c))return -1;
    *t=(MwNvmeTransport){0};t->bar=bar;t->ticks_per_ms=MW_NVM_PM_TICKS_PER_MS;t->pm_port=c->port;
    *out=(MwNvmeOps){t,read32,write32,ticks,order,quiet,MW_NVM_PM_TICKS_PER_MS,MW_NVME_BAR_USED};return 0;
}
