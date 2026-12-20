/* SPDX-License-Identifier: Apache-2.0
 * Original narrow snapshot adapter. Source contracts: Intel253668-087US;
 * NVMe1.4c PCI definitions; pinned Q35 config-mechanism implementation.
 * No CR/MSR/page-table/device-configuration write and no DMA/reset operation.
 */
#include "nvme_platform.h"
typedef uint64_t U;
#ifdef MW_NVME_PLATFORM_TEST
extern void mw_nvme_test_cpuid(uint32_t,uint32_t*,uint32_t*,uint32_t*,uint32_t*);
extern U mw_nvme_test_msr(uint32_t);
extern U mw_nvme_test_cr(unsigned);
extern uint32_t mw_nvme_test_config(unsigned);
extern int MW_NVME_ABI mw_nvme_test_table(void*,U,U*);
#define cpuid mw_nvme_test_cpuid
#define msr mw_nvme_test_msr
#define cr mw_nvme_test_cr
#define config mw_nvme_test_config
#else
static void cpuid(uint32_t leaf,uint32_t *a,uint32_t *b,uint32_t *c,uint32_t *d){
    __asm__ volatile("cpuid":"=a"(*a),"=b"(*b),"=c"(*c),"=d"(*d):"a"(leaf),"c"(0));
}
static U msr(uint32_t n){uint32_t a,d;__asm__ volatile("rdmsr":"=a"(a),"=d"(d):"c"(n));return ((U)d<<32)|a;}
static U cr(unsigned n){U a;if(n==0)__asm__ volatile("mov %%cr0,%0":"=r"(a));else if(n==3)__asm__ volatile("mov %%cr3,%0":"=r"(a));else __asm__ volatile("mov %%cr4,%0":"=r"(a));return a;}
static uint32_t in32(uint16_t port){uint32_t x;__asm__ volatile("inl %1,%0":"=a"(x):"Nd"(port):"memory");return x;}
static void out32(uint16_t port,uint32_t x){__asm__ volatile("outl %0,%1"::"a"(x),"Nd"(port):"memory");}
static uint32_t config(unsigned off){
    /* Configuration-mechanism selector is restored after EVERY read. No write
     * to CFC/device configuration occurs. Call only in this isolated CLI phase. */
    uint32_t old=in32(0xcf8);out32(0xcf8,0x80000000u|(MW_NVME_BDF<<8)|off);
    uint32_t x=in32(0xcfc);out32(0xcf8,old);return x;
}
#endif
int MW_NVME_ABI mw_nvme_table_read(void *context,U address,U *out){
#ifdef MW_NVME_PLATFORM_TEST
    return mw_nvme_test_table(context,address,out);
#else
    const MwNvmeCpu *c=context;
    if(!c||!out||c->maxphy<36||c->maxphy>52||(address&7)||address<4096||
       address>=(UINT64_C(1)<<47)||address>=(UINT64_C(1)<<c->maxphy))return -1;
    *out=*(const volatile U*)(uintptr_t)address;return 0;
#endif
}
int MW_NVME_ABI mw_nvme_cpu_snapshot(MwNvmeCpu *out){
    if(!out)return -1;
    MwNvmeCpu z={0};uint32_t a,b,c,d,max;
    cpuid(0,&max,&b,&c,&d);if(max<1)return -1;
    cpuid(1,&a,&b,&c,&d);if((d&((1u<<12)|(1u<<16)))!=((1u<<12)|(1u<<16)))return -1;
    z.flags=3;z.cr0=cr(0);z.cr3=cr(3);z.cr4=cr(4);z.efer=msr(0xc0000080u);
    cpuid(0x80000000u,&max,&b,&c,&d);z.maxphy=36;
    if(max>=0x80000008u){cpuid(0x80000008u,&a,&b,&c,&d);z.maxphy=a&255;}
    if(max>=0x80000001u){cpuid(0x80000001u,&a,&b,&c,&d);if(d&(1u<<26))z.flags|=4;}
    if(z.maxphy<36||z.maxphy>52)return -1;
    z.pat=msr(0x277);z.mtrr_cap=msr(0xfe);z.mtrr_default=msr(0x2ff);
    unsigned n=(unsigned)(z.mtrr_cap&255);if(n>MW_NVME_MTRRS)return -1;
    for(unsigned i=0;i<n;i++){z.variable[i].base=msr(0x200+2*i);z.variable[i].mask=msr(0x201+2*i);}
    if(z.mtrr_cap&256){
        z.fixed[0]=msr(0x250);z.fixed[1]=msr(0x258);z.fixed[2]=msr(0x259);
        for(unsigned i=3;i<MW_NVME_FIXED_MTRRS;i++)z.fixed[i]=msr(0x268+i-3);
        z.fixed_count=MW_NVME_FIXED_MTRRS;
    }
    *out=z;return 0;
}
int MW_NVME_ABI mw_nvme_pci_snapshot(MwNvmePci *out){
    if(!out)return -1;
    *out=(MwNvmePci){0};out->vendor_device=config(0);out->class_revision=config(8);
    out->command_status=config(4);out->header=config(12);out->bar0=config(16);out->bar1=config(20);
    if((out->vendor_device&65535)==65535||(out->class_revision>>8)!=0x010802||((out->header>>16)&127))return -1;
    if(!(out->command_status&(1u<<20)))return -1; /* Status.CapabilitiesList */
    unsigned next=config(0x34)&255;U seen=0;
    while(next){
        if(next<0x40||next>0xfc||(next&3)||(seen&(UINT64_C(1)<<(next/4))))return -1;
        seen|=UINT64_C(1)<<(next/4);uint32_t h=config(next);unsigned id=h&255,bit=0;
        if(id==1){bit=1;if(next>0xf8)return -1;out->pm_control=config(next+4)&65535;}
        else if(id==0x10){bit=2;if(next>0xf4)return -1;out->pcie_device_control=config(next+8)&65535;}
        else if(id==5){bit=4;out->msi_control=h>>16;out->msi_offset=next;}
        else if(id==0x11){bit=8;out->msix_control=h>>16;out->msix_offset=next;}
        if(bit&&(out->seen_caps&bit))return -1;
        out->seen_caps|=bit;next=(h>>8)&255;
    }
    return 0;
}
