/* SPDX-License-Identifier: Apache-2.0
 * AP-private identity map (4 GiB synthetic, 32 GiB 35B, 48 GiB Stream122).
 * First2MiB uses4KiB leaves so enabled fixed MTRRs are not mixed in a large
 * mapping. The APIC's containing2MiB uses PAT index3 (required UC).
 */
#include "smp_probe.h"
int MW_EBS_ABI mw_smp_identity_tables(uint64_t *t,uint64_t base,uint64_t apic){
    if(!t||(base&4095)||!base||base>UINT64_C(0x100000000)-MW_SMP_TABLE_PAGES*4096||
       (apic&4095)||!apic||apic>UINT64_C(0x100000000)-4096)return -1;
    for(unsigned i=0;i<MW_SMP_TABLE_PAGES*512;i++)t[i]=0;
    t[0]=(base+4096)|3;
    for(unsigned g=0;g<MW_SMP_GIB;g++){
        t[512+g]=(base+(2+g)*4096)|3;
        for(unsigned i=0;i<512;i++){
            uint64_t at=((uint64_t)g*512+i)*(UINT64_C(1)<<21);
            t[(2+g)*512+i]=at|131|((apic>>21)==(at>>21)?24:0);
        }
    }
    const unsigned pt=MW_SMP_TABLE_PAGES-1;
    t[2*512]=(base+pt*4096)|3;
    for(unsigned i=0;i<512;i++)t[pt*512+i]=(uint64_t)i*4096|3|((apic>>12)==i?24:0);
    return 0;
}
static int apart(uint64_t a,uint64_t n,uint64_t b,uint64_t m){return a>=b+m||b>=a+n;}
uint64_t MW_EBS_ABI mw_smp_allow_model(MwSmpPayload *p,const void *model,uint64_t n){
    uint64_t a=(uintptr_t)model,limit=(uint64_t)MW_SMP_GIB<<30;
    /* The first call is the fixed arena, each later one a cache allocation.
     * Firmware may place any of them below 4 GiB, where this helper's own
     * control block and the shared workspace also live: every range stays
     * above the 4 KiB-mapped first 2 MiB and apart from both, and from the
     * ranges already admitted. The leaf checks below are unchanged. */
    unsigned k=0;
    if(!p||!n||a<(2u<<20)||a>=limit||n>limit-a||
       __atomic_load_n(&p->phase,__ATOMIC_ACQUIRE)!=MW_IDLE||p->lane.issued||
       p->ap_cpu.cr3!=(uintptr_t)p->tables||!p->lane.base||!p->lane.bytes||
       !apart(a,n,p->lane.base,p->lane.bytes)||!apart(a,n,(uintptr_t)p,sizeof *p))return 0;
    if(p->lane.model){
        if(!apart(a,n,p->lane.model,p->lane.model_bytes))return 0;
        while(k<MW_LANE_PARTS&&p->lane.part[k].bytes){
            if(!apart(a,n,p->lane.part[k].at,p->lane.part[k].bytes))return 0;
            k++;
        }
        if(k==MW_LANE_PARTS)return 0;
    }
    uint64_t end=a+n,leaves=0;
    /* Every leaf intersecting the logical file. mw_nvme_mapping verifies the
     * whole large leaf's MTRR uniformity. Only high 2 MiB identity leaves
     * produced above are supported; no permission/table writes here. */
    for(uint64_t at=a;at<end;at=(at|UINT64_C(0x1fffff))+1){
        MwNvmeMapping m;
        if(mw_nvme_mapping(&p->ap_cpu,mw_nvme_table_read,&p->ap_cpu,at,&m)||
           m.physical!=at||m.page_bytes!=(1u<<21)||m.effective_type!=6)return 0;
        leaves++;
    }
    if(p->lane.model){p->lane.part[k].at=a;p->lane.part[k].bytes=n;return leaves;}
    p->lane.model=a;p->lane.model_bytes=n;
    return leaves;
}
