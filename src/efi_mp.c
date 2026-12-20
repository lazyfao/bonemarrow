/* SPDX-License-Identifier: Apache-2.0 */
#include "efi_mp.h"
_Static_assert(sizeof(uintptr_t)==8,"x64 wire only");
_Static_assert(sizeof(MwMpInfo)==48,"PI extended processor-info extent");
_Static_assert(offsetof(MwMpServices,info)==8,"GetProcessorInfo offset");
_Static_assert(offsetof(MwMpServices,who)==48,"WhoAmI offset");
static uint64_t enumerate(MwMpServices *p,uint32_t bsp_id,MwMpPair *out,int scaling){
    if(!p||!out||!p->number||!p->info||!p->who)return MW_MP_INVALID;
    uintptr_t n=0,enabled=0,who=UINTPTR_MAX;
    uint64_t e=p->number(p,&n,&enabled);if(e)return e;
    if((n!=2&&(!scaling||(n!=4&&n!=8)))||enabled!=n||bsp_id>=255)return MW_MP_UNSUPPORTED;
    e=p->who(p,&who);if(e)return e;
    if(who>=n)return MW_MP_UNSUPPORTED;
    MwMpInfo info[MW_MAX_HELPERS+1]={{0}};
    for(uintptr_t i=0;i<n;i++){
        e=p->info(p,i,&info[i]);if(e)return e;
        if(info[i].id>=255||info[i].status!=(i==who?7u:6u))return MW_MP_UNSUPPORTED;
        for(uintptr_t j=0;j<i;j++)if(info[j].id==info[i].id)return MW_MP_UNSUPPORTED;
    }
    if(info[who].id!=bsp_id)return MW_MP_UNSUPPORTED;
    for(uintptr_t i=0,k=0;i<n;i++)if(i!=who){
        out[k++]=(MwMpPair){n,enabled,who,i,bsp_id,(uint32_t)info[i].id,7,6};
    }
    return 0;
}
uint64_t MW_MP_ABI mw_mp_pair(MwMpServices *p,uint32_t bsp_id,MwMpPair *out){
    return enumerate(p,bsp_id,out,0);
}
uint64_t MW_MP_ABI mw_mp_team(MwMpServices *p,uint32_t bsp_id,MwMpPair out[MW_MAX_HELPERS]){
    return enumerate(p,bsp_id,out,1);
}
