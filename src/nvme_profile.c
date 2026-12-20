/* SPDX-License-Identifier: Apache-2.0
 * Original read-only interpretation of the used Intel253668-087US paging,
 * PAT and MTRR contracts. No copied firmware/controller implementation.
 */
#include "nvme_profile.h"
typedef uint64_t U;
static int type_ok(unsigned t){return t==0||t==1||t==4||t==5||t==6;}
static U address_mask(const MwNvmeCpu *c){return (UINT64_C(1)<<c->maxphy)-1;}
static int interval(const MwNvmeCpu *c,unsigned i,U *base,U *size){
    U pm=address_mask(c),b=c->variable[i].base,m=c->variable[i].mask;
    if(!(m&2048))return 1;
    if((b&~((pm&~UINT64_C(4095))|255))||(m&~((pm&~UINT64_C(4095))|2048))||!type_ok((unsigned)(b&255)))return -1;
    U mask=m&pm&~UINT64_C(4095),span=(~mask&pm)|4095;
    if((span&(span+1))||((b&pm&~UINT64_C(4095))&span))return -1;
    *base=b&mask;*size=span+1;return 0;
}
static int mtrr_type(const MwNvmeCpu *c,U a,unsigned *out){
    if(!(c->mtrr_default&2048)){*out=0;return 0;}
    if(a<(UINT64_C(1)<<20)&&(c->mtrr_default&1024)){
        if(!(c->mtrr_cap&256)||c->fixed_count!=MW_NVME_FIXED_MTRRS)return -1;
        unsigned reg,slot;
        if(a<0x80000){reg=0;slot=(unsigned)(a>>16);}
        else if(a<0xc0000){reg=1+(unsigned)((a-0x80000)>>17);slot=(unsigned)((a>>14)&7);}
        else{reg=3+(unsigned)((a-0xc0000)>>15);slot=(unsigned)((a>>12)&7);}
        unsigned t=(unsigned)((c->fixed[reg]>>(slot*8))&255);
        if(!type_ok(t))return -1;
        *out=t;return 0; /* Enabled fixed ranges take precedence over variables. */
    }
    unsigned n=(unsigned)(c->mtrr_cap&255),t=(unsigned)(c->mtrr_default&255),seen=0;
    if(!type_ok(t))return -1;
    for(unsigned i=0;i<n;i++){
        U b=0,s=0;int e=interval(c,i,&b,&s);if(e<0)return -1;
        if(e||a<b||a-b>=s)continue;
        unsigned v=(unsigned)(c->variable[i].base&255);
        seen|=1u<<v;
    }
    /* UC takes precedence over ALL matching ranges, not merely the first
     * pair visited. An otherwise undefined pair cannot be rejected before
     * observing a later matching UC range. */
    if(seen&1)t=0;
    else if(seen==((1u<<4)|(1u<<6)))t=4;
    else if(seen){
        if(seen&(seen-1))return -1;
        for(t=0;!(seen&(1u<<t));t++){}
    }
    *out=t;return 0;
}
static int uniform_leaf(const MwNvmeCpu *c,U begin,U size,unsigned expected){
    if(!(c->mtrr_default&2048))return expected==0?0:-1;
    U end=begin+size;unsigned t;
    if(end<begin||mtrr_type(c,begin,&t)||t!=expected||mtrr_type(c,end-1,&t)||t!=expected)return -1;
    /* Fixed ranges can change at every4KiB boundary below1MiB. Inspect all
     * crossed boundaries, including1MiB, not only the queried address or the
     * two ends of a large leaf. Keep the whole-leaf safety contract. */
    if((c->mtrr_default&1024)&&begin<0x100000){
        U stop=end<0x100001?end:0x100001;
        for(U edge=(begin&~UINT64_C(4095))+4096;edge<stop;edge+=4096)
            if(mtrr_type(c,edge,&t)||t!=expected||mtrr_type(c,edge-1,&t)||t!=expected)return -1;
    }
    for(unsigned i=0;i<(unsigned)(c->mtrr_cap&255);i++){
        U b=0,s=0;int e=interval(c,i,&b,&s);if(e<0)return -1;if(e)continue;
        U edge[2]={b,b+s};
        for(unsigned j=0;j<2;j++)if(edge[j]>begin&&edge[j]<end){
            if(mtrr_type(c,edge[j],&t)||t!=expected||mtrr_type(c,edge[j]-1,&t)||t!=expected)return -1;
        }
    }
    return 0;
}
int MW_NVME_ABI mw_nvme_mapping(const MwNvmeCpu *c,MwNvmeTableRead read,void *ctx,U a,MwNvmeMapping *out){
    if(!c||!read||!out||c->maxphy<36||c->maxphy>52||(c->flags&3)!=3||
       (c->mtrr_cap&255)>MW_NVME_MTRRS||a>=(UINT64_C(1)<<47)||
       !(c->cr0&(UINT64_C(1)<<31))||(c->cr0&((UINT64_C(1)<<30)|(UINT64_C(1)<<29)))||
       !(c->cr4&32)||(c->cr4&(4096|MW_NVME_ACCESS_MODE_MASK))||(c->efer&1280)!=1280)return -1;
    U pm=address_mask(c),mask=pm&~UINT64_C(4095),table=c->cr3&mask;
    if(!table||(c->cr3&~(pm|4095)))return -1;
    unsigned rw=1;MwNvmeMapping z={0};
    for(unsigned level=4;level;level--){
        U entry=0,index=(a>>(12+9*(level-1)))&511;
        if(read(ctx,table+index*8,&entry)||!(entry&1)||(entry&(UINT64_C(0x000ffffffffff000)&~pm))||
           ((entry>>63)&&!(c->efer&2048)))return -1;
        rw&=(unsigned)((entry>>1)&1);
        if(level==4&&(entry&128))return -1;
        int leaf=level==1||((level==3||level==2)&&(entry&128));
        if(!leaf){table=entry&mask;if(!table)return -1;continue;}
        if(level==3&&!(c->flags&4))return -1;
        U size=UINT64_C(1)<<(12+9*(level-1));
        if(level>1&&(entry&((size-1)&~UINT64_C(8191))))return -1;
        z.physical=(entry&mask&~(size-1))|(a&(size-1));z.page_bytes=size;z.leaf_entry=entry;z.writable=rw;
        z.pat_index=(unsigned)(((entry>>(level==1?7:12))&1)*4+((entry>>4)&1)*2+((entry>>3)&1));
        z.pat_type=(unsigned)((c->pat>>(z.pat_index*8))&255);
        if(mtrr_type(c,z.physical,&z.mtrr_type))return -1;
        /* Deliberately support only these two PAT entries. In particular,
         * MTRR UC plus PAT WC is WC in the current table, NOT universally UC. */
        if(z.pat_type==0)z.effective_type=0;
        else if(z.pat_type==6){
            if(size>4096&&uniform_leaf(c,z.physical&~(size-1),size,z.mtrr_type))return -1;
            z.effective_type=z.mtrr_type;
        }else return -1;
        *out=z;return 0;
    }
    return -1;
}
int MW_NVME_ABI mw_nvme_identity_range(const MwNvmeCpu *c,MwNvmeTableRead read,void *ctx,U a,U bytes,unsigned type){
    if(!bytes||bytes>(UINT64_C(1)<<20)||bytes>UINT64_MAX-a||(type!=0&&type!=6))return -1;
    U end=a+bytes;
    while(a<end){
        MwNvmeMapping m;if(mw_nvme_mapping(c,read,ctx,a,&m)||m.physical!=a||!m.writable||m.effective_type!=type)return -1;
        U n=4096-(a&4095);if(n>end-a)n=end-a;a+=n;
    }
    return 0;
}
