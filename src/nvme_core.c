/* SPDX-License-Identifier: Apache-2.0
 * Single controller, serial by default; optional direct-slot waves. 4K/512-LBA.
 * Interface facts: directly read NVMe1.4c clauses cited in the source contract.
 * No copied controller implementation; source/emulator observations are not
 * physical conformance or a general DMA/IOMMU/memory-type guarantee.
 */
#include "nvme_core.h"
#include "bulk_memory.h"
typedef uint64_t U;typedef uint8_t B;
#define CAP 0u
#define VS 8u
#define INTMS 0x0cu
#define CC 0x14u
#define CSTS 0x1cu
#define AQA 0x24u
#define ASQ 0x28u
#define ACQ 0x30u
static void zero(void *p,U n){mw_bulk_zero(p,n);}
static void copy(void *d,const void *s,U n){mw_bulk_copy(d,s,n);}
static uint32_t r32(MwNvme *c,uint32_t o){return c->ops.read32(c->ops.context,o);}
static void w32(MwNvme *c,uint32_t o,uint32_t v){c->ops.write32(c->ops.context,o,v);}
static void order(MwNvme *c){c->ops.order(c->ops.context);}
static U address(const void *p){return (U)(uintptr_t)p;}
static void w64(MwNvme *c,uint32_t o,U v){w32(c,o,(uint32_t)v);w32(c,o+4,(uint32_t)(v>>32));}
static uint16_t le16(const B *p){return (uint16_t)(p[0]|((uint16_t)p[1]<<8));}
static U le64(const B *p){U v=0;for(unsigned i=0;i<8;i++)v|=(U)p[i]<<(i*8);return v;}
static int bad(MwNvme *c,int e){c->failed=1;return e;}
static int wait_ready(MwNvme *c,unsigned ready){
    U start=c->ops.ticks(c->ops.context);
    for(;;){
        uint32_t s=r32(c,CSTS);
        if((s&1u)==ready)return 0;
        if(s&2u)return bad(c,MW_NVM_FATAL);
        if(c->ops.ticks(c->ops.context)-start>=c->reset_ticks)return bad(c,MW_NVM_TIMEOUT);
        __asm__ volatile("pause":::"memory");
    }
}
int MW_NVM_ABI mw_nvme_quiesce(MwNvme *c){
    if(!c||!c->ops.read32||!c->ops.write32||!c->ops.ticks||!c->reset_ticks)return MW_NVM_ARGUMENT;
    uint32_t cc=r32(c,CC);int e;
    if(cc&1u){
        /* Do not clear EN during an uncompleted enabling transition. */
        if((e=wait_ready(c,1)))return e;
        w32(c,CC,cc&~1u);
    }
    if((e=wait_ready(c,0)))return e;
    c->dma_pinned=c->outstanding=c->initialized=0;return 0;
}
static uint32_t doorbell(const MwNvme *c,unsigned q,unsigned completion){return 0x1000u+(2u*q+completion)*c->doorbell_step;}
static int command(MwNvme *c,unsigned q,uint32_t words[16],uint32_t *result){
    if(c->failed||c->outstanding||q>1)return MW_NVM_STATE;
    MwNvmeQueue *a=&c->queues[q];uint16_t cid=a->next_cid;
    if(cid==0xffffu)cid=0;
    a->next_cid=(uint16_t)(cid+1u);words[0]=(words[0]&0xffffu)|((uint32_t)cid<<16);
    copy(a->sq+(U)a->tail*16,words,64);order(c);
    a->tail=(uint16_t)((a->tail+1)%MW_NVM_DEPTH);
    c->outstanding=1;c->last_cid=cid;c->last_sq=(uint16_t)q;a->submitted++;
    w32(c,doorbell(c,q,0),a->tail);
    U start=c->ops.ticks(c->ops.context);
    for(;;){
        volatile MwNvmeCompletion *at=&a->cq[a->head];uint16_t status=at->status;
        if((status&1u)==a->phase){
            order(c);uint16_t sq=at->sq_id,got=at->cid,head=at->sq_head;
            uint32_t value=at->result;c->last_status=status;
            if(sq!=q||got!=cid||head>=MW_NVM_DEPTH)return bad(c,MW_NVM_COMPLETION);
            c->outstanding=0;a->completed++;
            a->head++;if(a->head==MW_NVM_DEPTH){a->head=0;a->phase^=1u;}
            order(c);w32(c,doorbell(c,q,1),a->head);
            if(status>>1)return bad(c,MW_NVM_COMPLETION);
            if(result)*result=value;
            return 0;
        }
        /* A wrong phase means not yet produced, not a completion error. */
        if(r32(c,CSTS)&2u)return bad(c,MW_NVM_FATAL);
        if(c->ops.ticks(c->ops.context)-start>=c->command_ticks)return bad(c,MW_NVM_TIMEOUT);
        __asm__ volatile("pause":::"memory");
    }
}
static int admin(MwNvme *c,uint32_t opcode,uint32_t nsid,U ptr,uint32_t d10,uint32_t d11,uint32_t *result){
    uint32_t w[16]={0};w[0]=opcode;w[1]=nsid;w[6]=(uint32_t)ptr;w[7]=(uint32_t)(ptr>>32);w[10]=d10;w[11]=d11;
    return command(c,0,w,result);
}
int MW_NVM_ABI mw_nvme_open(MwNvme *c,const MwNvmeOps *ops,void *arena,U bytes,U logical){
    if(!c||!ops||!ops->read32||!ops->write32||!ops->ticks||!ops->order||!ops->quiet_pci||
       !ops->ticks_per_ms||ops->ticks_per_ms>UINT64_MAX/30000u||!arena||(address(arena)&4095u)||
       bytes<MW_NVM_ARENA_BYTES||bytes>UINT64_MAX-address(arena)||!logical||c->dma_pinned||c->initialized)return MW_NVM_ARGUMENT;
    zero(c,sizeof(*c));c->ops=*ops;c->arena=arena;c->logical_bytes=logical;
    c->cap=(U)r32(c,CAP)|((U)r32(c,CAP+4)<<32);c->version=r32(c,VS);
    if(c->version!=0x00010400u||(c->cap&65535u)<MW_NVM_DEPTH-1||!(c->cap&(UINT64_C(1)<<16))||
       !(c->cap&(UINT64_C(1)<<37))||((c->cap>>48)&15))return bad(c,MW_NVM_PROFILE);
    unsigned stride=(unsigned)((c->cap>>32)&15);c->doorbell_step=4u<<stride;
    if(0x1000u+3u*c->doorbell_step+4u>ops->bar_bytes)return bad(c,MW_NVM_PROFILE);
    U units=(c->cap>>24)&255u;if(!units)units=1; /* explicit bounded-profile floor,500ms */
    U reset_ms=units*500u;
    if(ops->ticks_per_ms>UINT64_MAX/reset_ms)return bad(c,MW_NVM_PROFILE);
    c->reset_ticks=reset_ms*ops->ticks_per_ms;c->command_ticks=30000u*ops->ticks_per_ms;
    if(ops->quiet_pci(ops->context))return bad(c,MW_NVM_PROFILE);
    int e=mw_nvme_quiesce(c);if(e)return e;
    /* No owned queue byte/base is written until old RDY0 has been observed. */
    zero(arena,MW_NVM_ARENA_BYTES);
    c->queues[0].sq=(uint32_t*)c->arena;c->queues[0].cq=(volatile MwNvmeCompletion*)(c->arena+MW_NVM_PAGE);
    c->queues[1].sq=(uint32_t*)(c->arena+2u*MW_NVM_PAGE);c->queues[1].cq=(volatile MwNvmeCompletion*)(c->arena+3u*MW_NVM_PAGE);
    for(unsigned q=0;q<2;q++){c->queues[q].phase=1;c->queues[q].next_cid=1;}
    c->identify=c->arena+4u*MW_NVM_PAGE;c->prps=c->arena+5u*MW_NVM_PAGE;c->bounce=c->arena+6u*MW_NVM_PAGE;
    c->stage=c->bounce+MW_NVM_BOUNCE_BYTES;c->failed=0;
    w32(c,INTMS,0xffffffffu);w32(c,AQA,((MW_NVM_DEPTH-1u)<<16)|(MW_NVM_DEPTH-1u));
    w64(c,ASQ,address(c->queues[0].sq));w64(c,ACQ,address((const void*)c->queues[0].cq));order(c);
    c->dma_pinned=1;w32(c,CC,(6u<<16)|(4u<<20)|1u);
    if((e=wait_ready(c,1)))return e;
    w32(c,INTMS,0xffffffffu); /* reset does not preserve controller masks */
    zero(c->identify,MW_NVM_PAGE);
    if((e=admin(c,6,0,address(c->identify),1,0,0)))return e;
    if((c->identify[512]&15)>6||(c->identify[512]>>4)<6||
       (c->identify[513]&15)>4||(c->identify[513]>>4)<4)return bad(c,MW_NVM_PROFILE);
    c->mdts=c->identify[77];U limit=UINT64_MAX;
    if(c->mdts&&c->mdts+12u<64)limit=UINT64_C(1)<<(c->mdts+12u); /* MPSMIN is required0 */
    c->max_transfer=(uint32_t)((limit<MW_NVM_BOUNCE_BYTES?limit:MW_NVM_BOUNCE_BYTES)&~UINT64_C(511));
    if(!c->max_transfer)return bad(c,MW_NVM_PROFILE);
    zero(c->identify,MW_NVM_PAGE);
    if((e=admin(c,6,1,address(c->identify),0,0,0)))return e;
    unsigned format=c->identify[26]&15u;
    if((c->identify[26]&0xf0u)||format>c->identify[25]||le16(c->identify+128u+format*4u)||
       c->identify[130u+format*4u]!=9||(c->identify[29]&7u))return bad(c,MW_NVM_PROFILE);
    c->namespace_blocks=le64(c->identify);
    if(!c->namespace_blocks||c->namespace_blocks>UINT64_MAX/512u)return bad(c,MW_NVM_PROFILE);
    c->namespace_bytes=c->namespace_blocks*512u;
    if(logical>c->namespace_bytes)return bad(c,MW_NVM_PROFILE);
    uint32_t allocated=0;if((e=admin(c,9,0,0,7,0,&allocated)))return e;c->allocated_queues=allocated;
    if((e=admin(c,5,0,address((const void*)c->queues[1].cq),((MW_NVM_DEPTH-1u)<<16)|1u,1u,0)))return e;
    if((e=admin(c,1,0,address(c->queues[1].sq),((MW_NVM_DEPTH-1u)<<16)|1u,(1u<<16)|1u,0)))return e;
    c->initialized=1;return 0;
}
static inline void read_words(MwNvme *c,uint32_t w[16],U lba,B *target,uint32_t transfer,unsigned index){
    U first=address(target);
    w[0]=2;w[1]=1;w[6]=(uint32_t)first;w[7]=(uint32_t)(first>>32);
    if(transfer>MW_NVM_PAGE){
        U second=first+MW_NVM_PAGE;
        if(transfer>2u*MW_NVM_PAGE){
            U *list=(U*)(index?c->bounce+(index-1)*MW_NVM_PAGE:c->prps);
            unsigned pages=(transfer-1u)/MW_NVM_PAGE;
            for(unsigned i=0;i<pages;i++)list[i]=first+(i+1u)*MW_NVM_PAGE;
            second=address(list);
        }
        w[8]=(uint32_t)second;w[9]=(uint32_t)(second>>32);
    }
    w[10]=(uint32_t)lba;w[11]=(uint32_t)(lba>>32);w[12]=(transfer>>9)-1u;
}
static int read_sectors(MwNvme *c,U lba,B *target,uint32_t transfer){
    U blocks=transfer>>9;
    if(lba>=c->namespace_blocks||blocks>c->namespace_blocks-lba)return bad(c,MW_NVM_RANGE);
    uint32_t w[16]={0};read_words(c,w,lba,target,transfer,0);
    c->read_commands++;c->dma_bytes+=transfer;
    int e=command(c,1,w,0);
    return e;
}
int MW_NVM_ABI mw_nvme_read(MwNvme *c,U off,void *dst,U bytes){
    int admission=mw_nvme_read_admit(c,off,dst,bytes);if(admission)return admission;
    U done=0;c->read_requests++;
    while(done<bytes){
        U at=off+done,within=at&511u,amount=bytes-done,capacity=c->max_transfer-within;
        if(amount>capacity)amount=capacity;
        uint32_t transfer=(uint32_t)((within+amount+511u)&~UINT64_C(511));
        int e=read_sectors(c,at>>9,c->bounce,transfer);
        if(e)return e;
        copy(c->stage+done,c->bounce+within,amount);done+=amount;
    }
    copy(dst,c->stage,bytes);c->published_bytes+=bytes;
    return 0;
}
#ifdef MW_NVM_WAVE
/* One empty queue on entry. Gate, up and down never share a wave. Reading
 * CQEs in ring order does not imply that commands completed in SQ order. */
static int read_wave(MwNvme *c,U lba,B *target,U bytes,U limit){
    MwNvmeQueue *a=&c->queues[1];
    uint16_t ids[MW_NVM_WAVE];unsigned count=0;
    for(U pos=0;pos<bytes;pos+=limit){
        uint32_t n=(uint32_t)(bytes-pos<limit?bytes-pos:limit);
        uint32_t w[16]={0};read_words(c,w,lba+(pos>>9),target+pos,n,count);
        if(a->next_cid==0xffffu)a->next_cid=0;
        ids[count++]=a->next_cid++;
        w[0]|=(uint32_t)ids[count-1]<<16;
        copy(a->sq+(U)a->tail*16,w,64);
        a->tail=(uint16_t)((a->tail+1)%MW_NVM_DEPTH);
    }
    c->read_commands+=count;c->dma_bytes+=bytes;a->submitted+=count;
    c->last_sq=1;c->last_cid=ids[count-1];c->outstanding=(B)count;
    order(c);
    U start=c->ops.ticks(c->ops.context);
    w32(c,doorbell(c,1,0),a->tail);
    while(c->outstanding){
        volatile MwNvmeCompletion *at=&a->cq[a->head];
        uint16_t status=at->status;
        if((status&1u)!=a->phase){
            if(r32(c,CSTS)&2u)return bad(c,MW_NVM_FATAL);
            if(c->ops.ticks(c->ops.context)-start>=c->command_ticks)return bad(c,MW_NVM_TIMEOUT);
            __asm__ volatile("pause":::"memory");
            continue;
        }
        order(c);
        uint16_t got=at->cid;c->last_status=status;
        unsigned i=0;while(i<count&&ids[i]!=got)i++;
        if(i==count||got==0xffffu||at->sq_id!=1||at->sq_head>=MW_NVM_DEPTH)
            return bad(c,MW_NVM_COMPLETION);
        ids[i]=0xffffu;c->outstanding--;a->completed++;
        if(++a->head==MW_NVM_DEPTH){a->head=0;a->phase^=1u;}
        if(status>>1)return bad(c,MW_NVM_COMPLETION);
    }
    order(c);w32(c,doorbell(c,1,1),a->head);
    return 0;
}
#endif
#ifdef MW_STREAM_DIRECT_SLOTS
int MW_NVM_ABI mw_nvme_read_slot(MwNvme *c,U off,void *region,U region_bytes,U bytes){
    int admission=mw_nvme_read_admit(c,off,region,bytes);if(admission)return admission;
    U at=address(region),arena=address(c->arena),owner=address(c);
    if((at&(MW_NVM_PAGE-1u))||region_bytes!=mw_nvme_slot_bytes(bytes)||region_bytes>UINT64_MAX-at||
       (at<arena+MW_NVM_ARENA_BYTES&&at+region_bytes>arena)||
       (at<owner+sizeof *c&&at+region_bytes>owner))return MW_NVM_ARGUMENT;
    U limit=c->max_transfer;
    if(!c->dma_pinned||!limit||limit>MW_NVM_BOUNCE_BYTES||(limit&(MW_NVM_PAGE-1u)))return MW_NVM_STATE;
    limit=mw_nvme_slot_limit(c);
    /* A full chunk advances by whole pages. Only the last can be shorter. */
    U transfer=(bytes+(off&511u)+511u)&~UINT64_C(511);
    U lba=off>>9;
#ifdef MW_NVM_WAVE
    if(lba>=c->namespace_blocks||(transfer>>9)>c->namespace_blocks-lba)return bad(c,MW_NVM_RANGE);
#endif
    c->read_requests++;
    for(U done=0;done<transfer;){
#ifdef MW_NVM_WAVE
        U chunk=transfer-done<MW_NVM_WAVE*limit?transfer-done:MW_NVM_WAVE*limit;
        int e=read_wave(c,lba+(done>>9),(B*)region+done,chunk,limit);
#else
        uint32_t chunk=(uint32_t)(transfer-done<limit?transfer-done:limit);
        int e=read_sectors(c,lba+(done>>9),(B*)region+done,chunk);
#endif
        if(e)return e;
        done+=chunk;
    }
    c->published_bytes+=bytes; /* logical read accounting; slot is still private */
    return 0;
}
#endif
