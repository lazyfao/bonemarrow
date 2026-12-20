/* SPDX-License-Identifier: Apache-2.0
 * Actual original controller core with a synthetic DMA device/clock/config.
 * Ordering-event checks witness the callback protocol, not hardware fences.
 * No privileged instruction, firmware, model file or storage device is used.
 */
#include "nvme_core.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef uint64_t U;typedef uint8_t B;
enum { QSIZE=3 };
_Static_assert(MW_NVM_DEPTH==QSIZE+1,"wire queue size");
enum { HEALTHY,QUIET_ERROR,RESET_TIMEOUT,ENABLE_TIMEOUT,CTRL_ERROR,NS_ERROR,
       BAD_SQES,BAD_LBA,BAD_CAPACITY,READ_ERROR,READ_TIMEOUT,WRONG_CID,WRONG_SQ,
       WRONG_HEAD,FATAL_WAIT,DELAY_PHASE,SMALL_MDTS,ZERO_MDTS,MID_MDTS,HUGE_MDTS,STOP_TIMEOUT,BAD_VS,BAD_CAP,
       WIDE_STRIDE,HIGH_TO,BAD_CQES,BAD_METADATA,BAD_FORMAT_INDEX,BAD_EXTENDED,
       BAD_DPS,BAD_EMPTY_NS,BAD_NS_OVERFLOW,FIRST_READ_ERROR,LAST_READ_ERROR,LAST_READ_TIMEOUT,
       REVERSE_CQ,DUPLICATE_CID,PARTIAL_CQ,FINAL_DUPLICATE,FINAL_ERROR,FINAL_MISSING,LATE_DMA };
typedef struct {
    MwNvme c;B *arena;uint32_t r[8192/4];U tick,logical,namespace_blocks,fail_end,last_read_end;
    U sq[2],cq[2];unsigned sq_head[2],cq_tail[2],phase[2],cq_head[2],occupied[2];
    unsigned mode,quiet,resets,queue_writes,enabled,orders,commands[2],reads,stride;
    unsigned set_queues,created_cq,created_sq,prp_single,prp_double,prp_list;
    unsigned pending,pending_q,pending_error,pending_cid,pending_head,phase_polls;
    unsigned transition,target,transition_polls,transition_delay,quiescent_observed;
    unsigned register_reads,register_writes,queue_baseline,submit_order[2],ack_order[2];
#ifdef MW_STREAM_DIRECT_SLOTS
    B *direct;
    U direct_start,direct_next,direct_end;
    int addresses_only;
    unsigned waves,acks,index;
    U delayed_target;
#endif
} Device;
static unsigned purposes;
#ifdef MW_STREAM_DIRECT_SLOTS
static unsigned slot_limit(unsigned mode){
    if(mode==SMALL_MDTS)return 8192;
#ifdef MW_STREAM_WIDE_SLOTS
    return mode==MID_MDTS?262144:524288;
#else
    return 131072;
#endif
}
#endif
static U ptr(const void *p){return (U)(uintptr_t)p;}
static U get64(const uint32_t *p){return (U)p[0]|((U)p[1]<<32);}
static void put64(B *p,U n){for(unsigned i=0;i<8;i++)p[i]=(B)(n>>(8*i));}
static B pattern(U n){return (B)((n*UINT64_C(1315423911))^(n>>8)^(n>>32));}
static void completion(Device *d,unsigned q,unsigned cid,unsigned head,unsigned error){
    assert(d->c.dma_pinned&&d->c.outstanding);
    assert(d->occupied[q]<MW_NVM_DEPTH);d->occupied[q]++;
    volatile MwNvmeCompletion *p=(volatile MwNvmeCompletion*)(uintptr_t)d->cq[q];p+=d->cq_tail[q];
    p->result=0;p->reserved=0;p->sq_head=(uint16_t)head;p->sq_id=(uint16_t)(q+(d->mode==WRONG_SQ&&q==1));
    p->cid=(uint16_t)(cid+(d->mode==WRONG_CID&&q==1));if(d->mode==WRONG_HEAD&&q==1)p->sq_head=MW_NVM_DEPTH;
    p->status=(uint16_t)((error<<1)|d->phase[q]);
    if(++d->cq_tail[q]==MW_NVM_DEPTH){d->cq_tail[q]=0;d->phase[q]^=1;}
}
static void dma(Device *d,U target,U source,unsigned n){
    assert(d->c.dma_pinned&&d->c.outstanding);
#ifdef MW_STREAM_DIRECT_SLOTS
    if(d->direct){
        assert(source>=d->direct_start&&source+n<=d->direct_end);
        assert(target==ptr(d->direct)+source-d->direct_start);
        if(d->addresses_only)return; /* full recorded schedule, not byte tests */
    }else
#endif
        assert(target>=ptr(d->arena)&&target+n<=ptr(d->arena)+MW_NVM_ARENA_BYTES);
    B *p=(B*)(uintptr_t)target;for(unsigned i=0;i<n;i++)p[i]=source+i<d->logical?pattern(source+i):0;
}
static void consume(Device *d,unsigned q,unsigned tail){
    assert(d->enabled&&d->quiet&&d->sq[q]&&d->cq[q]&&d->c.dma_pinned);
    assert(tail==(d->sq_head[q]+1)%MW_NVM_DEPTH);
    const uint32_t *w=(const uint32_t*)(uintptr_t)d->sq[q];w+=d->sq_head[q]*16;
    unsigned opcode=w[0]&255u,cid=w[0]>>16,error=0;assert(cid!=65535);d->commands[q]++;
    assert(!(w[0]&0xff00u));assert(!w[2]&&!w[3]&&!w[4]&&!w[5]);
    U p=get64(w+6);d->sq_head[q]=tail;
    if(!q){
        assert(!w[8]&&!w[9]&&!w[12]&&!w[13]&&!w[14]&&!w[15]);
        if(opcode==6){
            assert(p==ptr(d->arena+4u*MW_NVM_PAGE));B *id=(B*)(uintptr_t)p;memset(id,0,4096);
            if(w[10]==1){
                assert(!w[1]&&!w[11]);id[77]=d->mode==SMALL_MDTS?1:(d->mode==ZERO_MDTS?0:7);
                if(d->mode==MID_MDTS)id[77]=6;
                if(d->mode==HUGE_MDTS)id[77]=255;
                id[512]=d->mode==BAD_SQES?0x55:0x66;id[513]=d->mode==BAD_CQES?0x33:0x44;
                id[516]=1;error=d->mode==CTRL_ERROR?1:0;
            }else {
                assert(w[10]==0&&w[1]==1&&!w[11]);U blocks=d->namespace_blocks;
                if(d->mode==BAD_CAPACITY)blocks=1;
                if(d->mode==BAD_EMPTY_NS)blocks=0;
                if(d->mode==BAD_NS_OVERFLOW)blocks=UINT64_MAX/512u+1u;
                put64(id,blocks);put64(id+8,blocks);id[130]=d->mode==BAD_LBA?12:9;
                if(d->mode==BAD_METADATA)id[128]=1;
                if(d->mode==BAD_FORMAT_INDEX)id[26]=1;
                if(d->mode==BAD_EXTENDED)id[26]=16;
                if(d->mode==BAD_DPS)id[29]=1;
                error=d->mode==NS_ERROR?2:0;
            }
        }else if(opcode==9){assert(w[10]==7&&!w[11]&&!w[1]&&!p&&!d->created_cq);d->set_queues++;}
        else if(opcode==5){assert(d->set_queues==1&&!d->created_cq&&!w[1]);assert(w[10]==((QSIZE<<16)|1u)&&w[11]==1);d->cq[1]=p;d->created_cq=1;}
        else if(opcode==1){assert(d->created_cq&&!d->created_sq&&!w[1]);assert(w[10]==((QSIZE<<16)|1u)&&w[11]==((1u<<16)|1u));d->sq[1]=p;d->created_sq=1;}
        else assert(!"unapproved admin opcode");
    }else{
        assert(opcode==2&&w[1]==1&&d->created_sq);assert(!w[13]&&!w[14]&&!w[15]);assert(!(w[12]&0xffff0000u));
        unsigned n=((w[12]&65535u)+1)*512u;U lba=get64(w+10),source=lba*512u;
#ifdef MW_STREAM_DIRECT_SLOTS
        if(d->direct){
            U remain=d->direct_end-d->direct_next,limit=slot_limit(d->mode);
            assert(source==d->direct_next&&n==(remain<limit?remain:limit)&&!(p&4095));
            d->direct_next+=n;
            if(d->mode==LATE_DMA&&d->reads==QSIZE){
                assert(n==512&&!w[8]&&!w[9]&&source+512==d->direct_end);
                d->delayed_target=p;d->reads++;return; /* no completion */
            }
        }else
#endif
            assert(n<=128u*1024u&&p==ptr(d->arena+6u*MW_NVM_PAGE));
        /* Independent device geometry, never the driver's parsed field. */
        assert(lba<d->namespace_blocks&&n/512u<=d->namespace_blocks-lba);
        if(d->mode==SMALL_MDTS)assert(n<=8192);
        U second=get64(w+8);d->reads++;d->last_read_end=source+n;
        if(n<=4096){assert(!second);d->prp_single++;dma(d,p,source,n);}
        else if(n<=8192){assert(second==p+4096);d->prp_double++;dma(d,p,source,4096);dma(d,second,source+4096,n-4096);}
        else {
            unsigned page=5;
#ifdef MW_NVM_WAVE
            if(d->direct)page+=d->index;
#endif
            assert(second==ptr(d->arena+page*MW_NVM_PAGE));
            const U *list=(const U*)(uintptr_t)second;d->prp_list++;dma(d,p,source,4096);
            unsigned done=4096;
            for(unsigned i=0;done<n;i++){
                assert(list[i]==p+(i+1u)*4096u);unsigned z=n-done;if(z>4096)z=4096;
                dma(d,list[i],source+done,z);done+=z;
            }
        }
        if((d->mode==READ_ERROR&&d->reads==2)||(d->mode==FIRST_READ_ERROR&&d->reads==1)||
           (d->mode==LAST_READ_ERROR&&d->last_read_end==d->fail_end)){memset((void*)(uintptr_t)p,0x5a,n/2);error=1;}
        if(d->mode==READ_TIMEOUT||d->mode==FATAL_WAIT||(d->mode==PARTIAL_CQ&&d->reads==2)||
           (d->mode==LAST_READ_TIMEOUT&&d->last_read_end==d->fail_end))return;
        if(d->mode==FINAL_MISSING&&d->reads==QSIZE)return;
        if(d->mode==FINAL_ERROR&&d->reads==QSIZE)error=1;
        if(d->mode==DELAY_PHASE){
            volatile MwNvmeCompletion *t=(volatile MwNvmeCompletion*)(uintptr_t)d->cq[q];t+=d->cq_tail[q];t->cid=(uint16_t)(cid+9);t->status=(uint16_t)(d->phase[q]^1u);
            d->phase_polls=0;d->pending=1;d->pending_q=q;d->pending_error=error;d->pending_cid=cid;d->pending_head=tail;return;
        }
    }
    completion(d,q,cid,tail,error);
}
static void settle(Device *d){
    if(!d->transition)return;
#ifdef MW_NVM_WAVE
    if(!d->target&&d->delayed_target){
        assert(d->enabled&&d->c.failed&&!d->c.published_bytes);
        dma(d,d->delayed_target,d->direct_end-512,512);
        d->delayed_target=0;
    }
#endif
    if((d->target&&d->mode==ENABLE_TIMEOUT)||(!d->target&&(d->mode==RESET_TIMEOUT||d->mode==STOP_TIMEOUT)))return;
    if(++d->transition_polls<d->transition_delay)return;
    d->transition=0;d->r[0x1c/4]=d->target?1u:0u;
    if(!d->target){d->enabled=0;d->pending=0;d->r[0x0c/4]=0;d->occupied[0]=d->occupied[1]=0;}
}
static uint32_t MW_NVM_ABI read32(void *opaque,uint32_t off){
    Device *d=opaque;assert(off<8192&&!(off&3));d->register_reads++;
    if(off==0x1c)settle(d);
    if(off==0x1c&&!(d->r[off/4]&1u)&&!d->quiescent_observed){
        /* This read is the first observed RDY0 in this lifetime. */
        if(d->queue_writes==d->queue_baseline)for(unsigned i=0;i<64;i++)assert(d->arena[i]==0xa5);
        d->quiescent_observed=1;
    }
    if(off==0x1c&&d->mode==FATAL_WAIT&&d->reads)return d->r[off/4]|2u;
    if(off==0x1c&&d->pending&&++d->phase_polls==3){d->pending=0;completion(d,d->pending_q,d->pending_cid,d->pending_head,d->pending_error);}
    return d->r[off/4];
}
static void MW_NVM_ABI write32(void *opaque,uint32_t off,uint32_t value){
    Device *d=opaque;assert(off<8192&&!(off&3));d->register_writes++;
    if(off==0x14){
        if(!(value&1u)){
            assert(d->quiet&&(d->r[0x1c/4]&1u));d->resets++;
            d->transition=1;d->target=0;d->transition_polls=0;
        }else{
            assert(!(d->r[0x1c/4]&1u)&&d->quiescent_observed&&d->quiet&&d->r[0x24/4]==QSIZE*0x10001u&&value==0x460001u);
            assert(d->c.dma_pinned); /* pin BEFORE exposing queues to DMA */
            d->sq[0]=get64(d->r+0x28/4);d->cq[0]=get64(d->r+0x30/4);assert(d->sq[0]==ptr(d->arena)&&d->cq[0]==ptr(d->arena+4096));
            for(unsigned q=0;q<2;q++){d->sq_head[q]=d->cq_tail[q]=d->cq_head[q]=d->occupied[q]=0;d->phase[q]=1;d->submit_order[q]=d->ack_order[q]=0;}
            d->set_queues=d->created_cq=d->created_sq=0;d->enabled=1;
            d->transition=1;d->target=1;d->transition_polls=0;
        }
    }else if(off>=0x24&&off<=0x34){assert(!(d->r[0x1c/4]&1u)&&d->quiescent_observed);d->queue_writes++;}
    else if(off==0x0c){assert(d->quiet);}
    else if(off>=0x1000){
        assert((off-0x1000)%d->stride==0);unsigned index=(off-0x1000)/d->stride,q=index/2;assert(q<=1);
        if(!(index&1)){
            assert(d->orders>d->submit_order[q]&&d->orders>d->ack_order[q]);
            d->submit_order[q]=d->orders;
#ifdef MW_STREAM_DIRECT_SLOTS
            if(q&&d->direct)d->waves++;
#endif
#ifdef MW_NVM_WAVE
            if(q&&d->direct){
                unsigned first=d->cq_tail[q],count=(value+MW_NVM_DEPTH-d->sq_head[q])%MW_NVM_DEPTH;
                U limit=slot_limit(d->mode),left=(d->direct_end-d->direct_next+limit-1)/limit;
                assert(value<MW_NVM_DEPTH&&count==(left<QSIZE?left:QSIZE));
                assert(count&&count==d->c.outstanding&&!d->occupied[q]);
                /* Read the PRPs only after the entire SQ wave has been written. */
                for(d->index=0;d->index<count;d->index++)consume(d,q,(d->sq_head[q]+1)%MW_NVM_DEPTH);
                volatile MwNvmeCompletion *cq=d->c.queues[q].cq;
                if(d->mode==REVERSE_CQ){
                    for(unsigned i=0;i<count/2;i++){
                        unsigned a=(first+i)%MW_NVM_DEPTH,b=(first+count-1-i)%MW_NVM_DEPTH;
                        uint16_t cid=cq[a].cid;cq[a].cid=cq[b].cid;cq[b].cid=cid;
                    }
                    for(unsigned i=0;i<count;i++)cq[(first+i)%MW_NVM_DEPTH].sq_head=(uint16_t)value;
                }
                if(d->mode==DUPLICATE_CID||d->mode==FINAL_DUPLICATE){
                    assert(count==QSIZE);
                    unsigned i=d->mode==FINAL_DUPLICATE?count-1:1;
                    cq[(first+i)%MW_NVM_DEPTH].cid=cq[first].cid;
                }
            }else
#endif
            consume(d,q,value);
        }
        else {
            assert(value<MW_NVM_DEPTH);unsigned released=(value+MW_NVM_DEPTH-d->cq_head[q])%MW_NVM_DEPTH;
            if(!released&&d->occupied[q]==MW_NVM_DEPTH)released=MW_NVM_DEPTH;
            assert(released&&released<=d->occupied[q]);
#ifdef MW_STREAM_DIRECT_SLOTS
            if(q&&d->direct){assert(released==d->occupied[q]);d->acks++;}
#endif
            assert(d->orders>=d->submit_order[q]+2); /* acquire then head publication */
            d->occupied[q]-=released;d->cq_head[q]=value;d->ack_order[q]=d->orders;
        }
        return;
    }else assert(!"unapproved MMIO write");
    d->r[off/4]=value;
}
static U MW_NVM_ABI ticks(void *opaque){Device *d=opaque;return d->tick++;}
static void MW_NVM_ABI order(void *opaque){Device *d=opaque;d->orders++;}
static int MW_NVM_ABI quiet(void *opaque){
    Device *d=opaque;assert(!d->c.dma_pinned&&!d->c.initialized);d->quiet++;
    d->queue_baseline=d->queue_writes;d->quiescent_observed=0;
    return d->mode==QUIET_ERROR?-1:0;
}
static void setup(Device *d,unsigned mode){
    memset(d,0,sizeof(*d));d->mode=mode;d->logical=UINT64_C(22016023168);d->namespace_blocks=(d->logical+511)/512;
    d->stride=mode==WIDE_STRIDE?8:4;d->transition_delay=1;
    d->arena=aligned_alloc(4096,MW_NVM_ARENA_BYTES);assert(d->arena);memset(d->arena,0xa5,MW_NVM_ARENA_BYTES);
    U cap=UINT64_C(0x004008200f0107ff);if(mode==WIDE_STRIDE)cap|=UINT64_C(1)<<32;
    if(mode==HIGH_TO)cap=(cap&~(UINT64_C(255)<<24))|(UINT64_C(255)<<24);
    d->r[0]=(uint32_t)cap;d->r[1]=(uint32_t)(cap>>32);if(mode==BAD_CAP)d->r[0]&=~65535u;
    d->r[2]=mode==BAD_VS?0x10300u:0x10400u;d->r[0x14/4]=0x460001;d->r[0x1c/4]=1;
}
static int open_device(Device *d){MwNvmeOps ops={d,read32,write32,ticks,order,quiet,1,8192};return mw_nvme_open(&d->c,&ops,d->arena,MW_NVM_ARENA_BYTES,d->logical);}
static void destroy(Device *d){
    /* Only a new successful quiesce/observed RDY0 releases a pinned arena. */
    if(d->c.dma_pinned||d->transition){unsigned mode=d->mode;d->mode=HEALTHY;int e=mw_nvme_quiesce(&d->c);assert(!e&&!d->c.dma_pinned);d->mode=mode;}
    free(d->arena);
}
static void read_match(Device *d,U at,unsigned n){
    B *out=malloc((size_t)n+16);assert(out);memset(out,0xcc,(size_t)n+16);assert(!mw_nvme_read(&d->c,at,out+3,n));
    for(unsigned i=0;i<n;i++)assert(out[i+3]==pattern(at+i));
    for(unsigned i=0;i<3;i++)assert(out[i]==0xcc);
    for(unsigned i=n+3;i<n+16;i++)assert(out[i]==0xcc);
    free(out);
}
static void healthy(unsigned mode){
    Device d;setup(&d,mode);assert(!open_device(&d));assert(d.resets==1&&d.set_queues==1&&d.created_cq&&d.created_sq&&d.queue_writes==5);
    assert(d.c.namespace_blocks==d.namespace_blocks&&d.c.namespace_bytes==d.logical+384&&d.c.initialized&&d.c.dma_pinned);
    if(mode==HIGH_TO)assert(d.c.reset_ticks==127500);
    read_match(&d,0,16);read_match(&d,UINT64_C(0x100000003),4099);read_match(&d,UINT64_C(0x4000001ff),MW_NVM_MAX_READ);
    read_match(&d,d.logical-128,128);read_match(&d,d.logical-1,1);read_match(&d,4097,8191);read_match(&d,4096,4096);
    for(unsigned i=0;i<12;i++)read_match(&d,17+i*8192u,512);
    d.c.queues[1].next_cid=65535;read_match(&d,77,600);assert(d.c.last_cid==0);
    assert(d.prp_single&&d.prp_double);if(mode!=SMALL_MDTS)assert(d.prp_list);
    unsigned reads=d.reads;B b[16];memset(b,0x77,sizeof(b));U requests=d.c.read_requests;
    assert(mw_nvme_read(&d.c,d.logical,b,1)==MW_NVM_RANGE);assert(mw_nvme_read(&d.c,UINT64_MAX-3,b,8)==MW_NVM_RANGE);
    assert(mw_nvme_read(&d.c,0,b,MW_NVM_MAX_READ+1u)==MW_NVM_RANGE);assert(mw_nvme_read(&d.c,0,d.arena+1,1)==MW_NVM_ARGUMENT);
    assert(d.reads==reads&&d.c.read_requests==requests&&!d.c.failed);for(unsigned i=0;i<16;i++)assert(b[i]==0x77);
    assert(!mw_nvme_quiesce(&d.c)&&!d.c.dma_pinned&&!d.c.initialized);assert(mw_nvme_read(&d.c,0,b,1)==MW_NVM_STATE);
    destroy(&d);purposes++;
}
static void open_failure(unsigned mode){
    Device d;setup(&d,mode);int e=open_device(&d);assert(e<0&&!d.c.initialized);
    if(mode==RESET_TIMEOUT){assert(d.queue_writes==0&&!d.enabled);for(unsigned i=0;i<64;i++)assert(d.arena[i]==0xa5);}
    if(mode==BAD_VS||mode==BAD_CAP||mode==QUIET_ERROR)assert(d.queue_writes==0&&!d.enabled);
    if(mode==ENABLE_TIMEOUT)assert(d.c.dma_pinned&&d.c.failed);
    destroy(&d);purposes++;
}
static void read_failure(unsigned mode){
    Device d;setup(&d,HEALTHY);assert(!open_device(&d));d.mode=mode;
    U at=UINT64_C(0x100000003);d.fail_end=(at+MW_NVM_MAX_READ+511u)&~UINT64_C(511);
    B *out=malloc(MW_NVM_MAX_READ);assert(out);memset(out,0x73,MW_NVM_MAX_READ);
    int e=mw_nvme_read(&d.c,at,out,MW_NVM_MAX_READ);assert(e<0&&d.c.failed&&d.c.dma_pinned);
    if(mode==FIRST_READ_ERROR)assert(d.reads==1);
    if(mode==LAST_READ_ERROR)assert(d.last_read_end==d.fail_end&&d.reads>2);
    for(unsigned i=0;i<MW_NVM_MAX_READ;i++)assert(out[i]==0x73);
    unsigned reads=d.reads;assert(mw_nvme_read(&d.c,0,out,1)==MW_NVM_STATE&&d.reads==reads);
    d.mode=STOP_TIMEOUT;assert(mw_nvme_quiesce(&d.c)==MW_NVM_TIMEOUT&&d.c.dma_pinned);
    d.mode=HEALTHY;assert(!mw_nvme_quiesce(&d.c)&&!d.c.outstanding&&!d.c.dma_pinned);free(out);destroy(&d);purposes++;
}
static void reuse_and_live_admission(void){
    Device d;setup(&d,HEALTHY);assert(!open_device(&d));
    unsigned reads=d.register_reads,writes=d.register_writes;U arena=ptr(d.arena);
    MwNvme saved=d.c;assert(open_device(&d)==MW_NVM_ARGUMENT);
    assert(!memcmp(&saved,&d.c,sizeof(saved))&&reads==d.register_reads&&writes==d.register_writes&&ptr(d.arena)==arena);
    assert(!mw_nvme_quiesce(&d.c));memset(d.arena,0xa5,MW_NVM_ARENA_BYTES);
    assert(!open_device(&d)&&d.quiet==2);read_match(&d,4095,8194);destroy(&d);purposes++;
}
static void initial_transition(unsigned target){
    Device d;setup(&d,HEALTHY);d.transition=1;d.target=target;d.transition_delay=3;
    d.r[0x14/4]=target?0x460001u:0x460000u;d.r[0x1c/4]=target?0u:1u;
    assert(!open_device(&d)&&d.resets==(target?1u:0u));read_match(&d,37,8192);destroy(&d);purposes++;
}
static void timer_overflow(void){
    Device d;setup(&d,HIGH_TO);MwNvmeOps ops={&d,read32,write32,ticks,order,quiet,UINT64_MAX/30000u,8192};
    assert(mw_nvme_open(&d.c,&ops,d.arena,MW_NVM_ARENA_BYTES,d.logical)==MW_NVM_PROFILE);
    assert(!d.quiet&&!d.register_writes&&!d.c.dma_pinned);destroy(&d);purposes++;
}
#ifdef MW_STREAM_DIRECT_SLOTS
static void direct_match(Device *d,U off,U n){
    /* Separate pages on either side witness an adjacent role/slot. */
    U region=((n+511+4095)/4096)*4096;
    B *mem=aligned_alloc(4096,region+8192);assert(mem);
    memset(mem,0xcc,region+8192);
    U transfer=((off%512+n+511)/512)*512;
    d->direct=mem+4096;d->direct_next=d->direct_start=off/512*512;
    d->direct_end=d->direct_start+transfer;
    MwNvme *c=&d->c;U commands=c->read_commands,bytes=c->dma_bytes,requests=c->read_requests,published=c->published_bytes;
    unsigned waves=d->waves;
    unsigned initial_cid=c->queues[1].next_cid;
    assert(!mw_nvme_read_slot(c,off,d->direct,region,n));
    assert(c->last_cid==(initial_cid+c->read_commands-commands-1)%65535u);
    assert(d->direct_next==d->direct_end&&c->dma_bytes-bytes==transfer&&c->published_bytes-published==n);
    U limit=slot_limit(d->mode);
    assert(c->read_requests==requests+1&&c->read_commands-commands==(transfer+limit-1)/limit);
    assert(c->queues[1].submitted==c->queues[1].completed&&!c->outstanding&&d->acks==d->waves);
#ifdef MW_NVM_WAVE
    assert(d->waves-waves==(transfer+QSIZE*limit-1)/(QSIZE*limit));
#else
    assert(d->waves-waves==c->read_commands-commands);
#endif
    for(U i=0;i<transfer;i++){
        U from=d->direct_start+i;
        assert(d->direct[i]==(from<d->logical?pattern(from):0));
    }
    for(U i=0;i<4096;i++)assert(mem[i]==0xcc);
    for(U i=transfer;i<region+4096;i++)assert(d->direct[i]==0xcc);
    free(mem);d->direct=NULL;
    /* Same sectors, but staged requests must still fit the bounce buffer. */
    U staged=d->mode==SMALL_MDTS?8192:131072;
    assert(c->max_transfer==staged);bytes=c->dma_bytes-bytes;
    U before=c->read_commands,dma_before=c->dma_bytes;
    read_match(d,off,(unsigned)n);
    assert(c->read_commands-before==(transfer+staged-1)/staged&&c->dma_bytes-dma_before==bytes);
}
static void direct_reads(unsigned mode){
    Device d;setup(&d,mode);assert(!open_device(&d));
    B *region=aligned_alloc(4096,4096);assert(region);memset(region,0xa5,4096);
    MwNvme *c=&d.c;MwNvme saved=*c;
    assert(mw_nvme_read_slot(c,1,region+1,4096,1)==MW_NVM_ARGUMENT);
    assert(mw_nvme_read_slot(c,1,region,4096,4096)==MW_NVM_ARGUMENT);
    assert(mw_nvme_read_slot(c,1,region,8192,1)==MW_NVM_ARGUMENT);
    assert(mw_nvme_read_slot(c,1,d.arena,4096,1)==MW_NVM_ARGUMENT);
    assert(mw_nvme_read_slot(c,1,(void*)(ptr(c)&~UINT64_C(4095)),4096,1)==MW_NVM_ARGUMENT);
    assert(mw_nvme_read_slot(c,1,(void*)(UINT64_MAX&~UINT64_C(4095)),4096,1)==MW_NVM_ARGUMENT);
    assert(mw_nvme_read_slot(c,d.logical-1,region,4096,2)==MW_NVM_RANGE);
    assert(mw_nvme_read_slot(c,0,region,4096,MW_NVM_MAX_READ+1)==MW_NVM_RANGE);
    assert(!memcmp(c,&saved,sizeof saved)&&!d.reads);
    for(U i=0;i<4096;i++)assert(region[i]==0xa5);
    free(region);
    direct_match(&d,128,1);direct_match(&d,384,4096);direct_match(&d,511,8192);
#ifdef MW_NVM_WAVE
    c->queues[1].next_cid=65534;
    direct_match(&d,UINT64_C(0x400000180),QSIZE*slot_limit(mode)-512);
#endif
    direct_match(&d,d.logical-1,1);
    const U sizes[]={589824,589824,720896};
    for(unsigned k=0;k<3;k++){
        direct_match(&d,UINT64_C(0x100000080),sizes[k]);
        direct_match(&d,UINT64_C(0x400000180),sizes[k]);
    }
    direct_match(&d,511,524288);direct_match(&d,0,524288);
    direct_match(&d,d.logical-MW_NVM_MAX_READ,MW_NVM_MAX_READ);
    U before=d.c.read_commands;
    direct_match(&d,2071143616,1769472);direct_match(&d,UINT64_C(0x400000180),1769472);
    direct_match(&d,1514153152,2162688);
    if(mode!=SMALL_MDTS){
        U per=slot_limit(mode)==524288?13:slot_limit(mode)==262144?23:45;
        assert(d.c.read_commands-before==per+45);
    }
    assert(d.prp_single&&d.prp_double&&(mode==SMALL_MDTS||d.prp_list));
    destroy(&d);purposes++;
}
static void direct_failure(unsigned mode,int expected){
    Device d;setup(&d,HEALTHY);assert(!open_device(&d));d.mode=mode;
    U off=384,n=589824,region=593920;MwNvme *c=&d.c;
    B *mem=aligned_alloc(4096,region+8192);assert(mem);memset(mem,0xcc,region+8192);
    d.direct=mem+4096;d.direct_end=d.fail_end=590336;
    assert(mw_nvme_read_slot(c,off,d.direct,region,n)==expected);
    unsigned expected_reads=slot_limit(mode)==524288?2:5;
    assert(d.direct_next==d.direct_end&&d.reads==expected_reads&&c->failed&&c->dma_pinned&&!c->published_bytes&&c->read_requests==1);
    assert(c->outstanding==(mode==LAST_READ_TIMEOUT));
    assert(d.direct[off]==pattern(off)); /* earlier commands wrote the private region */
    for(U i=0;i<4096;i++)assert(mem[i]==0xcc);
    for(U i=d.direct_end;i<region+4096;i++)assert(d.direct[i]==0xcc);
    assert(mw_nvme_read_slot(c,off,d.direct,region,n)==MW_NVM_STATE&&d.reads==expected_reads);
    d.mode=STOP_TIMEOUT;d.quiescent_observed=0;
    assert(mw_nvme_quiesce(c)==MW_NVM_TIMEOUT&&c->dma_pinned&&!d.quiescent_observed);
    d.mode=HEALTHY;
    assert(!mw_nvme_quiesce(c)&&!c->outstanding&&!c->dma_pinned&&d.quiescent_observed);
    free(mem);destroy(&d);purposes++;
}
#endif
#ifdef MW_NVM_WAVE
static void queue_boundary(void){
    for(unsigned n=QSIZE-1;n<=QSIZE;n++){
        Device d;setup(&d,HEALTHY);d.r[0]=(d.r[0]&~65535u)|n;
        if(n<QSIZE){
            assert(open_device(&d)==MW_NVM_PROFILE&&!d.quiet&&!d.register_writes&&!d.c.dma_pinned);
        }else{
            assert(!open_device(&d));direct_match(&d,511,QSIZE*524288u);
        }
        destroy(&d);purposes++;
    }
}
static void late_dma(void){
    Device d;setup(&d,LATE_DMA);assert(!open_device(&d));
    U n=QSIZE*524288u+512u,region=mw_nvme_slot_bytes(n);
    d.direct=aligned_alloc(4096,region);assert(d.direct);memset(d.direct,0xcc,region);d.direct_end=n;
    MwNvme *c=&d.c;
    assert(mw_nvme_read_slot(c,0,d.direct,region,n)==MW_NVM_TIMEOUT);
    assert(d.waves==2&&d.acks==1&&d.reads==QSIZE+1&&d.delayed_target==ptr(d.direct+n-512));
    assert(c->outstanding==1&&c->failed&&c->dma_pinned&&!c->published_bytes);
    assert(mw_nvme_read_slot(c,0,d.direct,region,n)==MW_NVM_STATE&&d.waves==2);
    d.mode=STOP_TIMEOUT;d.quiescent_observed=0;
    assert(mw_nvme_quiesce(c)==MW_NVM_TIMEOUT&&!d.delayed_target&&!d.quiescent_observed);
    assert(c->dma_pinned&&c->outstanding&&!c->published_bytes);
    d.mode=HEALTHY;assert(!mw_nvme_quiesce(c)&&d.quiescent_observed&&!c->dma_pinned&&!c->outstanding);
    for(U i=n-512;i<n;i++)assert(d.direct[i]==pattern(i));
    free(d.direct);destroy(&d);purposes++;
}
static void wave_failure(unsigned mode,int expected,unsigned pending){
    Device d;setup(&d,HEALTHY);assert(!open_device(&d));d.mode=mode;
    MwNvme *c=&d.c;U n=(QSIZE+1)*524288u,region=mw_nvme_slot_bytes(n);
    d.direct=aligned_alloc(4096,region);assert(d.direct);d.direct_end=n;
    assert(mw_nvme_read_slot(c,0,d.direct,region,n)==expected);
    assert(d.waves==1&&!d.acks&&d.reads==QSIZE&&c->outstanding==pending&&c->failed&&c->dma_pinned);
    assert(!c->published_bytes&&c->read_commands==QSIZE&&c->queues[1].completed==QSIZE-pending);
    assert(mw_nvme_read_slot(c,0,d.direct,region,n)==MW_NVM_STATE&&d.waves==1);
    d.mode=STOP_TIMEOUT;assert(mw_nvme_quiesce(c)==MW_NVM_TIMEOUT&&c->dma_pinned&&c->outstanding==pending);
    d.mode=HEALTHY;assert(!mw_nvme_quiesce(c)&&!c->dma_pinned&&!c->outstanding);
    free(d.direct);destroy(&d);purposes++;
}
#endif
#ifdef MW_STREAM_DIRECT_SLOTS
/* Replay logical reads, not model data. The synthetic device above checks
 * every submitted LBA, transfer length, PRP and destination address. */
static void schedule(unsigned mode){
    Device d;setup(&d,mode);d.logical=UINT64_C(76536964288);
    d.namespace_blocks=(d.logical+511)/512;assert(!open_device(&d));
    d.direct=aligned_alloc(4096,MW_NVM_MAX_READ+4096);assert(d.direct);d.addresses_only=1;
    unsigned long long off,n;
    while(scanf("%llu %llu",&off,&n)==2){
        assert(n && n<=MW_NVM_MAX_READ && off<=d.logical-n);
        d.direct_next=d.direct_start=off/512*512;d.direct_end=(off+n+511)/512*512;
        assert(!mw_nvme_read_slot(&d.c,off,d.direct,mw_nvme_slot_bytes(n),n));
        assert(d.direct_next==d.direct_end);
    }
    assert(feof(stdin)&&!ferror(stdin)&&d.reads==d.c.read_commands);
    assert(!mw_nvme_quiesce(&d.c)&&!d.c.dma_pinned&&!d.c.outstanding);
    assert(d.waves==d.acks);
    printf("%u %u %llu %llu %llu %u\n",d.c.mdts,d.reads,(unsigned long long)d.c.read_requests,
           (unsigned long long)d.c.dma_bytes,(unsigned long long)d.c.published_bytes,d.waves);
    free(d.direct);destroy(&d);
}
#endif
int main(int argc,char **argv){
#ifdef MW_STREAM_DIRECT_SLOTS
    if(argc==2 && !strcmp(argv[1],"--trace7")){schedule(HEALTHY);return 0;}
    if(argc==2 && !strcmp(argv[1],"--trace6")){schedule(MID_MDTS);return 0;}
#else
    (void)argv;
#endif
    assert(argc==1);
    healthy(HEALTHY);healthy(SMALL_MDTS);healthy(ZERO_MDTS);healthy(DELAY_PHASE);healthy(WIDE_STRIDE);healthy(HIGH_TO);
    const unsigned failures[]={QUIET_ERROR,RESET_TIMEOUT,ENABLE_TIMEOUT,CTRL_ERROR,NS_ERROR,BAD_SQES,BAD_LBA,BAD_CAPACITY,BAD_VS,BAD_CAP,
                               BAD_CQES,BAD_METADATA,BAD_FORMAT_INDEX,BAD_EXTENDED,BAD_DPS,BAD_EMPTY_NS,BAD_NS_OVERFLOW};
    for(unsigned i=0;i<sizeof(failures)/sizeof(failures[0]);i++)open_failure(failures[i]);
    const unsigned read_errors[]={READ_ERROR,READ_TIMEOUT,WRONG_CID,WRONG_SQ,WRONG_HEAD,FATAL_WAIT,FIRST_READ_ERROR,LAST_READ_ERROR};
    for(unsigned i=0;i<sizeof(read_errors)/sizeof(read_errors[0]);i++)read_failure(read_errors[i]);
    reuse_and_live_admission();initial_transition(0);initial_transition(1);timer_overflow();
#ifdef MW_STREAM_DIRECT_SLOTS
    direct_reads(HEALTHY);direct_reads(SMALL_MDTS);
    direct_reads(MID_MDTS);direct_reads(ZERO_MDTS);direct_reads(HUGE_MDTS);
    direct_failure(LAST_READ_ERROR,MW_NVM_COMPLETION);direct_failure(LAST_READ_TIMEOUT,MW_NVM_TIMEOUT);
#ifdef MW_NVM_WAVE
    queue_boundary();
    late_dma();
    direct_reads(REVERSE_CQ);
    wave_failure(DUPLICATE_CID,MW_NVM_COMPLETION,QSIZE-1);
    wave_failure(WRONG_CID,MW_NVM_COMPLETION,1);
    wave_failure(WRONG_HEAD,MW_NVM_COMPLETION,QSIZE);
    wave_failure(WRONG_SQ,MW_NVM_COMPLETION,QSIZE);
    wave_failure(READ_ERROR,MW_NVM_COMPLETION,QSIZE-2);
    wave_failure(FIRST_READ_ERROR,MW_NVM_COMPLETION,QSIZE-1);
    wave_failure(PARTIAL_CQ,MW_NVM_TIMEOUT,1);
    wave_failure(FATAL_WAIT,MW_NVM_FATAL,QSIZE);
    wave_failure(FINAL_DUPLICATE,MW_NVM_COMPLETION,1);
    wave_failure(FINAL_MISSING,MW_NVM_TIMEOUT,1);
    wave_failure(FINAL_ERROR,MW_NVM_COMPLETION,0);
#endif
#endif
    printf("NVME_CORE_SYNTHETIC_DEVICE_%u_PURPOSES_PASS\n",purposes);return 0;
}
