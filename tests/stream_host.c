/* SPDX-License-Identifier: Apache-2.0
 * Real stream8 provider and SHA over a synthetic file. The controller is a
 * fake that copies bytes and can fail one chosen read. No device, no model.
 */
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../src/stream_read.h"
#include "../src/image_sha256.h"
typedef uint64_t U;typedef uint8_t B;
/* Three slots per cache part: eight slots are three separate allocations, the last one short. */
enum { FILE_BYTES=300000, LAYERS=2, EXPERTS=4, KEYS=LAYERS*EXPERTS, SPANS=5, WORK=8192, FIXED=8192, PART=3, PARTS=3 };
#ifdef MW_STREAM_DIRECT_SLOTS
enum { SLOT=3*4096 };
#else
enum { SLOT=4096 };
#endif
static B file[FILE_BYTES],arena[MW_NVM_ARENA_BYTES],*window,*part[PARTS],work[WORK] __attribute__((aligned(64)));
/* Odd offsets and sizes on purpose: nothing is a multiple of 64. */
static const MwLayerRoles layers[LAYERS]={
    {.gate_exps={20001,1000,12,0,0,EXPERTS},.up_exps={30003,1000,12,0,0,EXPERTS},.down_exps={40007,1500,13,0,0,EXPERTS}},
    {.gate_exps={120011,900,12,0,0,EXPERTS},.up_exps={130013,1100,12,0,0,EXPERTS},.down_exps={140017,1300,13,0,0,EXPERTS}}};
static const MwTextModel model={.file_bytes=FILE_BYTES,.layers=LAYERS,.experts=EXPERTS,.layer=layers};
static const MwStreamSpan spans[SPANS]={{101,700},{5000,64},{10007,1900},{60001,2000},{200003,333}};
static B fixed_sha[32],expert_sha[KEYS][32];
static MwNvme controller;
static MwStreamRead r;
static long reads,fail_read=-1;
#ifdef MW_CHAT_TEST_CLOCK
static U now;
U mw_chat_ticks(void){now+=11;return now;}
void mw_chat_boot(const char *s,unsigned p){assert(s&&p<=100);now+=12345;}
#endif
int MW_NVM_ABI mw_nvme_read(MwNvme *c,U off,void *dst,U n){
    int e=mw_nvme_read_admit(c,off,dst,n);
    assert(c==&controller&&!e&&!r.in_scope);
#ifdef MW_STREAM_DIRECT_SLOTS
    assert(!r.ready&&(uintptr_t)dst>=(uintptr_t)window&&(uintptr_t)dst+n<=(uintptr_t)window+FIXED);
#endif
    c->read_requests++;
    if(reads++==fail_read){c->failed=1;return MW_NVM_TIMEOUT;}
    memcpy(dst,file+off,n);c->published_bytes+=n;
    return 0;
}
/* Independent statement of the documented chain digest. */
static void chain(B a[32],const B *data,U n){
    B pair[64];
    memcpy(pair,a,32);assert(!mw_image_sha256(data,n,pair+32)&&!mw_image_sha256(pair,64,a));
}
static const MwRole *role(unsigned layer,unsigned k){
    return k==0?&layers[layer].gate_exps:k==1?&layers[layer].up_exps:&layers[layer].down_exps;
}
#ifdef MW_STREAM_SHA7
/* Synchronous stand-in for seven workers. Keep each loan until the next join. */
static const B *pending;
static U length;
static unsigned plane;
void mw_stream_hash7_submit(MwStreamRead *reader,unsigned k,const void *data,U n){
    assert(reader==&r&&!pending&&k<3&&n>=7);
    pending=data;length=n;plane=k;
}
int mw_stream_hash7_join(MwStreamRead *reader,unsigned k,B digest[7][32]){
    assert(reader==&r&&pending&&plane==k);
    for(unsigned i=0;i<7;i++){
        U start=length*i/7,end=length*(i+1)/7;
        assert(!mw_image_sha256(pending+start,end-start,digest[i]));
    }
    pending=NULL;
    return 0;
}
#endif
static void digests(void){
    memset(fixed_sha,0,32);memset(expert_sha,0,sizeof expert_sha);
    for(unsigned i=0;i<SPANS;i++)chain(fixed_sha,file+spans[i].offset,spans[i].bytes);
    for(unsigned key=0;key<KEYS;key++)for(unsigned k=0;k<3;k++){
        const MwRole *e=role(key/EXPERTS,k);
        const B *base=file+e->offset+(key%EXPERTS)*e->bytes;
#ifdef MW_STREAM_SHA7
        B hashes[224];U start=0;
        for(unsigned i=1;i<=7;i++){
            U end=e->bytes*i/7;
            assert(!mw_image_sha256(base+start,end-start,hashes+32*(i-1)));
            start=end;
        }
        chain(expert_sha[key],hashes,sizeof hashes);
#else
        chain(expert_sha[key],base,e->bytes);
#endif
    }
}
static MwStreamConfig config(U slots){
    MwStreamConfig c={&model,spans,SPANS,fixed_sha,expert_sha[0],window,FIXED,SLOT,slots,PART,{0}};
    for(U i=0;i*PART<slots&&i<PARTS;i++)c.part[i]=part[i];
    return c;
}
static U part_of(const B *p,U n){
    for(U i=0;i<PARTS;i++)if((uintptr_t)p>=(uintptr_t)part[i]&&(uintptr_t)p+n<=(uintptr_t)part[i]+PART*SLOT)return i;
    return PARTS;
}
#ifdef MW_STREAM_DIRECT_SLOTS
int MW_NVM_ABI mw_nvme_read_slot(MwNvme *c,U off,void *dst,U region,U n){
    assert(c==&controller&&!c->outstanding&&!c->failed&&c->dma_pinned&&r.ready&&!r.in_scope);
    B *p=dst;U i=part_of(p,region);
    assert(i<PARTS&&region==4096&&!((uintptr_t)dst&4095));
    U at=p-part[i],slot=i*PART+at/SLOT;
    unsigned k=(unsigned)((reads-SPANS)%3);
    assert(slot<r.config.slots&&at%SLOT==k*4096&&r.key_of[slot]==UINT16_MAX);
    for(unsigned key=0;key<KEYS;key++)assert(r.slot_of[key]!=slot+1);
    U skew=off%512,start=off-skew,transfer=(skew+n+511)/512*512;
    assert(transfer<=region&&start+transfer<=FILE_BYTES);
    /* Padding is deliberately different from the source. It is outside the digest. */
    memset(p,0xfd,transfer);memcpy(p+skew,file+off,n);
    c->read_requests++;
    if(reads++==fail_read){c->failed=c->outstanding=1;return MW_NVM_TIMEOUT;}
    c->published_bytes+=n;
#ifdef MW_CHAT_TEST_CLOCK
    now+=n;
#endif
    return 0;
}
#endif
static void open_controller(void){
    memset(&controller,0,sizeof controller);
    controller.arena=arena;controller.logical_bytes=FILE_BYTES;controller.initialized=controller.dma_pinned=1;
    reads=0;fail_read=-1;
}
static void fresh(U slots){
    open_controller();memset(&r,0,sizeof r);memset(window,0xee,FIXED);
    for(unsigned i=0;i<PARTS;i++)memset(part[i],0xee,PART*SLOT);
    MwStreamConfig c=config(slots);
    assert(!mw_stream_bind(&r,&controller,&c,work,WORK)&&!mw_stream_load(&r)&&r.ready&&!r.first_error);
    assert(!memcmp(r.digest,fixed_sha,32)&&r.loaded_bytes==700+64+1900+2000+333&&reads==SPANS);
    assert(r.source_bytes==FIXED&&r.image==window);
}
static void refused_bind(MwStreamConfig c,MwNvme *nvme,void *w,U wn){
    static MwStreamRead zero;
    memset(&r,0,sizeof r);
    assert(mw_stream_bind(&r,nvme,&c,w,wn)&&!memcmp(&r,&zero,sizeof r));
}
static void bind_refusals(void){
    open_controller();
    MwStreamConfig c=config(2);
    refused_bind(c,NULL,work,WORK);
    c.slots=0;refused_bind(c,&controller,work,WORK);
    c.slots=KEYS+1;refused_bind(c,&controller,work,WORK);
    c=config(2);c.window=window+1;refused_bind(c,&controller,work,WORK);
    c=config(2);c.slot_bytes=3392;refused_bind(c,&controller,work,WORK); /* 1000+1000+1500+384 > 3392 */
#ifdef MW_STREAM_DIRECT_SLOTS
    c=config(2);c.slot_bytes=SLOT-4096;refused_bind(c,&controller,work,WORK);
    c=config(2);c.slot_bytes=SLOT+64;refused_bind(c,&controller,work,WORK);
    c=config(2);c.part[0]+=64;refused_bind(c,&controller,work,WORK);
#endif
    c=config(2);c.fixed_bytes=4992;refused_bind(c,&controller,work,WORK);
    c=config(2);c.fixed_sha=NULL;refused_bind(c,&controller,work,WORK);
    c=config(2);refused_bind(c,&controller,window+64,WORK);            /* workspace inside the window */
    c=config(2);refused_bind(c,&controller,part[0]+64,WORK);           /* workspace inside the cache */
    /* The cache parts: exactly the needed ones, aligned, apart from everything. */
    c=config(2);c.part_slots=0;refused_bind(c,&controller,work,WORK);
    /* A part size no cache can have, with no part at all: the part count must not wrap to zero. */
    for(U huge=UINT64_MAX;huge>MW_STREAM_MAX_KEYS;huge=huge==UINT64_MAX?UINT64_MAX-1:huge==UINT64_MAX-1?(U)MW_STREAM_MAX_KEYS+1:0){
        c=config(2);c.part_slots=huge;refused_bind(c,&controller,work,WORK);
        c.part[0]=NULL;refused_bind(c,&controller,work,WORK);
    }
    c=config(2);c.part_slots=MW_STREAM_MAX_KEYS;memset(&r,0,sizeof r);assert(!mw_stream_bind(&r,&controller,&c,work,WORK));
    c.part[0]=NULL;refused_bind(c,&controller,work,WORK);
    c=config(2);c.part[0]=NULL;refused_bind(c,&controller,work,WORK);
    c=config(2);c.part[0]++;refused_bind(c,&controller,work,WORK);
    c=config(2);c.part[1]=part[1];refused_bind(c,&controller,work,WORK);       /* a part nothing needs */
    c=config(4);c.part[1]=NULL;refused_bind(c,&controller,work,WORK);          /* a needed part missing */
    c=config(4);c.part[1]=part[0];refused_bind(c,&controller,work,WORK);       /* the same part twice */
    c=config(4);c.part[1]=part[0]+2*SLOT;refused_bind(c,&controller,work,WORK);/* one slot inside part 0 */
    c=config(4);c.part[1]=window+FIXED-SLOT;refused_bind(c,&controller,work,WORK); /* inside the fixed arena */
    c=config(4);c.part[1]=arena;refused_bind(c,&controller,work,WORK);         /* inside the controller arena */
    /* Eight one-slot parts is the most a cache can be split; a ninth slot would exceed this model's keys. */
    c=config(KEYS);c.part_slots=1;
    for(unsigned i=0;i<MW_STREAM_PARTS;i++)c.part[i]=part[i/PART]+(i%PART)*SLOT;
    memset(&r,0,sizeof r);assert(!mw_stream_bind(&r,&controller,&c,work,WORK));
    c.part[7]=c.part[6];refused_bind(c,&controller,work,WORK);
    /* The short last part needs only its own slots: four slots end one slot into part 1. */
    c=config(4);memset(&r,0,sizeof r);assert(!mw_stream_bind(&r,&controller,&c,work,WORK));
    static const MwStreamSpan unsorted[SPANS]={{5000,64},{101,700},{10007,1900},{60001,2000},{200003,333}};
    c=config(2);c.spans=unsorted;refused_bind(c,&controller,work,WORK);
    static const MwStreamSpan routed[SPANS]={{101,700},{5000,64},{10007,1900},{20500,10},{200003,333}};
    c=config(2);c.spans=routed;refused_bind(c,&controller,work,WORK);  /* a fixed span inside gate_exps */
    static const MwStreamSpan outside[SPANS]={{101,700},{5000,64},{10007,1900},{60001,2000},{299900,333}};
    c=config(2);c.spans=outside;refused_bind(c,&controller,work,WORK);
    c=config(2);
    controller.initialized=0;refused_bind(c,&controller,work,WORK);controller.initialized=1;
    controller.failed=1;refused_bind(c,&controller,work,WORK);controller.failed=0;
    controller.logical_bytes--;refused_bind(c,&controller,work,WORK);controller.logical_bytes++;
    assert(!reads);
}
static void load_failures(void){
    for(int kind=0;kind<2;kind++){
        open_controller();memset(&r,0,sizeof r);
        MwStreamConfig c=config(2);
        assert(!mw_stream_bind(&r,&controller,&c,work,WORK));
        assert(mw_stream_span(&r,101,8)==NULL&&r.first_error==MW_STREAM_STATE); /* not loaded */
        memset(&r,0,sizeof r);assert(!mw_stream_bind(&r,&controller,&c,work,WORK));
        if(kind){
            file[60001+1999]^=1;
            assert(mw_stream_load(&r)==MW_STREAM_INTEGRITY&&reads==SPANS);
            file[60001+1999]^=1;
        }else{
            fail_read=3;
            assert(mw_stream_load(&r)==MW_NVM_TIMEOUT&&reads==4);
        }
        long before=reads;
        assert(!r.ready&&r.first_error&&mw_stream_span(&r,101,8)==NULL&&mw_stream_read(&r,101,work,8)==1);
        assert(mw_stream_load(&r)==MW_STREAM_STATE&&reads==before&&!r.calls&&!r.misses);
    }
}
static void fixed_roles(void){
    fresh(1);
    for(unsigned i=0;i<SPANS;i++){
        const B *p=mw_stream_span(&r,spans[i].offset,spans[i].bytes);
        assert(p&&!memcmp(p,file+spans[i].offset,spans[i].bytes));
        assert(((uintptr_t)p&63)==(spans[i].offset&63)&&p>=window&&p+spans[i].bytes<=window+FIXED);
        assert(!mw_stream_read(&r,spans[i].offset+7,work+3,50)&&!memcmp(work+3,file+spans[i].offset+7,50));
    }
    assert(r.calls==2*SPANS&&r.borrowed==SPANS&&reads==SPANS&&!r.hits&&!r.misses&&!r.first_error);
    static const U bad[][2]={{101,701},{801,1},{4999,2},{100,2},{0,1},{299999,2},{101,0},{UINT64_MAX,2},
                             {20001,1001},{20999,3},{24001,1},{19999,4}};
    for(unsigned i=0;i<sizeof bad/sizeof *bad;i++){
        fresh(1);long before=reads;
        assert(mw_stream_span(&r,bad[i][0],bad[i][1])==NULL&&r.first_error==MW_STREAM_RANGE);
        assert(mw_stream_span(&r,101,8)==NULL&&mw_stream_read(&r,101,work,8)==1); /* latched */
        assert(reads==before&&!r.calls&&!r.bytes);
    }
    fresh(1);r.in_scope=1;
    assert(mw_stream_span(&r,101,8)==NULL&&r.first_error==MW_STREAM_STATE);
    fresh(1);
    assert(mw_stream_read(&r,20001,work+WORK-8,9)==1&&r.first_error==MW_STREAM_RANGE&&reads==SPANS); /* before any I/O */
    fresh(1);
    assert(mw_stream_read(&r,20001,file,8)==1&&r.first_error==MW_STREAM_RANGE&&reads==SPANS);
}
/* One expert use as the owner orders it: gate, up, down. */
static int use(unsigned key,int copy){
    for(unsigned k=0;k<3;k++){
        const MwRole *e=role(key/EXPERTS,k);
        U off=e->offset+(key%EXPERTS)*e->bytes;
        if(copy){
            /* Tiled copies inside one matrix, as the owner does without hooks. */
            for(U at=0;at<e->bytes;at+=400){
                U n=e->bytes-at<400?e->bytes-at:400;
                if(mw_stream_read(&r,off+at,work,n))return 1;
                assert(!memcmp(work,file+off+at,n));
            }
        }else{
            const B *p=mw_stream_span(&r,off,e->bytes);
            if(!p)return 1;
            assert(!memcmp(p,file+off,e->bytes)&&((uintptr_t)p&63)==(off&63));
            /* Inside one part, and never in a slot beyond the configured count. */
            U in=part_of(p,e->bytes);
            assert(in<PARTS&&in*PART+(U)(p-part[in])/SLOT<r.config.slots);
#ifdef MW_STREAM_DIRECT_SLOTS
            assert((U)(p-part[in])%SLOT==k*4096+off%512);
#endif
        }
    }
    return 0;
}
/* Reference LRU written independently: a recency list of keys. */
static void cache(U slots,int copy){
    fresh(slots);
    unsigned order[KEYS],held=0,seed=12345+(unsigned)slots;
    U hits=0,misses=0,evictions=0,bytes=0;
    for(unsigned step=0;step<400;step++){
        seed=seed*1103515245u+12345u;
        unsigned key=(seed>>16)%KEYS,found=held;
        if(step<2*KEYS)key=(step/2)%KEYS;      /* each key twice in a row first */
        for(unsigned i=0;i<held;i++)if(order[i]==key)found=i;
        if(found<held){hits++;memmove(order+found,order+found+1,(held-found-1)*sizeof *order);held--;}
        else{
            misses++;
            for(unsigned k=0;k<3;k++)bytes+=role(key/EXPERTS,k)->bytes;
            if(held==slots){evictions++;memmove(order,order+1,(held-1)*sizeof *order);held--;}
        }
        order[held++]=key;
        assert(!use(key,copy));
        assert(r.hits==hits&&r.misses==misses&&r.evictions==evictions&&r.used==held&&r.read_bytes==bytes);
#ifdef MW_CHAT_TEST_CLOCK
        assert(r.turn_read_ticks==bytes+33*misses); /* three reads; no idle time or RAM hits */
        now+=123456;
#endif
        assert(reads==(long)(SPANS+3*misses)&&controller.read_requests==SPANS+3*misses);
        assert(controller.published_bytes==r.loaded_bytes+bytes&&!r.first_error);
        for(unsigned k=0;k<KEYS;k++){
            unsigned mapped=0;
            for(unsigned i=0;i<held;i++)mapped|=order[i]==k;
            assert(!!r.slot_of[k]==mapped);
        }
    }
    assert(slots==KEYS?!evictions&&misses==KEYS:evictions>0);
    if(slots==1)assert(misses>300&&r.used==1); /* one slot: every change of expert reloads */
    printf("slots=%u copy=%d hits=%llu misses=%llu evictions=%llu read_bytes=%llu\n",(unsigned)slots,copy,
           (unsigned long long)hits,(unsigned long long)misses,(unsigned long long)evictions,(unsigned long long)bytes);
}
/* The third read of a miss is the down projection. */
static void late_failures(void){
    for(U slots=1;slots<=2;slots++)for(int kind=0;kind<3;kind++){
        fresh(slots);
        assert(!use(0,0)&&!use(5,0));
        const B *kept=slots==2?mw_stream_span(&r,role(0,0)->offset,8):NULL;
        U misses=r.misses,evictions=r.evictions,bytes=r.read_bytes;
        const MwRole *down=role(0,2);
        if(kind==0)fail_read=reads+2;                    /* controller error on down */
        if(kind==1)file[down->offset+2*down->bytes+7]^=1; /* corrupt down of expert 2 */
        if(kind==2)file[role(0,0)->offset+2*1000]^=1;     /* corrupt gate of expert 2 */
        long before=reads;
        assert(mw_stream_span(&r,role(0,0)->offset+2*1000,1000)==NULL);
        assert(r.first_error==(kind?MW_STREAM_INTEGRITY:MW_NVM_TIMEOUT)&&reads==before+3);
        assert(r.misses==misses&&r.read_bytes==bytes&&r.evictions==evictions+1&&!r.slot_of[2]);
#ifdef MW_CHAT_TEST_CLOCK
        /* Failed down read: only two successful intervals. Never publish
         * partial bytes. A digest failure follows all three reads. */
        assert(r.turn_read_ticks==bytes+33*misses+2022+(kind?1511:0));
#endif
        assert(controller.failed==(kind==0));
#ifdef MW_STREAM_DIRECT_SLOTS
        assert(controller.dma_pinned&&controller.outstanding==(kind==0));
#endif
        /* Nothing is lent afterwards, not even what was cached or fixed. */
        before=reads;
        assert(use(5,0)&&use(2,0)&&mw_stream_span(&r,101,8)==NULL&&mw_stream_read(&r,101,work,8)==1&&reads==before);
        if(kept)assert(!memcmp(kept,file+role(0,0)->offset,8)); /* the other slot was not touched */
        if(kind==1)file[down->offset+2*down->bytes+7]^=1;
        if(kind==2)file[role(0,0)->offset+2*1000]^=1;
    }
    /* A hit is not read or hashed again. */
    fresh(2);assert(!use(3,0));
    file[role(0,1)->offset+3*1000]^=1;
    long before=reads;
    const B *p=mw_stream_span(&r,role(0,1)->offset+3*1000,1000);
    assert(p&&reads==before&&(p[0]^1)==file[role(0,1)->offset+3*1000]);
    file[role(0,1)->offset+3*1000]^=1;
}
int main(void){
    window=aligned_alloc(4096,FIXED);assert(window);
    for(unsigned i=0;i<PARTS;i++){part[i]=aligned_alloc(4096,PART*SLOT);assert(part[i]);}
    unsigned seed=20261214;
    for(unsigned i=0;i<FILE_BYTES;i++){seed=seed*1664525u+1013904223u;file[i]=(B)(seed>>24);}
    digests();
    bind_refusals();load_failures();fixed_roles();
    for(int copy=0;copy<2;copy++)for(U slots=1;slots<=KEYS;slots+=slots<3?1:slots==3?2:3)cache(slots,copy);
    late_failures();
    free(window);
    for(unsigned i=0;i<PARTS;i++)free(part[i]);
    puts("STREAM8_PROVIDER_BIND_SPLIT_CACHE_LOAD_RANGE_LRU_EVICTION_AND_LATE_FAILURE_PASS");
    return 0;
}
