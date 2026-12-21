/* SPDX-License-Identifier: Apache-2.0 */
#include "efi_source.h"
#include "bulk_memory.h"
#include "local_chat.h"
_Static_assert(offsetof(MwBlock2,read)==16&&sizeof(MwReadToken)==16,"x64 Block I/O 2");
static const MwEfiGuid io2_guid={0xa77b2472,0xe282,0x4e9f,{0xa2,0x45,0xc2,0xc0,0xe2,0x7b,0xbc,0xc1}};
typedef U (MW_EFI *ReadBlocks)(MwEfiBlock *,uint32_t,U,U,void *);
_Static_assert(offsetof(MwEfiBlock,read)==24,"x64 EFI_BLOCK_IO_PROTOCOL.ReadBlocks");
static const MwEfiGuid block_guid={0x964e5b21,0x6459,0x11d2,{0x8e,0x39,0,0xa0,0xc9,0x69,0x72,0x3b}};
static const MwEfiGuid path_guid={0x09576e91,0x6d3f,0x11d2,{0x8e,0x39,0,0xa0,0xc9,0x69,0x72,0x3b}};

/* UEFI device path: 1 = an NVMe namespace, 2 = a GPT partition directly on
 * one, 0 = anything else, including SATA, USB, optical, MBR partitions and
 * paths we cannot follow to their end node. */
static int nvme_path(const uint8_t *p){
    int kind=0;
    for(unsigned at=0;p&&at<=1020;){
        const unsigned type=p[at],sub=p[at+1],n=p[at+2]+256u*p[at+3];
        if(n<4||n>1024-at)return 0;
        if(type==127)return sub==255&&n==4?kind:0;
        if(type==3&&sub==23&&n==16&&!kind)kind=1;
        else if(type==4&&sub==1&&n==42&&kind==1&&p[at+40]==2&&p[at+41]==2)kind=2;
        else if(kind)return 0;
        at+=n;
    }
    return 0;
}
typedef struct { U last_block; uint32_t media_id; } Geometry;
/* The window is page aligned, so any power-of-two alignment up to a page holds. */
static int geometry(const MwEfiBlock *b,Geometry *g){
    const MwEfiMedia *m=b?b->media:0;
    if(!m||!b->read||!m->present||m->block_size!=512||m->io_align>4096||
       (m->io_align&(m->io_align-1))||m->last_block==UINT64_MAX)return 0;
    *g=(Geometry){m->last_block,m->media_id};
    return 1;
}
static int stable(const MwSource *s){
    Geometry g;
    return geometry(s->block,&g)&&g.media_id==s->media_id&&g.last_block==s->last_block;
}
static int model_header(const uint8_t *p,U tensors){
    U count=0;
    for(unsigned i=0;i<8;i++)count|=(U)p[8+i]<<(8*i);
    return p[0]=='G'&&p[1]=='G'&&p[2]=='U'&&p[3]=='F'&&p[4]==3&&!p[5]&&!p[6]&&!p[7]&&count==tensors;
}
int mw_source_bind(MwSource *s,Services *bs,uint8_t *window,U image_bytes,U tensors){
    if(!s)return MW_SOURCE_FIRMWARE;
    *s=(MwSource){0};
    if(!bs||!bs->locate||!bs->handle||!bs->release||!window||((uintptr_t)window&4095)||
       !image_bytes||image_bytes>UINT64_MAX-511-MW_BASE_BYTES){s->error=MW_EFI_ERROR(2);return MW_SOURCE_FIRMWARE;}
    const U bytes=(image_bytes+511)&~UINT64_C(511);
    U count=0;void **list=0;
    U e=bs->locate(2,&block_guid,0,&count,&list);
    if(e==MW_EFI_ERROR(14))return MW_SOURCE_NONE; /* no Block I/O at all */
    if(e||!list||count>4096){
        if(list)bs->release(list);
        s->error=e?e:MW_EFI_ERROR(3);return MW_SOURCE_FIRMWARE;
    }
    void *handle=NULL;MwEfiBlock *found=0;Geometry chosen={0,0};unsigned matches=0;
    for(U i=0;i<count;i++){
        void *p=0,*path=0;Geometry before,after;
        /* Everything that is not a large enough 512-byte NVMe namespace or
         * GPT partition is passed over without reading a sector. */
        if(bs->handle(list[i],&block_guid,&p)||!geometry(p,&before)||before.last_block<(MW_BASE_BYTES+bytes)/512-1||
           bs->handle(list[i],&path_guid,&path))continue;
        MwEfiBlock *b=p;
        const int kind=nvme_path(path);
        if(!kind||(kind==2)!=!!b->media->partition)continue;
        if(((ReadBlocks)b->read)(b,before.media_id,MW_BASE_BYTES/512,512,window)||!geometry(b,&after)||
           after.media_id!=before.media_id||after.last_block!=before.last_block||
           !model_header(window,tensors))continue;
        matches++;handle=list[i];found=b;chosen=before;
    }
    mw_bulk_zero(window,512);
    e=bs->release(list);
    if(e){s->error=e;return MW_SOURCE_FIRMWARE;}
    if(!matches)return MW_SOURCE_NONE;
    if(matches>1)return MW_SOURCE_AMBIGUOUS;
    *s=(MwSource){.block=found,.window=window,.bytes=bytes,
                  .last_block=chosen.last_block,.media_id=chosen.media_id};
    s->bs=bs;
    void *q=NULL;
    if(bs->create&&bs->wait&&bs->check&&bs->close&&!bs->handle(handle,&io2_guid,&q)&&q){
        MwBlock2 *b=q;
        if(b->read&&b->media==found->media)s->io2=b;
    }
    return MW_SOURCE_OK;
}

U mw_source_close(MwSource *s){
    U error=0;
    for(unsigned i=0;i<2;i++)if(s->token[i].event){
        U e=s->bs->close(s->token[i].event);
        if(e&&!error)error=e;
        s->token[i].event=NULL;
    }
    s->io2=NULL;
    return error;
}

/* A window or a whole-sector slice inside an unpublished destination.
 * Partial sectors must never overwrite adjacent weights. */
typedef struct { uint8_t *dst; U skip,take; int direct; } Slice;
static U transfer(MwSource *s,U off,uint8_t *dst,U n,unsigned mode){
    const U cap=mode==MW_SMALL?128u<<10:MW_SOURCE_CHUNK;
    const int queued=mode==MW_QUEUE||mode==MW_DIRECT_QUEUE;
    Slice lane[2];
    unsigned head=0,busy=0;
    U error=0,completion=0;
    while(n||busy){
        while(n&&!error&&!completion&&busy<(queued?2u:1u)){
            if(!stable(s)||(queued&&s->io2->media!=s->block->media)){error=MW_EFI_ERROR(13);break;}
            unsigned i=(head+busy)%2;
            U skip=off%512,align=s->block->media->io_align;
            int direct=mode>=MW_DIRECT&&!skip&&n>=512&&(!align||!((uintptr_t)dst&(align-1)));
            U size=direct?n&~UINT64_C(511):((skip+n+511)&~UINT64_C(511));
            if(size>cap)size=cap;
            U take=size-skip<n?size-skip:n;
            uint8_t *buf=direct?dst:s->window+i*MW_SOURCE_CHUNK;
            if(queued){
                s->token[i].status=MW_EFI_NOT_READY;
                error=s->io2->read(s->io2,s->media_id,(MW_BASE_BYTES+off)/512,s->token+i,size,buf);
            }else error=((ReadBlocks)s->block->read)(s->block,s->media_id,(MW_BASE_BYTES+off)/512,size,buf);
            if(error)break; /* not queued; any earlier token is still ours */
            lane[i]=(Slice){dst,skip,take,direct};
            busy++;dst+=take;off+=take;n-=take;s->sectors+=size/512;
        }
        if(!busy)break;
        Slice a=lane[head];
        if(queued){
            MwReadToken *t=s->token+head;
            U index=0,e=s->bs->wait(1,&t->event,&index);
            /* A failed wait is not a completion. Never free a live target;
             * the firmware watchdog remains armed if the event is lost. */
            if(e)while(s->bs->check(t->event))__asm__ volatile("pause");
            if(!completion)completion=e?e:t->status;
        }
        if(!stable(s)||(queued&&s->io2->media!=s->block->media))error=MW_EFI_ERROR(13);
        if(!error&&!completion&&!a.direct)mw_bulk_copy(a.dst,s->window+head*MW_SOURCE_CHUNK+a.skip,a.take);
        busy--;head=queued?head^1u:0;
    }
    /* Never downgrade a failed completion to an unsupported probe. */
    if(completion)s->error=completion;
    return completion?completion:error;
}
int MW_ABI mw_source_read(void *context,U off,void *dst,U n){
    MwSource *s=context;
    if(!s||s->error)return 1;
    if(!s->block||!dst||!n||off>=s->bytes||n>s->bytes-off){s->error=MW_EFI_ERROR(2);return 1;}
    s->calls++;
    s->error=transfer(s,off,dst,n,s->mode);
    return s->error!=0;
}

/* Compare firmware paths before using any model data. One empty slot
 * holds two copies of each sample; none of them populates the cache. Use
 * alternating order, compare bytes outside timing, prefer simpler on ties. */
int mw_source_choose(MwSource *s,U off,void *slot,U room){
    enum { N=2u<<20, ROUNDS=8 };
    uint8_t *ref=slot;
    if(s->error||!stable(s)||!slot||room<2*N||off>=s->bytes||ROUNDS*N>s->bytes-off||s->token[0].event)return 1;
    uint8_t *out=ref+N;
    if(s->io2)for(unsigned i=0;i<2;i++){
        void *event=NULL;
        U e=s->bs->create(0,0,NULL,NULL,&event);
        if(e||!event){
            s->error=mw_source_close(s);
            if(s->error)return 1;
            break;
        }
        s->token[i].event=event;
    }
    unsigned skip=0;
    if(!s->io2)skip=(1u<<MW_QUEUE)|(1u<<MW_DIRECT_QUEUE);
    if(s->block->media->io_align>64)skip|=(1u<<MW_DIRECT)|(1u<<MW_DIRECT_QUEUE);
    for(unsigned r=0;r<ROUNDS;r++,off+=N){
        if((s->error=transfer(s,off,ref,N,MW_SMALL)))return 1;
        for(unsigned j=0;j<MW_MODES;j++){
            unsigned mode=r%2?MW_MODES-1-j:j;
            if(skip&(1u<<mode))continue;
            mw_bulk_fill(out,0xa5,N);
            U start=mw_chat_ticks(),e=transfer(s,off,out,N,mode),end=mw_chat_ticks();
            if(s->error)return 1;
            /* A capability refusal is allowed only during this disposable
             * probe. Never retry a model request or mask device/media errors. */
            if(!stable(s))e=MW_EFI_ERROR(13);
            if(mode!=MW_SMALL&&(e==MW_EFI_ERROR(9)||e==MW_EFI_ERROR(4)||e==MW_EFI_ERROR(3))){
                skip|=1u<<mode;s->ticks[mode]=0;continue;
            }
            if(e){s->error=e;return 1;}
            for(U k=0;k<N;k++)if(ref[k]!=out[k]){s->error=MW_EFI_ERROR(27);return 1;}
            if(end<=start||end-start>UINT64_MAX-s->ticks[mode]){s->error=MW_EFI_ERROR(7);return 1;}
            s->ticks[mode]+=end-start;
        }
    }
    for(unsigned i=1;i<MW_MODES;i++)if(s->ticks[i]&&s->ticks[i]<s->ticks[s->mode]-s->ticks[s->mode]/20)s->mode=i;
    return 0;
}
