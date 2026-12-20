/* SPDX-License-Identifier: Apache-2.0 */
#include "efi_source.h"
#include "bulk_memory.h"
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
       !image_bytes||image_bytes>UINT64_MAX-511){s->error=MW_EFI_ERROR(2);return MW_SOURCE_FIRMWARE;}
    const U bytes=(image_bytes+511)&~UINT64_C(511);
    U count=0;void **list=0;
    U e=bs->locate(2,&block_guid,0,&count,&list);
    if(e==MW_EFI_ERROR(14))return MW_SOURCE_NONE; /* no Block I/O at all */
    if(e||!list||count>4096){
        if(list)bs->release(list);
        s->error=e?e:MW_EFI_ERROR(3);return MW_SOURCE_FIRMWARE;
    }
    MwEfiBlock *found=0;Geometry chosen={0,0};unsigned matches=0;
    for(U i=0;i<count;i++){
        void *p=0,*path=0;Geometry before,after;
        /* Everything that is not a large enough 512-byte NVMe namespace or
         * GPT partition is passed over without reading a sector. */
        if(bs->handle(list[i],&block_guid,&p)||!geometry(p,&before)||before.last_block<bytes/512-1||
           bs->handle(list[i],&path_guid,&path))continue;
        MwEfiBlock *b=p;
        const int kind=nvme_path(path);
        if(!kind||(kind==2)!=!!b->media->partition)continue;
        if(((ReadBlocks)b->read)(b,before.media_id,0,512,window)||!geometry(b,&after)||
           after.media_id!=before.media_id||after.last_block!=before.last_block||
           !model_header(window,tensors))continue;
        matches++;found=b;chosen=before;
    }
    mw_bulk_zero(window,512);
    e=bs->release(list);
    if(e){s->error=e;return MW_SOURCE_FIRMWARE;}
    if(!matches)return MW_SOURCE_NONE;
    if(matches>1)return MW_SOURCE_AMBIGUOUS;
    *s=(MwSource){.block=found,.window=window,.bytes=bytes,
                  .last_block=chosen.last_block,.media_id=chosen.media_id};
    return MW_SOURCE_OK;
}
int MW_ABI mw_source_read(void *context,U off,void *dst,U n){
    MwSource *s=context;
    if(!s||s->error)return 1;
    if(!s->block||!dst||!n||off>=s->bytes||n>s->bytes-off){s->error=MW_EFI_ERROR(2);return 1;}
    uint8_t *out=dst;
    s->calls++;
    while(n){
        const U skip=off%512;
        U size=(skip+n+511)&~UINT64_C(511);
        if(size>MW_SOURCE_WINDOW)size=MW_SOURCE_WINDOW;
        U e=stable(s)?((ReadBlocks)s->block->read)(s->block,s->media_id,(off-skip)/512,size,s->window):MW_EFI_ERROR(13);
        if(!e&&!stable(s))e=MW_EFI_ERROR(13);
        if(e){s->error=e;return 1;}
        const U take=size-skip<n?size-skip:n;
        mw_bulk_copy(out,s->window+skip,take);
        out+=take;off+=take;n-=take;s->sectors+=size/512;
    }
    return 0;
}
