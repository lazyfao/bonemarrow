/* SPDX-License-Identifier: Apache-2.0
 * Flash Next storage against a synthetic four-shard image: the manifest of
 * tools/next_storage.py as the firmware reader checks it, 512 experts a layer,
 * the table verified block by block, and a drive whose image starts at a base.
 * No device, no model, no firmware.
 */
#include "stream_read.h"
#include "efi_source.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef uint8_t B;
#include "stream_model.h" /* tools/next_storage.py over the synthetic headers */
#include "next_case.h"    /* FILE_BYTES, layers[] */
enum { LAYERS=48, EXPERTS=512, KEYS=LAYERS*EXPERTS, ROW=90, WORK=1<<20 };
#define TABLE mw_stream_table
#define BLOCK MW_STREAM_BLOCK

static B *image;
static U calls,table_calls,table_bytes;
static int MW_ABI fetch(void *ctx,U off,void *dst,U n){
    assert(ctx==image&&n&&off<=FILE_BYTES&&n<=FILE_BYTES-off);
    calls++;
    if(off>=TABLE.offset&&off-TABLE.offset<TABLE.bytes){
        /* Whole blocks of the table, two at most: never the table itself. */
        const U within=off-TABLE.offset;
        assert(within%BLOCK==0&&n<=2*BLOCK&&(n%BLOCK==0||within+n==TABLE.bytes));
        table_calls++;table_bytes+=n;
    }
    memcpy(dst,image+off,n);
    return 0;
}
static void *room(U n){void *p=aligned_alloc(4096,(n+4095)&~UINT64_C(4095));assert(p);return p;}
static MwStreamRead r;
static MwStreamSource source;
static MwStreamConfig cfg;
static MwTextModel model;
static B *cache,*pins,*stage,*window,*work;
/* `pinned` smallest spans in one exact extent, the rest streamed. */
static void prepare(U slots,U pinned){
    static uint16_t order[MW_STREAM_MAX_SPANS];
    memset(&r,0,sizeof r);memset(&cfg,0,sizeof cfg);
    calls=table_calls=table_bytes=0;
    model=(MwTextModel){.file_bytes=FILE_BYTES,.layers=LAYERS,.experts=EXPERTS,.layer=layers};
    cfg.model=&model;cfg.spans=mw_stream_spans;cfg.span_count=MW_STREAM_SPAN_COUNT;
    cfg.fixed_sha=mw_stream_fixed_sha256;cfg.expert_sha=mw_stream_expert_sha256;
    cfg.slot_bytes=MW_STREAM_SLOT_BYTES;cfg.slots=cfg.part_count[0]=slots;cfg.part[0]=cache;
    cfg.stage=stage;cfg.pinned=pinned;
    cfg.table=TABLE;cfg.table_sha=mw_stream_block_sha256;
    mw_stream_order(cfg.spans,cfg.span_count,order);
    U need=0;
    for(U i=0;i<pinned;i++)need+=MW_STREAM_SPAN_ROOM(cfg.spans[order[i]].bytes);
    if(need){cfg.extent[0].at=pins;cfg.extent[0].bytes=need;}
    source=(MwStreamSource){FILE_BYTES,window,image,fetch,NULL,MW_SOURCE_WINDOW};
}
static int bind(void){return mw_stream_bind(&r,&source,&cfg,work,WORK);}
static void open_(U slots,U pinned){
    prepare(slots,pinned);
    assert(!bind()&&!mw_stream_load(&r)&&r.ready&&!r.first_error&&!table_calls);
}
static const MwRole *role(unsigned layer,unsigned k){
    const MwLayerRoles *L=layers+layer;
    return k==0?&L->gate_exps:k==1?&L->up_exps:&L->down_exps;
}
static void expert(unsigned layer,unsigned e){
    for(unsigned k=0;k<3;k++){
        const MwRole *p=role(layer,k);
        const U off=p->offset+(U)e*p->bytes;
        const B *q=mw_stream_span(&r,off,p->bytes);
        assert(q&&!memcmp(q,image+off,p->bytes));
    }
}
static void row(U index){
    B *dst=work+(index%16)*ROW;
    memset(dst,0xa5,ROW);
    assert(!mw_stream_read(&r,TABLE.offset+index*ROW,dst,ROW)&&!memcmp(dst,image+TABLE.offset+index*ROW,ROW));
}
static int refused(U off,U n){
    int bad=mw_stream_read(&r,off,work,n);
    return bad?r.first_error:0;
}
static void flip(U off){image[off]^=0x40;}

static void stream(void){
    const U rows=TABLE.bytes/ROW,blocks=(TABLE.bytes+BLOCK-1)/BLOCK,spans=MW_STREAM_SPAN_COUNT;
    assert(MW_STREAM_MANIFEST_BYTES==32*(1+KEYS+blocks)&&blocks>=3&&TABLE.bytes%BLOCK&&TABLE.offset%512&&
           (uintptr_t)mw_stream_manifest_end-(uintptr_t)mw_stream_manifest_start==MW_STREAM_MANIFEST_BYTES);
    U fixed=0,big=0;
    for(U i=0;i<spans;i++){
        fixed+=mw_stream_spans[i].bytes;
        if(mw_stream_spans[i].bytes>mw_stream_spans[big].bytes)big=i;
    }
    assert(mw_stream_spans[big].bytes>2*MW_STREAM_CHUNK);

    /* Everything pinned, a cache far smaller than the 24576 experts. */
    open_(64,spans);
    assert(r.loaded_bytes==fixed);
    for(unsigned layer=0;layer<LAYERS;layer++)for(unsigned e=0;e<EXPERTS;e++)expert(layer,e);
    assert(r.misses==KEYS&&r.evictions==KEYS-64&&r.hits==0&&r.used==64&&!table_calls);
    U before=calls;
    expert(LAYERS-1,EXPERTS-1);
    assert(r.hits==1&&calls==before&&r.misses==KEYS);
    /* Sixteen 90-byte rows as the owner asks for them: one block each, two
     * where a row crosses a block, the last block short. */
    const U crossing=BLOCK/ROW;
    assert(crossing*ROW<BLOCK&&(crossing+1)*ROW>BLOCK);
    row(0);
    assert(table_calls==1&&table_bytes==BLOCK);
    row(1);row(crossing-1);
    assert(table_calls==1);                      /* still the block in the stage */
    row(crossing);
    assert(table_calls==2&&table_bytes==3*BLOCK);
    row(rows-1);
    assert(table_calls==3&&table_bytes==3*BLOCK+TABLE.bytes%BLOCK);
    for(U i=0;i<16;i++)row((i*UINT64_C(2654435761))%rows);
    assert(table_calls<=19&&r.staged_bytes==table_bytes&&!r.first_error);
    /* The table has bounds of its own. */
    assert(refused(TABLE.offset+TABLE.bytes-ROW+1,ROW)==MW_STREAM_RANGE);
    open_(1,spans);
    assert(refused(TABLE.offset,BLOCK+1)==MW_STREAM_RANGE&&!table_calls);

    /* Every expert resident: 16-bit keys and slots to the last one. */
    open_(KEYS,spans);
    for(unsigned pass=0;pass<2;pass++)
        for(unsigned layer=0;layer<LAYERS;layer++)for(unsigned e=0;e<EXPERTS;e++)expert(layer,e);
    assert(r.misses==KEYS&&r.hits==KEYS&&!r.evictions&&r.used==KEYS);

    /* Nothing pinned: fixed spans streamed in 1 MiB chunks through the same
     * stage as the table. The two latest requests stay lent. */
    open_(2,0);
    assert(r.chunks&&r.loaded_bytes==fixed);
    const MwStreamSpan *b=mw_stream_spans+big;
    const B *lent=mw_stream_span(&r,b->offset+MW_STREAM_CHUNK-50,100);
    assert(lent&&!memcmp(lent,image+b->offset+MW_STREAM_CHUNK-50,100));
    row(crossing);
    assert(!memcmp(lent,image+b->offset+MW_STREAM_CHUNK-50,100));
    for(U i=0;i<spans;i++){
        const MwStreamSpan *s=mw_stream_spans+i;
        U n=s->bytes<4096?s->bytes:4096;
        const B *p=mw_stream_span(&r,s->offset+s->bytes-n,n);
        assert(p&&!memcmp(p,image+s->offset+s->bytes-n,n));
        row(i%rows);
    }
    expert(7,300);
    assert(!r.first_error);

    /* One wrong bit anywhere is found where it is used, and stays an error. */
    const U second=TABLE.offset+BLOCK+ROW*3+5;
    flip(second);
    open_(1,spans);
    row(0);
    assert(refused(TABLE.offset+(crossing+2)*ROW,ROW)==MW_STREAM_INTEGRITY);
    assert(mw_stream_read(&r,TABLE.offset,work,ROW)&&!mw_stream_span(&r,mw_stream_spans[0].offset,1));
    flip(second);
    const MwRole *up=role(47,1);
    flip(up->offset+511*up->bytes+up->bytes/2);
    open_(4,spans);
    expert(47,510);expert(0,511);
    assert(!mw_stream_span(&r,role(47,0)->offset+511*role(47,0)->bytes,1)&&r.first_error==MW_STREAM_INTEGRITY);
    flip(up->offset+511*up->bytes+up->bytes/2);
    for(unsigned streamed=0;streamed<2;streamed++){
        flip(b->offset+b->bytes-1);
        prepare(1,streamed?0:spans);
        assert(!bind()&&mw_stream_load(&r)==MW_STREAM_INTEGRITY&&!r.ready);
        flip(b->offset+b->bytes-1);
    }
    prepare(1,spans);
    cfg.table_sha+=32;                           /* another block's digest */
    assert(!bind()&&!mw_stream_load(&r)&&refused(TABLE.offset,ROW)==MW_STREAM_INTEGRITY);

    /* Bind refuses a table it could not serve. */
    prepare(1,spans);cfg.stage=NULL;assert(bind()==MW_STREAM_RANGE);
    prepare(1,spans);cfg.table_sha=NULL;assert(bind()==MW_STREAM_RANGE);
    prepare(1,spans);cfg.table.bytes+=4096;assert(bind()==MW_STREAM_RANGE);
    prepare(1,spans);cfg.table.offset=mw_stream_spans[0].offset;assert(bind()==MW_STREAM_RANGE);
    prepare(1,spans);cfg.table.offset=role(3,2)->offset;assert(bind()==MW_STREAM_RANGE);
    prepare(1,spans);model.experts=EXPERTS+1;assert(bind()==MW_STREAM_RANGE);
    prepare(1,spans);cfg.table.bytes=0;cfg.table_sha=NULL;
    assert(!bind()&&!mw_stream_load(&r)&&refused(TABLE.offset,ROW)==MW_STREAM_RANGE);
    puts("stream: generator manifest verified 24576 experts of unequal layers, fixed chain pinned and streamed,");
    puts("  table rows from one or two 128 KiB blocks; flipped bits, wrong digests and bad tables refused");
}

/* ---- a drive whose image starts MW_BASE_BYTES in ---- */
typedef struct {
    MwEfiBlock block;MwEfiMedia media;
    U start;          /* where this drive really holds the image */
    U reads,lowest;
} Drive;
static Drive drive[2];
static unsigned drives;
static B path[]={2,1,12,0,0xd0,0x41,3,10,0,0,0,0, 1,1,6,0,0,3, 3,23,16,0,1,0,0,0,0,0,0,0,0,0,0,0, 0x7f,0xff,4,0};
static const MwEfiGuid block_guid={0x964e5b21,0x6459,0x11d2,{0x8e,0x39,0,0xa0,0xc9,0x69,0x72,0x3b}};
static const MwEfiGuid path_guid={0x09576e91,0x6d3f,0x11d2,{0x8e,0x39,0,0xa0,0xc9,0x69,0x72,0x3b}};
static U MW_EFI disk_read(MwEfiBlock *b,uint32_t media,U lba,U bytes,void *buf){
    Drive *d=(Drive*)b;
    assert(media==d->media.media_id&&bytes&&bytes%512==0&&lba<=d->media.last_block&&bytes/512<=d->media.last_block-lba+1);
    d->reads++;
    if(lba<d->lowest)d->lowest=lba;
    for(U i=0;i<bytes;i++){
        U off=lba*512+i;
        /* Another model's header at sector 0, noise elsewhere. */
        ((B*)buf)[i]=off>=d->start&&off-d->start<FILE_BYTES?image[off-d->start]:
                     off<16?(B)"GGUF\3\0\0\0\5\0\0\0\0\0\0\0"[off]:(B)(off*131u>>3);
    }
    return 0;
}
static U MW_EFI trap(void){abort();}
static U MW_EFI locate(uint32_t how,const MwEfiGuid *g,void *key,U *count,void ***list){
    assert(how==2&&!memcmp(g,&block_guid,16)&&!key);
    *list=malloc(sizeof(void*)*2);assert(*list);
    for(unsigned i=0;i<drives;i++)(*list)[i]=drive+i;
    *count=drives;
    return 0;
}
static U MW_EFI handle(void *h,const MwEfiGuid *g,void **out){
    Drive *d=h;
    if(!memcmp(g,&block_guid,16)){*out=&d->block;return 0;}
    if(!memcmp(g,&path_guid,16)){*out=path;return 0;}
    return MW_EFI_ERROR(3);
}
static U MW_EFI release(void *p){free(p);return 0;}
static void attach(unsigned n,U sectors,U start){
    drives=n;
    for(unsigned i=0;i<n;i++){
        drive[i]=(Drive){.start=start,.lowest=UINT64_MAX};
        drive[i].media=(MwEfiMedia){.media_id=3+i,.present=1,.block_size=512,.last_block=sectors-1};
        drive[i].block=(MwEfiBlock){0x20031,&drive[i].media,trap,disk_read,trap,trap};
    }
}
static void based(void){
    Services bs={.locate=locate,.handle=handle,.release=release};
    MwSource s;
    const U sectors=(MW_BASE_BYTES+FILE_BYTES+511)/512;
    assert(MW_BASE_BYTES&&!memcmp(image,"GGUF\3\0\0\0\0\0\0\0\0\0\0\0",16));
    attach(1,sectors,MW_BASE_BYTES);
    assert(mw_source_bind(&s,&bs,window,FILE_BYTES,0)==MW_SOURCE_OK&&drive[0].reads==1&&drive[0].lowest==MW_BASE_BYTES/512);
    B *dst=work;
    static const U at[][2]={{0,512},{1,4095},{511,2},{70000,131072+77},{FILE_BYTES-1,1},{FILE_BYTES-700001,700001}};
    for(unsigned i=0;i<sizeof at/sizeof *at;i++){
        dst[at[i][1]]=0x5a;
        assert(!mw_source_read(&s,at[i][0],dst,at[i][1])&&!memcmp(dst,image+at[i][0],at[i][1])&&dst[at[i][1]]==0x5a);
    }
    /* Nothing before the base was read, and nothing past the image is offered. */
    assert(drive[0].lowest==MW_BASE_BYTES/512&&!s.error);
    assert(mw_source_read(&s,FILE_BYTES,dst,1)&&s.error);
    /* One sector short of base plus image: passed over without a read. */
    attach(1,sectors-1,MW_BASE_BYTES);
    assert(mw_source_bind(&s,&bs,window,FILE_BYTES,0)==MW_SOURCE_NONE&&!drive[0].reads);
    /* The same image at sector 0, or another model's count there, is not it. */
    attach(1,sectors,0);
    assert(mw_source_bind(&s,&bs,window,FILE_BYTES,0)==MW_SOURCE_NONE&&drive[0].lowest==MW_BASE_BYTES/512);
    attach(1,sectors,MW_BASE_BYTES);
    assert(mw_source_bind(&s,&bs,window,FILE_BYTES,5)==MW_SOURCE_NONE);
    attach(2,sectors,MW_BASE_BYTES);
    assert(mw_source_bind(&s,&bs,window,FILE_BYTES,0)==MW_SOURCE_AMBIGUOUS);
    printf("source: image bound and read %llu bytes into its drive; sector 0, short and second drives refused\n",
           (unsigned long long)MW_BASE_BYTES);
}
int main(int argc,char **argv){
    assert(argc==2);
    FILE *f=fopen(argv[1],"rb");assert(f);
    image=room(FILE_BYTES);
    assert(fread(image,1,FILE_BYTES,f)==FILE_BYTES&&fgetc(f)==EOF);
    fclose(f);
    U pinned=0;
    for(U i=0;i<MW_STREAM_SPAN_COUNT;i++)pinned+=MW_STREAM_SPAN_ROOM(mw_stream_spans[i].bytes);
    cache=room(KEYS*MW_STREAM_SLOT_BYTES);pins=room(pinned);stage=room(MW_STREAM_STAGE_BYTES);
    window=room(MW_SOURCE_WINDOW);work=room(WORK+4096);
    stream();
    based();
    return 0;
}
