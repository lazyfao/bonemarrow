/* SPDX-License-Identifier: Apache-2.0
 * The physical profile against a fake firmware: drive selection, staged
 * reads, verified streaming, display, keyboard and whole sessions from entry
 * to return. Real tables, owner allocation, chat console and chooser.
 * Synthetic steps and codec. No device, no model, no firmware.
 */
#define _GNU_SOURCE
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#include "../src/physical.c"
#include "physical_case.h" /* tests/physical.py: a small image and its digests from hashlib */

/* ---- firmware ---- */
static const MwEfiGuid BLOCK={0x964e5b21,0x6459,0x11d2,{0x8e,0x39,0,0xa0,0xc9,0x69,0x72,0x3b}};
static const MwEfiGuid PATH={0x09576e91,0x6d3f,0x11d2,{0x8e,0x39,0,0xa0,0xc9,0x69,0x72,0x3b}};
static const MwEfiGuid GOP={0x9042a9de,0x23dc,0x4a38,{0x96,0xfb,0x7a,0xde,0xd0,0x80,0x51,0x6a}};
typedef struct {
    MwEfiBlock block;MwEfiMedia media;
    B path[96],sector0[512];
    const B *data;U data_bytes;      /* backing bytes, then sector0, then a pattern */
    long reads,fail_read,swap_read;  /* 1-based read to fail or to change the medium after */
    U sectors;
    int supported,no_path;
} Drive;
static Drive *drives[8];
static unsigned drive_count;
static U outstanding,peak,budget,pools,stalled,watches,watch_min=UINT64_MAX,watch_refused,scopes;
static struct { U at,pages; } owned[AREAS];
static int cpu_ok=1,clobber,no_gop;
static char said[1024];
static unsigned said_bytes,clears;

static U MW_EFI trap(void){abort();} /* Reset, WriteBlocks and FlushBlocks */
static B pattern(U off){return (B)((off*UINT64_C(0x9e3779b97f4a7c15))>>56);}
static U MW_EFI disk_read(MwEfiBlock *b,uint32_t media,U lba,U bytes,void *buf){
    Drive *d=(Drive*)b;
    assert(!stream.in_scope&&d->supported&&media==d->media.media_id);
    assert(bytes&&bytes%512==0&&bytes<=MW_SOURCE_WINDOW&&lba<=d->media.last_block&&
           bytes/512<=d->media.last_block-lba+1);
    if((uintptr_t)buf>UINT32_MAX)return MW_EFI_ERROR(9);
    assert(!((uintptr_t)buf&4095)&&(uintptr_t)buf<=UINT32_MAX-bytes);
    d->reads++;d->sectors+=bytes/512;
    if(d->reads==d->fail_read)return MW_EFI_ERROR(7);
    for(U i=0;i<bytes;i++){
        U off=lba*512+i;
        ((B*)buf)[i]=off<d->data_bytes?d->data[off]:off<512?d->sector0[off]:pattern(off);
    }
    if(d->reads==d->swap_read)d->media.media_id++;
    return 0;
}
enum { NVME=1, GPT, MBR, SATA, USB, EXTRA, OPEN };
/* PciRoot, Pci, then the message and media nodes of each kind. */
static Drive *drive(int kind,U sectors,U tensors){
    Drive *d=calloc(1,sizeof *d);assert(d&&drive_count<8);
    static const B root[]={2,1,12,0,0xd0,0x41,3,10,0,0,0,0, 1,1,6,0,0,3};
    static const B nvme[16]={3,23,16,0,1},sata[10]={3,18,10,0},usb[6]={3,5,6,0,2,0},end[]={0x7f,0xff,4,0};
    B hd[42]={4,1,42,0,1};unsigned n=0;
#define NODE(x) (memcpy(d->path+n,x,sizeof x),n+=sizeof x)
    NODE(root);
    if(kind==SATA)NODE(sata);else if(kind==USB)NODE(usb);else NODE(nvme);
    if(kind==GPT||kind==MBR){hd[40]=hd[41]=kind==GPT?2:1;NODE(hd);}
    if(kind==EXTRA)NODE(usb);
    if(kind!=OPEN)NODE(end);
#undef NODE
    d->block=(MwEfiBlock){0x20031,&d->media,trap,disk_read,trap,trap};
    d->media=(MwEfiMedia){.media_id=7+drive_count,.present=1,.partition=kind==GPT||kind==MBR,
                          .block_size=512,.io_align=kind==GPT?4096:0,.last_block=sectors-1};
    d->supported=kind==NVME||kind==GPT;
    memcpy(d->sector0,"GGUF\3\0\0\0",8);memcpy(d->sector0+8,&tensors,8);
    return drives[drive_count++]=d;
}
static void eject(void){
    for(unsigned i=0;i<drive_count;i++)free(drives[i]);
    drive_count=0;
}
static U largest=UINT64_MAX;
static int narrow;
static U MW_EFI fw_map(U *size,void *dst,U *key,U *stride,uint32_t *version){
    U map[18]={7,0,0,17,0,0, 4,0,0,5555555,0,0, 7,0,0,budget/4096-outstanding-17,0,0};
    assert(*size>=sizeof map);
    memcpy(dst,map,sizeof map);*size=sizeof map;*stride=48;*key=91;*version=1;return 0;
}
static U MW_EFI fw_pages(uint32_t type,uint32_t memory,U pages,U *at){
    assert(memory==2&&pages&&at&&(type==0||(type==1&&*at==UINT32_MAX)));
    if(type&&narrow&&pages>32)return MW_EFI_ERROR(9);
    if(pages*4096>largest)return MW_EFI_ERROR(14);
    if((outstanding+pages)*4096>budget)return MW_EFI_ERROR(9);
    void *p=mmap(NULL,pages*4096,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS|MAP_NORESERVE|(type?MAP_32BIT:0),-1,0);
    assert(p!=MAP_FAILED);
    for(unsigned i=0;i<AREAS;i++)if(!owned[i].at){
        owned[i].at=*at=(U)(uintptr_t)p;owned[i].pages=pages;outstanding+=pages;
        if(outstanding>peak)peak=outstanding;
        return 0;
    }
    abort();
}
static U MW_EFI fw_free(U at,U pages){
    for(unsigned i=0;i<AREAS;i++)if(owned[i].at==at){
        assert(owned[i].pages==pages);
        /* Nothing private is handed back: the window, workspace and transcript are clear. */
        for(unsigned k=0;k<AREAS;k++)if(area[k]==at&&k<WEIGHTS)
            for(U j=0;j<pages*512;j++)assert(!((const U*)(uintptr_t)at)[j]);
        assert(!munmap((void*)(uintptr_t)at,pages*4096));
        owned[i].at=0;outstanding-=pages;
        return 0;
    }
    abort();
}
static U MW_EFI fw_release(void *p){assert(p&&pools);pools--;free(p);return 0;}
static MwGopInfo modes[3]={{0,800,600,1,{0},800},{0,1920,1080,1,{0},1920},{0,1024,768,1,{0},1024}};
static MwGopMode gop_mode;
static Gop gop_fake;
static uint32_t display[1920*1080];
static unsigned mode_count=3,sets,blts;
static U MW_EFI gop_query(Gop *g,uint32_t k,U *size,MwGopInfo **info){
    assert(g==&gop_fake&&k<mode_count);
    *info=malloc(sizeof **info);assert(*info);**info=modes[k];*size=sizeof **info;pools++;
    return 0;
}
static U MW_EFI gop_set(Gop *g,uint32_t k){
    assert(g==&gop_fake&&k<mode_count);
    gop_mode.index=k;gop_mode.info=modes+k;sets++;
    memset(display,0,sizeof display);
    return 0;
}
/* UEFI Blt: 0 fills from one pixel, 2 copies rows of delta bytes. Pixels are blue, green, red, reserved. */
static U MW_EFI gop_blt(Gop *g,const uint32_t *p,uint32_t op,U sx,U sy,U dx,U dy,U w,U h,U delta){
    const MwGopInfo *i=gop_mode.info;
    assert(g==&gop_fake&&!stream.in_scope&&p&&w&&h&&dx<=i->w&&w<=i->w-dx&&dy<=i->h&&h<=i->h-dy);
    assert(op==0||(op==2&&delta==1024*4&&!sx&&sy+h<=768&&w==1024));
    for(U y=0;y<h;y++)for(U x=0;x<w;x++)
        display[(dy+y)*i->w+dx+x]=op?((const uint32_t*)((const B*)p+(sy+y)*delta))[x]:*p;
    blts++;
    return 0;
}
static Gop gop_fake={gop_query,gop_set,gop_blt,&gop_mode};
static int display_handle;
static int same(const MwEfiGuid *a,const MwEfiGuid *b){return !memcmp(a,b,16);}
static U MW_EFI fw_handle(void *h,const MwEfiGuid *g,void **out){
    if(h==&display_handle){
        if(no_gop||!same(g,&GOP))return MW_EFI_ERROR(3);
        *out=&gop_fake;return 0;
    }
    for(unsigned i=0;i<drive_count;i++)if(h==drives[i]){
        if(same(g,&BLOCK)){*out=&drives[i]->block;return 0;}
        if(same(g,&PATH)&&!drives[i]->no_path){*out=drives[i]->path;return 0;}
        return MW_EFI_ERROR(3);
    }
    abort();
}
static U MW_EFI fw_protocol(const MwEfiGuid *g,void *registration,void **out){
    if(g->a==0x3fdda605)return MW_EFI_ERROR(14);
    assert(same(g,&GOP)&&!registration);
    if(no_gop)return MW_EFI_ERROR(14);
    *out=&gop_fake;return 0;
}
static U MW_EFI fw_locate(uint32_t type,const MwEfiGuid *g,void *key,U *count,void ***list){
    assert(type==2&&same(g,&BLOCK)&&!key);
    if(!drive_count)return MW_EFI_ERROR(14);
    *list=malloc(drive_count*sizeof **list);assert(*list);pools++;
    for(unsigned i=0;i<drive_count;i++)(*list)[i]=drives[i];
    *count=drive_count;
    return 0;
}
static U MW_EFI fw_watch(U seconds,U code,U n,const uint16_t *data){
    assert(code==0x10001&&!n&&!data);
    watches++;if(seconds<watch_min)watch_min=seconds;
    return watches==watch_refused?MW_EFI_ERROR(3):0;
}
/* The user's hands. A script arrives while the editor waits; escape is a key during a model step. */
static const char *script;
static int escape,quiet;
static void next_turn(void);
static U MW_EFI fw_stall(U us){
    if(us==15000000)assert(!clears&&blts&&gop_mode.index!=0);
    if(us==5000000)assert(clears==1&&gop_mode.index==0);
    stalled+=us;
    if(us==8000&&!quiet&&(!script||!*script))next_turn();
    return 0;
}
static U MW_EFI key_read(Keyboard *k,MwEfiKey *out){
    assert(k&&!stream.in_scope);
    if(escape){escape=0;*out=(MwEfiKey){23,0};return 0;}
    if(!script||!*script)return MW_EFI_NOT_READY;
    char c=*script++;
    *out=c=='\033'?(MwEfiKey){23,0}:c<0?(MwEfiKey){(uint16_t)-c,0}:(MwEfiKey){0,(uint16_t)c};
    return 0;
}
static U MW_EFI con_text(Console *c,const uint16_t *s){
    assert(c&&s);
    while(*s&&said_bytes+1<sizeof said)said[said_bytes++]=(char)*s++;
    return 0;
}
static U MW_EFI con_clear(Console *c){assert(c);clears++;return 0;}
static Console console={0,con_text,{0},con_clear};
static Keyboard keyboard={0,key_read,0};
static Services services={.map=fw_map,.pages=fw_pages,.free_pages=fw_free,.release=fw_release,.handle=fw_handle,
    .stall=fw_stall,.watch=fw_watch,.locate=fw_locate,.protocol=fw_protocol};
static System firmware={.in=&keyboard,.out_handle=(U)(uintptr_t)&display_handle,.out=&console,.boot=&services};

/* ---- CPU, codec and model steps ---- */

int mw_test_cpu(void){return cpu_ok;}
U mw_test_id(void){return UINT64_MAX;}
void mw_test_snapshot(U *cr4,U *flags,uint32_t *mx){
    static U calls;
    *cr4=0x620|(clobber&&(calls++&1)?1u<<18:0);*flags=0x202;*mx=0x1f80;
}
int MW_ABI mw_vector_call(MwPure f,void *arg){
    scopes++;return f(arg);
}
__asm__(".pushsection .rodata\n.globl mw_tokenizer_blob_start,mw_tokenizer_blob_end\n"
        "mw_tokenizer_blob_start: .ascii \"stand-in codec\"\nmw_tokenizer_blob_end:\n.popsection");
int MW_TOK_ABI mw_tokenizer_open(const void *blob,U bytes,MwTokenizer *out){
    assert(blob==mw_tokenizer_blob_start&&bytes==14&&out==&codec);
    return 0;
}
/* Role markers become their real ids, every other byte one token. */
int MW_TOK_ABI mw_tokenizer_encode(const MwTokenizer *t,const void *text,U bytes,unsigned special,MwTokenWork *w){
    static const struct { const char *s;uint32_t id; } marks[]={
        {"<|im_start|>",248045},{"<|im_end|>",248046},{"<think>",248068},{"</think>",248069}};
    const char *p=text;
    assert(t==&codec&&special==1&&w==&input&&w->capacity==CONTEXT);
    w->count=0;
    for(U i=0;i<bytes;){
        uint32_t id=(B)p[i];U n=1;
        for(unsigned k=0;k<4;k++){
            U m=strlen(marks[k].s);
            if(bytes-i>=m&&!memcmp(p+i,marks[k].s,m)){id=marks[k].id;n=m;}
        }
        if(w->count==w->capacity){w->count=0;return MW_TOK_LIMIT;}
        w->ids[w->count++]=id;i+=n;
    }
    return 0;
}
int MW_TOK_ABI mw_tokenizer_piece(const MwTokenizer *t,uint32_t id,unsigned special,const B **piece,uint32_t *bytes){
    static B letter;
    assert(t==&codec&&!special&&id<127);
    letter=(B)id;*piece=&letter;*bytes=1;
    return 0;
}
int __real_mw_stream_load(MwStreamRead *);
/* The session's 6 GiB of shared weights are not read here. One staged read
 * proves the route from the provider to the selected drive. */
int __wrap_mw_stream_load(MwStreamRead *r){
    if(r!=&stream)return __real_mw_stream_load(r);
    const U off=mw_stream_spans[0].offset;
    assert(outstanding*4096+HEADROOM<=budget);
    assert(r->config.slots&&r->config.slots<=12288);
    if(budget>=80ull<<30)assert(r->config.slots==12288);
    if(budget==64ull<<30)assert(r->config.slots>10000&&r->config.pinned==MW_STREAM_SPAN_COUNT);
    if(budget==24ull<<30)assert(r->config.slots>3000&&r->config.pinned<MW_STREAM_SPAN_COUNT);
    if(budget<1ull<<30)assert(r->config.pinned<MW_STREAM_SPAN_COUNT&&r->config.stage);
    printf("RAM %llu MiB, allocated %llu MiB, pinned %llu/%llu, slots %llu\n",
        (unsigned long long)(budget>>20),(unsigned long long)(outstanding>>8),
        (unsigned long long)r->config.pinned,MW_STREAM_SPAN_COUNT,(unsigned long long)r->config.slots);
    fflush(stdout);
    assert(!r->ready&&!r->controller->fetch(r->controller->ctx,off+3,r->config.part[0],5000));
    for(unsigned i=0;i<5000;i++)assert(r->config.part[0][i]==pattern(off+3+i));
    r->ready=1;
    return 0;
}
static unsigned turn,steps,plan;
static float scores[VOCAB];
static uint32_t routes[MW_TEXT_MAX_LAYERS*8];
enum { FULL_QUIT, FULL_IDLE, WRONG_WEIGHTS, READ_ERROR, MEDIA_CHANGE };
static int fake_step(MwText *t,uint32_t token,const float **out,const uint32_t **route){
    const unsigned prompt=input.count;
    assert(t->rows==mw_workers_rows&&t->borrow==mw_stream_span&&t->group==mw_workers_group);
    assert(t==&owner&&!stream.in_scope&&t->pos<CONTEXT&&token<VOCAB);
    if(!steps)assert(token==(t->pos?248046u:248045u));
    if(plan>=WRONG_WEIGHTS){
        /* The owner asks for its first expert tile. Whatever the drive holds
         * there is read, checked against the pinned digest and refused. */
        const MwRole *e=&mw_text_model.layer[0].gate_exps;
        if(plan!=WRONG_WEIGHTS)drives[0]->fail_read=drives[0]->swap_read=0;
        if(plan==READ_ERROR)drives[0]->fail_read=drives[0]->reads+6;
        if(plan==MEDIA_CHANGE)drives[0]->swap_read=drives[0]->reads+6;
        assert(mw_stream_read(&stream,e->offset+5*e->bytes,t->packed,4096)==1);
        return MW_TEXT_READ;
    }
    steps++;t->pos++;
    t->rec[0]=t->conv[0]=t->pos;t->kv[0]=(uint16_t)t->pos;
    ((B*)t->rec)[t->state_bytes-1]=(B)t->pos;
    if(turn==4&&steps==3)escape=1;          /* during the prompt: cancel */
    if(turn==5&&steps==prompt+3)escape=1;   /* during the reply: stop */
    scores[248046]=turn==3&&steps==prompt+2?2:0;
    if(out)*out=scores;
    *route=routes;
    return 0;
}
int __wrap_mw_text_step(MwText *t,uint32_t id,const float **out,const uint32_t **route){
    return fake_step(t,id,out,route);
}
int __wrap_mw_text_advance(MwText *t,uint32_t id,const uint32_t **route){
    return fake_step(t,id,NULL,route);
}
static void state(unsigned pos){
    const MwText *t=&owner;
    assert(t->pos==pos&&t->rec[0]==pos&&t->conv[0]==pos&&t->kv[0]==pos&&((B*)t->rec)[t->state_bytes-1]==(B)pos);
}
/* 27 tokens frame "hi" in a new conversation; a later frame also closes the previous reply. */
static void next_turn(void){
    steps=0;
    switch(++turn){
    case 1:state(0);script="\r";break;                       /* nothing to send */
    case 2:state(0);script="<|im_end|>\r";break;             /* a role marker is refused */
    case 3:state(0);script="\033hi\r";break;                 /* two letters, then the model stops */
    case 4:state(29);script="more\r";break;                  /* cancelled while reading the prompt */
    case 5:state(29);script="\r";break;                      /* the draft came back; stop the reply */
    case 6:state(29+31+3);script="/clear\r";break;
    case 7:state(0);script="x\r";break;                      /* runs to the reply limit */
    case 8:state(26+512);script="x\r";break;
    case 9:state(538+28+512);script="x\r";break;
    case 10:state(1078+28+512);script="x\r";break;           /* the context ends the reply */
    case 11:state(2048);script="x\r";break;                  /* no room */
    case 12:
        state(2048);
        if(plan==FULL_QUIT)script="\033/quit\r";
        else quiet=1;                                        /* walk away with a draft on screen */
        break;
    default:abort();
    }
}

/* ---- staged reads and verified streaming over a small synthetic image ---- */
enum { SLOT=4096 };
static void small_image(void){
    static B file[FILE_BYTES],fixed[8192] __attribute__((aligned(64))),cache[2*SLOT] __attribute__((aligned(64))),
             work[4096] __attribute__((aligned(64)));
    static const MwTextModel model={.file_bytes=FILE_BYTES,.layers=LAYERS,.experts=EXPERTS,.layer=layers};
    for(unsigned i=0;i<FILE_BYTES;i++)file[i]=pattern(i^0x5555);
    memcpy(file,"GGUF\3\0\0\0\5\0\0\0\0\0\0\0",16);
    U at=UINT32_MAX;
    budget=1<<20;assert(!fw_pages(1,2,MW_SOURCE_WINDOW/4096,&at));
    B *window=(B*)(uintptr_t)at;
    for(int kind=0;kind<5;kind++){
        /* The image ends inside the last sector, which the drive need not extend past. */
        Drive *d=drive(NVME,(FILE_BYTES+511)/512,5);
        d->data=file;d->data_bytes=FILE_BYTES;
        MwSource src;MwStreamRead *r=calloc(1,sizeof *r);assert(r);
        assert(mw_source_bind(&src,&services,window,FILE_BYTES,5)==MW_SOURCE_OK&&d->reads==1&&!pools);
        assert(src.bytes==300032&&src.last_block==585&&!src.error);
        MwStreamSource provider={FILE_BYTES,window,&src,mw_source_read,NULL,MW_SOURCE_WINDOW};
        MwStreamConfig c={.model=&model,.spans=spans,.span_count=SPANS,.fixed_sha=fixed_sha,
            .expert_sha=expert_sha[0],.slot_bytes=SLOT,.slots=2,.part={cache,cache+SLOT},
            .part_count={1,1},.extent={{fixed,sizeof fixed}},.pinned=SPANS};
        _Static_assert(sizeof expert_sha==LAYERS*EXPERTS*32,"one digest per expert");
        assert(mw_stream_bind(r,&provider,&c,window+MW_SOURCE_WINDOW-4096,4096)==MW_STREAM_RANGE);
        assert(!mw_stream_bind(r,&provider,&c,work,sizeof work));
        if(kind==1)d->fail_read=3;
        if(kind==2)d->swap_read=3;
        if(kind==3)file[60001+1999]^=1;
        int e=mw_stream_load(r);
        if(kind==3)file[60001+1999]^=1;
        if(kind==1||kind==2){
            assert(e==1&&!r->ready&&src.error==MW_EFI_ERROR(kind==1?7:13)&&d->reads==3);
            assert(mw_source_read(&src,0,work,16)==1&&d->reads==3); /* latched, never retried */
        }else if(kind==3)assert(e==MW_STREAM_INTEGRITY&&!r->ready&&!src.error);
        else{
            assert(!e&&r->ready&&!src.error&&r->loaded_bytes==3033);
            /* Fixed roles, then expert tiles as the owner copies them: any offset, any length. */
            for(unsigned i=0;i<SPANS;i++){
                assert(!mw_stream_read(r,spans[i].offset+7,work+3,50)&&!memcmp(work+3,file+spans[i].offset+7,50));
            }
            long before=d->reads;
            const MwRole *g=&layers[0].gate_exps,*down=&layers[0].down_exps;
            for(unsigned key=0;key<3;key++)for(U off=0;off<1000;off+=250){
                assert(!mw_stream_read(r,g->offset+key*g->bytes+off,work+1,250)&&
                       !memcmp(work+1,file+g->offset+key*g->bytes+off,250));
            }
            assert(r->misses==3&&r->evictions==1&&!r->hits&&d->reads==before+9&&src.calls==3+9);
            /* Two slots hold experts 1 and 2: served again without the drive. */
            for(unsigned key=1;key<3;key++){
                assert(!mw_stream_read(r,g->offset+key*g->bytes,work,1000)&&!memcmp(work,file+g->offset+key*g->bytes,1000));
                assert(!mw_stream_read(r,down->offset+key*down->bytes+1,work,1499)&&
                       !memcmp(work,file+down->offset+key*down->bytes+1,1499));
            }
            assert(r->misses==3&&r->hits==2&&d->reads==before+9&&r->read_bytes==3*3500);
            if(kind==4){
                /* One flipped bit in an expert that is not cached. */
                file[40007+3*1500+11]^=1;
                assert(mw_stream_read(r,20001+3*1000,work,100)==1&&r->first_error==MW_STREAM_INTEGRITY);
                file[40007+3*1500+11]^=1;
                assert(mw_stream_read(r,101,work,8)==1&&!src.error);  /* nothing is lent afterwards */
            }else{
                /* The byte view itself: sub-sector starts, the padded tail, and refusals. */
                static B big[200000];
                assert(!mw_source_read(&src,511,big,sizeof big)&&!memcmp(big,file+511,sizeof big));
                assert(!mw_source_read(&src,FILE_BYTES-1,big,1)&&big[0]==file[FILE_BYTES-1]);
                assert(mw_source_read(&src,300032,big,1)==1&&src.error==MW_EFI_ERROR(2));
            }
        }
        free(r);eject();
    }
    assert(!fw_free(at,MW_SOURCE_WINDOW/4096)&&!outstanding);
    puts("staged reads: seven-segment digests from hashlib accepted; eviction, read error, medium change and two corruptions refused");
}

/* Two odd-offset 6 MiB + 63 spans, no pinned bytes. Preserve the first
 * borrowed matrix while fetching the second. Force five chunks per loan. */
static void staged_image(void){
    enum { N=(6<<20)+63, OFF=300021, END=OFF+2*N };
    static B file[END],stage_buf[MW_STREAM_STAGE_BYTES] __attribute__((aligned(64))),
             cache[SLOT] __attribute__((aligned(64))),work[4096];
    static const MwStreamSpan large[]={{OFF,N},{OFF+N,N}};
    static const MwTextModel model={.file_bytes=END,.layers=LAYERS,.experts=EXPERTS,.layer=layers};
    U at=UINT32_MAX;budget=1<<20;
    assert(!fw_pages(1,2,MW_SOURCE_WINDOW/4096,&at));
    B *window=(B*)at;
    memcpy(file,"GGUF\3\0\0\0\5\0\0\0\0\0\0\0",16);
    for(unsigned i=0;i<N;i++)file[END-1-i]=file[OFF+i]=i>=N-63?'x':(B)i;
    Drive *d=drive(NVME,(END+511)/512,5);d->data=file;d->data_bytes=END;
    MwSource src;
    assert(!mw_source_bind(&src,&services,window,END,5));
    MwStreamSource provider={END,window,&src,mw_source_read,NULL,MW_SOURCE_WINDOW};
    MwStreamConfig c={.model=&model,.spans=large,.span_count=2,.fixed_sha=staged_sha,
        .expert_sha=expert_sha[0],.slot_bytes=SLOT,.slots=1,.part={cache},.part_count={1}};
    MwStreamRead *r=calloc(1,sizeof *r);assert(r);
    assert(mw_stream_bind(r,&provider,&c,work,sizeof work)==MW_STREAM_RANGE);
    c.stage=cache;
    assert(mw_stream_bind(r,&provider,&c,work,sizeof work)==MW_STREAM_RANGE);
    c.stage=stage_buf;
    assert(!mw_stream_bind(r,&provider,&c,work,sizeof work)&&r->chunks==14);
    assert(!mw_stream_load(r)&&r->ready);
    const U n=MW_STREAM_LEND;
    const B *a=mw_stream_span(r,OFF+155,n),*b=mw_stream_span(r,OFF+N+51,n);
    assert(a&&b&&!memcmp(a,file+OFF+155,n)&&!memcmp(b,file+OFF+N+51,n));
    assert(r->staged_bytes==10*MW_STREAM_CHUNK);
    assert(mw_stream_span(r,OFF+177,11)==a+22);
    assert(!mw_stream_read(r,END-7,work,7)&&!memcmp(work,file+END-7,7));
    assert(!memcmp(a,file+OFF+155,n)&&r->staged_bytes==10*MW_STREAM_CHUNK+63);
    file[OFF+N-1]^=1;
    assert(!mw_stream_span(r,OFF+N-10,1)&&r->first_error==MW_STREAM_INTEGRITY);
    long reads=d->reads;
    assert(!mw_stream_span(r,OFF+155,n)&&reads==d->reads);
    free(r);eject();assert(!fw_free(at,MW_SOURCE_WINDOW/4096));
    puts("streamed fixed weights: independent chain, five-chunk loans, tail, reuse and changed chunk");
}

/* ---- drive selection ---- */
static void selection(void){
    const U image=mw_text_model.file_bytes,sectors=(image+511)/512,tensors=MW_MODEL_TENSORS;
    U at=UINT32_MAX;MwSource s;
    budget=1<<20;assert(!fw_pages(1,2,MW_SOURCE_WINDOW/4096,&at));
    B *window=(B*)(uintptr_t)at;
    assert(mw_source_bind(&s,&services,window,image,tensors)==MW_SOURCE_NONE&&!s.block&&!s.error);
    /* Every one of these starts with a perfect image header. None is ever read. */
    Drive *d;
    drive(SATA,sectors,tensors);drive(USB,sectors,tensors);drive(MBR,sectors,tensors);
    drive(EXTRA,sectors,tensors);drive(OPEN,sectors,tensors);
    d=drive(NVME,sectors,tensors);d->media.block_size=4096;d->supported=0;
    d=drive(NVME,sectors-1,tensors);d->supported=0;                      /* one sector short */
    d=drive(GPT,sectors,tensors);d->media.partition=0;d->supported=0;    /* path and medium disagree */
    assert(mw_source_bind(&s,&services,window,image,tensors)==MW_SOURCE_NONE&&!pools);
    for(unsigned i=0;i<drive_count;i++)assert(!drives[i]->reads);
    eject();
    d=drive(NVME,sectors,tensors);d->media.present=0;d->supported=0;
    d=drive(NVME,sectors,tensors);d->no_path=1;d->supported=0;
    d=drive(NVME,sectors,tensors);d->media.partition=1;d->supported=0;
    d=drive(NVME,sectors,tensors);d->media.io_align=8192;d->supported=0;
    assert(mw_source_bind(&s,&services,window,image,tensors)==MW_SOURCE_NONE);
    for(unsigned i=0;i<drive_count;i++)assert(!drives[i]->reads);
    eject();
    /* Supported media are asked for sector 0 once: another model, another file, a failed
     * read and a medium that changes under the read do not match. */
    drive(NVME,2*sectors,733);
    d=drive(NVME,sectors,tensors);d->sector0[0]='g';
    d=drive(GPT,sectors,tensors);d->sector0[4]=2;
    d=drive(NVME,sectors,tensors);d->fail_read=1;
    d=drive(GPT,sectors,tensors);d->swap_read=1;
    assert(mw_source_bind(&s,&services,window,image,tensors)==MW_SOURCE_NONE&&!s.block);
    for(unsigned i=0;i<drive_count;i++)assert(drives[i]->reads==1&&drives[i]->sectors==1);
    eject();
    /* One whole namespace beside another model, then one partition, then both. */
    drive(NVME,2*sectors,733);drive(SATA,sectors,tensors);
    Drive *whole=drive(NVME,sectors,tensors);
    assert(mw_source_bind(&s,&services,window,image,tensors)==MW_SOURCE_OK&&s.block==&whole->block);
    assert(s.bytes==sectors*512&&s.media_id==whole->media.media_id&&!window[0]&&!window[511]);
    whole->sector0[1]='?';
    Drive *partition=drive(GPT,sectors+2048,tensors);
    assert(mw_source_bind(&s,&services,window,image,tensors)==MW_SOURCE_OK&&s.block==&partition->block);
    whole->sector0[1]='G';
    assert(mw_source_bind(&s,&services,window,image,tensors)==MW_SOURCE_AMBIGUOUS&&!s.block&&!s.error&&!pools);
    assert(mw_source_read(&s,0,window,512)==1);
    eject();
    assert(!fw_free(at,MW_SOURCE_WINDOW/4096)&&!outstanding);
    puts("drive selection: only 512-byte NVMe namespaces and GPT partitions are read, one match required");
}

/* ---- display and keyboard ---- */
static void use_mode(uint32_t k){gop_mode=(MwGopMode){mode_count,k,modes+k,sizeof *modes,0,0};sets=blts=0;}
static void screen(void){
    static uint32_t picture[1024*768];
    for(unsigned i=0;i<1024*768;i++)picture[i]=i*2654435761u>>8;
    /* 800x600 is too small: take 1024x768, not the larger mode listed before it. */
    use_mode(0);
    assert(!mw_efi_screen_open(&firmware)&&gop_mode.index==2&&sets==1&&!pools);
    for(unsigned i=0;i<1024*768;i++)assert(display[i]==0x141c25);
    mw_screen_copy(picture,100,300);
    assert(!memcmp(display+100*1024,picture+100*1024,200*4096)&&display[99*1024]==0x141c25&&display[300*1024]==0x141c25);
    /* Firmware keys as the editor's codes. */
    static const struct { MwEfiKey key;int code; } map[]={
        {{0,'a'},'a'},{{0,'~'},'~'},{{0,' '},' '},{{0,8},8},{{0,9},9},{{0,13},13},{{0,23},WORD},{{0,21},27},
        {{23,0},27},{{3,0},RIGHT},{{4,0},LEFT},{{5,0},HOME},{{6,0},END},{{8,0},DELETE_KEY},{{9,0},PGUP},
        {{10,0},PGDN},{{11,0},HELP},{{1,0},0},{{2,0},0},{{0,0x416},0},{{0,127},0},{{0,10},0}};
    for(unsigned i=0;i<sizeof map/sizeof *map;i++){
        char one[2]={map[i].key.ch?(char)map[i].key.ch:(char)-map[i].key.scan,0};
        if(map[i].key.ch>127)continue;
        script=one;assert(mw_screen_key()==map[i].code&&!mw_screen_key());
    }
    U prior=watches;
    for(unsigned i=0;i<256;i++){script="x";assert(mw_screen_key()=='x');}
    assert(watches>=prior+2); /* no idle gap at all */
    script="ab";assert(!mw_screen_stop()&&!*script);
    script="a\033b";assert(mw_screen_stop()==1&&!*script&&!mw_screen_stop());
    script=NULL;
    mw_efi_screen_close();mw_efi_screen_close();
    assert(gop_mode.index==0&&sets==2&&clears==1&&!mw_efi_screen_expired());
    mw_screen_copy(picture,0,768);assert(blts==2);                 /* closed: nothing is drawn */
    /* A larger current mode is kept and the picture centred. */
    use_mode(1);
    assert(!mw_efi_screen_open(&firmware)&&gop_mode.index==1&&!sets);
    mw_screen_copy(picture,0,768);
    for(unsigned y=0;y<1080;y++)for(unsigned x=0;x<1920;x++){
        int inside=y>=156&&y<156+768&&x>=448&&x<448+1024;
        assert(display[y*1920+x]==(inside?picture[(y-156)*1024+x-448]:0x141c25));
    }
    watch_refused=watches+1;
    for(unsigned i=0;i<128&&!mw_efi_screen_error();i++)(void)mw_screen_key();
    assert(mw_efi_screen_error()==MW_EFI_ERROR(3));watch_refused=0;
    mw_efi_screen_close();assert(!sets&&clears==2);
    mode_count=1;use_mode(0);
    assert(mw_efi_screen_open(&firmware)==-1&&!sets&&!blts);
    mode_count=3;no_gop=1;
    assert(mw_efi_screen_open(&firmware)==-1);
    no_gop=0;clears=0;
    puts("display and keyboard: mode choice, centring, restore, key codes and stop");
}

/* ---- whole sessions ---- */
static U refuse_watch;
static U run(unsigned what,U memory){
    plan=what;turn=steps=0;script=NULL;escape=quiet=0;
    said_bytes=0;memset(said,0,sizeof said);
    budget=memory;stalled=watches=scopes=clears=0;watch_min=UINT64_MAX;watch_refused=refuse_watch;
    use_mode(0);
    U e=mw_physical_main(&firmware,&firmware);
    /* Whatever happened: every page returned, the firmware's mode back, no pool
     * left behind, the watchdog never disabled and no scope left open. */
    assert(!outstanding&&!pools&&!held&&!bs&&!stream.in_scope&&gop_mode.index==0);
    assert(watches&&watch_min==MW_WATCHDOG_SECONDS);
    for(unsigned i=0;i<AREAS;i++)assert(!area[i]&&!owned[i].at);
    return e;
}
static int told(const char *s){return strstr(said,s)!=NULL;}
static void sessions(void){
    const U image=mw_text_model.file_bytes,sectors=(image+511)/512,gib=UINT64_C(1)<<30;
    /* No watchdog, no session: nothing is opened, read or reserved. */
    drive(NVME,sectors,MW_MODEL_TENSORS);
    refuse_watch=1;
    assert(run(FULL_QUIT,64*gib)==MW_EFI_ERROR(3)&&told("watchdog")&&!sets&&!scopes&&!drives[0]->reads&&watches==2);
    refuse_watch=0;eject();
    cpu_ok=0;
    assert(run(FULL_QUIT,64*gib)==MW_EFI_ERROR(3)&&told("lacks AVX2")&&told("Status 8000000000000003")&&!sets&&!scopes);
    cpu_ok=1;clobber=1;
    assert(run(FULL_QUIT,64*gib)==MW_EFI_ERROR(3)&&told("lacks AVX2")&&!sets&&scopes==1);
    clobber=0;no_gop=1;
    assert(run(FULL_QUIT,64*gib)==MW_EFI_ERROR(3)&&told("graphics output")&&stalled==20000000);
    no_gop=0;
    assert(run(FULL_QUIT,64*gib)==MW_EFI_ERROR(14)&&told("No NVMe drive")&&sets==2&&clears==1);
    assert(told("Returning to firmware in 5 seconds")&&stalled==20000000);
    drive(SATA,sectors,MW_MODEL_TENSORS);drive(NVME,sectors,733);
    assert(run(FULL_QUIT,64*gib)==MW_EFI_ERROR(14)&&told("No NVMe drive")&&!drives[0]->reads&&drives[1]->reads==1);
    drive(NVME,sectors,MW_MODEL_TENSORS);drive(GPT,sectors,MW_MODEL_TENSORS);
    assert(run(FULL_QUIT,64*gib)==MW_EFI_ERROR(3)&&told("More than one drive")&&drives[2]->reads==1);
    eject();
    /* The right drive, but a machine with too little free memory. */
    drive(SATA,sectors,MW_MODEL_TENSORS);
    Drive *d=drive(GPT,sectors+34,MW_MODEL_TENSORS);
    assert(run(FULL_QUIT,384ull<<20)==MW_EFI_ERROR(9)&&told("Not enough free memory")&&d->reads==1&&!turn);
    eject();
    /* Each conversation in its own process, as each boot starts from a fresh image. */
    for(unsigned what=FULL_QUIT;what<=MEDIA_CHANGE+1;what++){
        fflush(stdout);
        pid_t child=fork();assert(child>=0);
        if(child){
            int status=0;
            assert(waitpid(child,&status,0)==child&&WIFEXITED(status)&&!WEXITSTATUS(status));
            continue;
        }
        drive(NVME,sectors,MW_MODEL_TENSORS);drive(USB,sectors,MW_MODEL_TENSORS);
        /* A later refusal to arm the watchdog ends the conversation at the next step. */
        if(what>MEDIA_CHANGE)refuse_watch=40;
        if(what==WRONG_WEIGHTS)largest=256ull<<20;
        narrow=what==FULL_IDLE;
        U memory=what==FULL_IDLE?640ull<<20:what==WRONG_WEIGHTS?24*gib:what==MEDIA_CHANGE?96*gib:64*gib;
        U e=run(what>MEDIA_CHANGE?FULL_QUIT:what,memory);
        d=drives[0];
        assert(!drives[1]->reads&&d->reads>1&&sets==2&&clears==1);
        /* The last picture handed to firmware is the closing screen, not the conversation. */
        if(what==FULL_QUIT){
            assert(!e&&turn==12&&told("session ended")&&!mw_efi_screen_expired());
        }
        if(what==FULL_IDLE){
            assert(area_bytes[WINDOW]==131072&&!source.ticks[MW_SMALL]);
            /* Fifteen minutes of waits after the last key, the watchdog kept fed, then /quit typed for us. */
            assert(!e&&turn==12&&told("no key for a while")&&mw_efi_screen_expired());
            assert(stalled>=MW_IDLE_SECONDS*UINT64_C(1000000)&&stalled<(MW_IDLE_SECONDS+2)*UINT64_C(1000000));
            assert(MW_IDLE_SECONDS==900&&watches>800);
        }
        if(what==WRONG_WEIGHTS)assert(e==MW_EFI_ERROR(27)&&told("do not match the pinned model")&&stalled>=20000000);
        if(what==READ_ERROR)assert(e==MW_EFI_ERROR(7)&&told("Reading the model drive")&&told("Status 8000000000000007"));
        if(what==MEDIA_CHANGE)assert(e==MW_EFI_ERROR(13)&&told("Reading the model drive"));
        if(what>=WRONG_WEIGHTS&&what<=MEDIA_CHANGE)assert(turn==3&&told("Returning to firmware in 5 seconds")&&stalled>=20000000);
        if(what>MEDIA_CHANGE)assert(e==MW_EFI_ERROR(3)&&told("watchdog")&&turn>=3);
        _exit(0);
    }
    puts("sessions: refusals, low memory, chat to /quit, idle return, wrong weights, read error, medium change and watchdog refusal");
}
int main(void){
    assert(mw_numeric_supported());
    scores['A']=1;
    small_image();
    staged_image();
    selection();
    screen();
    sessions();
    puts("PHYSICAL_PROFILE_FAKE_FIRMWARE_PASS");
    return 0;
}
