/* SPDX-License-Identifier: Apache-2.0
 * BoneMarrow on a physical machine: one returning UEFI application.
 *
 * Firmware stays in charge from start to finish. It reads the drive (Block
 * I/O), draws (Graphics Output), supplies keys and takes every page back when
 * we return on /quit, idle timeout or a failed check. MP Services runs
 * matrix rows on the enabled processors.
 * Only the arithmetic scope uses vector state, with interrupts held and
 * the firmware's CPU state restored before anything else runs.
 *
 * The conversation loop follows native_text.c, the virtual machine's owner.
 * Same chat frame, stops, greedy choice, rollback and limits. Keep the lines
 * between the "chat frame" marks identical in both files; tests/physical.py
 * compares them.
 *
 * MW_FLASH_NEXT selects Qwen3.8-Flash-Next instead: its own chat frame and
 * stops from next_chat.h, 512 experts a layer, the first shard's exact header
 * checked before anything else is read, and the n-gram table verified block
 * by block as it is used. Everything else is the same loop.
 */
#include "efi_screen.h"
#include "efi_workers.h"
#include "efi_source.h"
#include "local_chat.h"
#include "stream_read.h"
#include "text_cycle_probe.h"
#include "text_math.h"
#include "tokenizer.h"
#include "numeric.h"
#include "bulk_memory.h"
#include "text_model.h"   /* generated role metadata, not weights */
#include "stream_model.h" /* fixed spans, slot geometry, extent digests */
#include "row_history.h"  /* expected persistent state size */
#include "source_model.h" /* tensor count in the image header */
#ifdef MW_FLASH_NEXT
#include "next_chat.h"
#include "image_sha256.h"
#define USED 10u
#define EXPERT_SHA mw_stream_expert_sha256
_Static_assert(MW_REPLY_MAX==128&&MW_CHAT_LIMIT==128,"Flash Next answers end within 128 selections, the stop included");
#else
#define USED 8u
#define EXPERT_SHA mw_stream_expert_sha256[0]
#endif
/* The reader samples need 4 MiB in one piece, in whole cache slots. */
#define SAMPLE_SLOTS ((MW_STREAM_SLOT_BYTES+(4u<<20)-1)/MW_STREAM_SLOT_BYTES)
#if !defined(MW_EFI_STREAM) || !defined(MW_STREAM122) || !defined(MW_STREAM_SHA7) || !defined(MW_LOCAL_CHAT) || !defined(MW_PHASE3)
#error "the physical profile is the 122B returning stream with the chat console"
#endif
typedef uint8_t B;
#define CONTEXT MW_CONTEXT_MAX
#define VOCAB 248320u
enum { WINDOW,WORK,BACKUP,LOG,WEIGHTS,AREAS=WEIGHTS+MW_STREAM_EXTENTS+MW_STREAM_PARTS+1 };
_Static_assert(MW_TOK_CONTEXT==CONTEXT&&
               MW_TEXT_BIAS==0,"physical 122B capacities");
extern const B mw_tokenizer_blob_start[],mw_tokenizer_blob_end[];
static Services *bs;
static const uint16_t *stage;
static U area[AREAS],area_bytes[AREAS];
static unsigned held;
static MwSource source;
static MwStreamRead stream;
static MwText owner;
static MwTokenizer codec;
static MwTokenWork input;
static U fed,unwatched;

/* Firmware resets a hung machine. A refusal to arm ends the session at the next step. */
static void alive(void){
    U e=bs->watch(MW_WATCHDOG_SECONDS,0x10001,0,0);
    if(e&&!unwatched)unwatched=e;
}
static int MW_ABI scope(void *context,MwPure fn,void *arg){
    (void)context;
    if(!fn||stream.in_scope)return MW_TEXT_SCOPE;
    stream.in_scope=1;
    int rc=mw_scoped(fn,arg);
    stream.in_scope=0;
    return rc;
}
/* Every model byte comes through here, outside any scope. */
static int MW_ABI fetch(void *context,U off,void *dst,U n){
    if(unwatched||stream.in_scope||mw_source_read(context,off,dst,n))return 1;
    if((fed>>28)!=((fed+n)>>28))alive();
    fed+=n;
    return unwatched!=0;
}

static U reserve(unsigned upto){
    for(;held<upto;held++){
        const U pages=(area_bytes[held]+4095)/4096;
        U at=held==WINDOW?UINT32_MAX:0;
        /* AllocateMaxAddress below 4 GiB for the window, AllocateAnyPages
         * otherwise. EfiLoaderData. */
        U e=bs->pages(held==WINDOW,2,pages,&at);
        if(e)return e;
        if(!at||(at&4095)||at>UINT64_MAX-pages*4096||(held==WINDOW&&at>UINT32_MAX-(pages*4096-1))){
            bs->free_pages(at,pages);return MW_EFI_ERROR(9);
        }
        area[held]=at;
    }
    return 0;
}
/* EFI conventional pages, after the display, transfer window and MP storage.
 * Keep room for firmware drivers, events and the changing memory map. */
#define HEADROOM (64ull<<20)
static U available(void){
    static U map[16384];
    U size=sizeof map,key,stride,bytes=0;
    uint32_t version;
    if(!bs->map||bs->map(&size,map,&key,&stride,&version)||size>sizeof map||
       stride<40||(stride&7)||size%stride)return 0;
    for(U i=0;i<size;i+=stride){
        U *entry=map+i/8;
        if((uint32_t)entry[0]!=7)continue;
        if(entry[3]>(UINT64_MAX-bytes)/4096)return 0;
        bytes+=entry[3]*4096;
    }
    return bytes;
}
static U rounded(U n){return (n+4095)&~UINT64_C(4095);}
static U take(U n,U *left){
    if(rounded(n)>*left||held==AREAS)return MW_EFI_ERROR(9);
    area_bytes[held]=n;
    U e=reserve(held+1);
    if(!e)*left-=rounded(n);
    return e;
}
/* Shrink optional allocations on fragmentation. One slot is mandatory,
 * even on a machine that has to stream every fixed span. Where a slot is
 * shorter than the reader samples, enough of them to hold those. */
static U weights(MwStreamConfig *c,U left){
    U room[MW_STREAM_EXTENTS]={0},used[MW_STREAM_EXTENTS];
    uint16_t order[MW_STREAM_MAX_SPANS];
    U e=take(SAMPLE_SLOTS*MW_STREAM_SLOT_BYTES,&left);
    if(e)return e;
    c->part[0]=(B*)area[held-1];
    c->part_count[0]=c->slots=SAMPLE_SLOTS;
    if((e=take(MW_STREAM_STAGE_BYTES,&left)))return e;
    c->stage=(B*)area[held-1];
    mw_stream_order(c->spans,c->span_count,order);
    U need=0;
    for(U i=0;i<c->span_count;i++)need+=MW_STREAM_SPAN_ROOM(c->spans[i].bytes);
    unsigned extents=0;
    U cap=1ull<<30;
    while(need&&left&&extents<MW_STREAM_EXTENTS){
        U n=need<cap?need:cap;
        if(n>left)n=left;
        e=take(n,&left);
        if(e){
            if(e!=MW_EFI_ERROR(9)&&e!=MW_EFI_ERROR(14))return e;
            cap=n/2;
            if(cap<4096)break;
            continue;
        }
        room[extents]=rounded(n);
        c->extent[extents++].at=(B*)area[held-1];
        need-=n;
    }
    /* The sum of free bytes can be sufficient while no individual hole
     * fits the last span. Give the packer another extent if possible. */
    if(!need&&extents<MW_STREAM_EXTENTS&&left&&
       mw_stream_pack(c->spans,order,c->span_count,room,extents,used,NULL,NULL)){
        U n=c->spans[order[c->span_count-1]].bytes+128;
        if(n>cap)n=cap;
        if(n>left)n=left;
        e=take(n,&left);
        if(e&&e!=MW_EFI_ERROR(9)&&e!=MW_EFI_ERROR(14))return e;
        if(!e){
            room[extents]=rounded(n);
            c->extent[extents++].at=(B*)area[held-1];
        }
    }
    /* Keep the most frequently reused small roles ahead of large matrices.
     * A partial last extent may still have space for whole experts. */
    c->pinned=c->span_count;
    while(mw_stream_pack(c->spans,order,c->pinned,room,extents,used,NULL,NULL))c->pinned--;
    unsigned parts=1;
    for(unsigned i=0;i<extents;i++){
        c->extent[i].bytes=used[i];
        U n=(room[i]-used[i])/c->slot_bytes;
        if(n){
            c->part[parts]=c->extent[i].at+used[i];
            c->part_count[parts++]=n;
            c->slots+=n;
        }
    }
#ifndef MW_FLASH_NEXT /* whose table always passes through the stage */
    if(c->pinned==c->span_count){
        /* The staging allocation itself can hold another expert. */
        c->part[parts]=c->stage;
        c->part_count[parts++]=MW_STREAM_STAGE_BYTES/c->slot_bytes;
        c->slots+=MW_STREAM_STAGE_BYTES/c->slot_bytes;
        c->stage=NULL;
    }
#endif
    U limit=(U)c->model->layers*c->model->experts;
    cap=256;
    while(c->slots<limit&&parts<MW_STREAM_PARTS&&cap){
        U n=limit-c->slots;
        if(n>cap)n=cap;
        if(n>left/c->slot_bytes)n=left/c->slot_bytes;
        if(!n)break;
        e=take(n*c->slot_bytes,&left);
        if(e){
            if(e!=MW_EFI_ERROR(9)&&e!=MW_EFI_ERROR(14))return e;
            cap=n/2;continue;
        }
        c->part[parts]=(B*)area[held-1];
        c->part_count[parts++]=n;
        c->slots+=n;
    }
    return 0;
}
/* Weights are public. The transfer window, workspace, transcript and prompt tokens are cleared. */
static U release(void){
    U error=0;
    while(held){
        --held;
        if(held<WEIGHTS)mw_bulk_zero((void*)area[held],area_bytes[held]);
        U e=bs->free_pages(area[held],(area_bytes[held]+4095)/4096);
        if(e&&!error)error=e;
        area[held]=0;
    }
    mw_bulk_zero(&input,sizeof input);
    return error;
}
static const uint16_t no_watchdog[]=L"Firmware refused to arm its watchdog timer";
static U broken(void){
    if(unwatched){stage=no_watchdog;return unwatched;}
    if(source.error){stage=L"Reading the model drive";return source.error;}
    if(mw_workers_error()){stage=L"Dispatching firmware processors";return mw_workers_error();}
    if(stream.first_error==MW_STREAM_INTEGRITY){
        stage=L"Weights on the drive do not match the pinned model";return MW_EFI_ERROR(27);
    }
    if(stream.first_error){stage=L"Expert cache";return MW_EFI_ERROR(21);}
    stage=L"Model arithmetic";return MW_EFI_ERROR(21);
}
#ifndef MW_FLASH_NEXT
#define STOPS stops,5
/* ---- chat frame: begin ---- */
static const uint32_t stops[]={248044,248046,248063,248064,248065};
/* The previous assistant stop wasn't fed. Append the role boundary only
 * when a complete new frame and its reply reserve have been admitted. */
static int terminal_encode(const B *line,unsigned n){
    static const B boundary[]="<|im_end|>\n";
    static const B start[]="<|im_start|>user\n";
    static const B end[]="<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    B frame[256+sizeof boundary+sizeof start+sizeof end];
    unsigned k=0,prior=owner.pos!=0;
    if(prior)for(unsigned i=0;i<sizeof boundary-1;i++)frame[k++]=boundary[i];
    for(unsigned i=0;i<sizeof start-1;i++)frame[k++]=start[i];
    for(unsigned i=0;i<n;i++)frame[k++]=line[i];
    for(unsigned i=0;i<sizeof end-1;i++)frame[k++]=end[i];
    MwTokenWork *w=&input;w->capacity=CONTEXT;
    int rc=mw_tokenizer_encode(&codec,frame,k,1,w);
    if(rc)return rc;
    static const uint32_t tags[]={248046,248045,248046,248045,248068,248069};
    unsigned next=1-prior;
    for(unsigned i=0;i<w->count;i++)if(w->ids[i]>=MW_TOK_BASE){
        if(next==6||w->ids[i]!=tags[next++])return MW_TOK_REFUSED;
    }
    if(next!=6)return MW_TOK_REFUSED;
    return 0;
}
/* ---- chat frame: end ---- */
#else
#define STOPS mw_next_stops,MW_NEXT_STOP_COUNT
static int terminal_encode(const B *line,unsigned n){
    input.capacity=CONTEXT;
    return mw_next_chat_encode(&codec,line,n,owner.pos!=0,&input);
}
/* The first shard is metadata alone. Its exact bytes name the model before
 * memory is sized or a weight is read. */
static U header(void){
    static B room[64u<<10];
    MwImageHash h={0};
    B seen[32];
    for(U at=0;at<MW_SOURCE_HEADER_BYTES;){
        U n=MW_SOURCE_HEADER_BYTES-at;
        if(n>sizeof room)n=sizeof room;
        if(fetch(&source,at,room,n)||mw_image_slice(&h,room,n,at+n==MW_SOURCE_HEADER_BYTES?seen:NULL))return broken();
        at+=n;
    }
    unsigned different=0;
    for(unsigned i=0;i<32;i++)different|=(unsigned)(seen[i]^mw_source_header_sha256[i]);
    if(!different)return 0;
    stage=L"The drive's model header is not the pinned Flash Next header";
    return MW_EFI_ERROR(27);
}
#endif
static int command(const B *line,unsigned n,const char *cmd){
    unsigned i=0;while(i<n&&cmd[i]&&line[i]==(B)cmd[i])i++;
    return i==n&&!cmd[i];
}
static int stepped(const MwText *t,unsigned pos,const uint32_t *routes){
    return !t->failed&&t->pos==pos&&routes&&!stream.first_error&&!source.error&&!unwatched;
}
/* Esc is honoured between model steps, never inside one. A cancelled prompt
 * restores the conversation state from before its first token. */
static U generate(unsigned limit){
    MwText *t=&owner;MwTokenWork *w=&input;
    const float *scores=NULL;const uint32_t *routes=NULL;
    const unsigned count=w->count,base=t->pos;
    B *work=(B*)area[WORK];
    if(t->state_bytes!=MW_ROW_STATE_BYTES||t->rec!=(float*)work)return broken();
    B *checkpoint=(B*)area[BACKUP];
    mw_bulk_copy(checkpoint,t->rec,t->state_bytes);
    const U before_reads=stream.read_bytes;
    stream.turn_read_ticks=0;
    for(unsigned i=0;i<count;i++){
        int e=i+1==count?mw_text_step(t,w->ids[i],&scores,&routes):mw_text_advance(t,w->ids[i],&routes);
        if(e||!stepped(t,base+i+1,routes))return broken();
        alive();
        mw_chat_cpus(mw_workers_observed(),mw_workers_enabled(),mw_workers_async());
        mw_chat_stats(stream.used,stream.hits,stream.misses,stream.read_bytes-before_reads,stream.turn_read_ticks);
        if(mw_screen_stop()){
            mw_bulk_copy(t->rec,checkpoint,t->state_bytes);
            t->pos=base;
            mw_chat_cancel();
            return 0;
        }
        mw_chat_prompt(t->pos);
    }
    unsigned selected=0,eog=0;
    while(selected<limit){
        if(mw_screen_stop())break;
        MwCycleChoice choice;
        if(mw_cycle_choose(scores,VOCAB,MW_TOK_ELIGIBLE,STOPS,&choice))return broken();
        selected++;
        if(choice.eog){eog=1;break;}
        scores=NULL;routes=NULL;
        int e=selected==limit?mw_text_advance(t,choice.token,&routes):mw_text_step(t,choice.token,&scores,&routes);
        if(e||!stepped(t,base+count+selected,routes))return broken();
        alive();
        const B *piece;uint32_t n;
        if(mw_tokenizer_piece(&codec,choice.token,0,&piece,&n))return broken();
        mw_chat_cpus(mw_workers_observed(),mw_workers_enabled(),mw_workers_async());
        mw_chat_stats(stream.used,stream.hits,stream.misses,stream.read_bytes-before_reads,stream.turn_read_ticks);
        mw_chat_piece(piece,n,t->pos,MW_CHAT_LIMIT-selected);
    }
    mw_chat_end(!eog&&selected<limit?INTERRUPTED:eog,t->pos,MW_CHAT_LIMIT-selected);
    return 0;
}
static U terminal(void){
    MwText *t=&owner;MwTokenWork *w=&input;
    for(;;){
        B line[256];uint32_t n=0;
        alive();
        if(unwatched||mw_chat_read(line,&n,t->pos,MW_CHAT_LIMIT)||n>sizeof line)return broken();
        if(command(line,n,"/quit"))return 0;
        if(command(line,n,"/clear")){
            MwTextCleared c={0};
            if((t->pos&&mw_cycle_clear_checked(t,&c))||t->pos||!t->ready||t->failed||
               t->state_bytes!=MW_ROW_STATE_BYTES)return broken();
            mw_chat_notice(CLEARED);
            continue;
        }
        const unsigned base=t->pos;
        int enc=!n||line[0]=='/'?MW_TOK_REFUSED:terminal_encode(line,n);
        if(enc==MW_TOK_DATA){stage=L"Tokenizer data";return MW_EFI_ERROR(21);}
        unsigned limit=MW_REPLY_MAX;
        unsigned room=enc||base>=CONTEXT||w->count>=CONTEXT-base?0:CONTEXT-base-w->count;
        if(limit>room)limit=room;
        if(!limit){
            mw_chat_notice(enc&&enc!=MW_TOK_LIMIT?INVALID:FULL);
            continue;
        }
        mw_chat_cpus(0,mw_workers_enabled(),0);
        mw_chat_bound(limit);
        mw_chat_accept(w->count);
        stage=L"Starting processors";
        U e=mw_workers_begin();
        if(e)return e;
        e=generate(limit);
        U joined=mw_workers_end();
        if(joined){stage=L"Joining processors";return joined;}
        if(e)return e;
    }
}
/* Stall is the only clock firmware promises. Good enough for the meters. */
static U tsc_hz(void){
    U start=mw_chat_ticks();
    if(bs->stall(100000))return 0;
    U hz=(mw_chat_ticks()-start)*10;
    return hz>=100000000&&hz<=UINT64_C(20000000000)?hz:0;
}
static U session(System *st,int *display){
    stage=L"This CPU or firmware lacks AVX2, FMA, F16C or XSAVE";
    if(!mw_cpu_ready())return MW_EFI_ERROR(3);
    stage=L"Firmware has no 1024x768 graphics output or no keyboard";
    if(mw_efi_screen_open(st))return MW_EFI_ERROR(3);
    *display=1;
    mw_chat_boot("Looking for the model drive...",0);
    if(mw_efi_screen_error())return mw_efi_screen_error();
    const MwTextModel *m=&mw_text_model;
    U work=mw_text_bytes(m,CONTEXT,MW_TEXT_PACKED_MAX);
    stage=L"Model tables";
#ifdef MW_FLASH_NEXT
    /* Roles and layout come from two generators over the same headers. */
    if((uintptr_t)mw_stream_manifest_end-(uintptr_t)mw_stream_manifest_start!=MW_STREAM_MANIFEST_BYTES||
       MW_STREAM_MANIFEST_BYTES!=32*(1+(U)m->layers*m->experts+(mw_stream_table.bytes+MW_STREAM_BLOCK-1)/MW_STREAM_BLOCK)||
       mw_stream_table.offset!=m->ple_embd.offset||mw_stream_table.bytes!=m->ple_embd.bytes||
       !work||m->vocab!=VOCAB||m->used!=USED||m->layers!=MW_TEXT_MAX_LAYERS)return MW_EFI_ERROR(2);
#else
    if(!work||m->vocab!=VOCAB||m->used!=USED||m->layers!=MW_TEXT_MAX_LAYERS||
       (U)m->layers*m->experts!=sizeof mw_stream_expert_sha256/32)return MW_EFI_ERROR(2);
#endif
    area_bytes[WINDOW]=MW_SOURCE_WINDOW;
    stage=L"No memory below 4 GiB for the transfer window";
    U e=reserve(WINDOW+1);
    if(e==MW_EFI_ERROR(9)||e==MW_EFI_ERROR(14)){
        area_bytes[WINDOW]=MW_NVM_BOUNCE_BYTES;
        e=reserve(WINDOW+1);
    }
    if(e)return e;
    switch(mw_source_bind(&source,bs,(B*)area[WINDOW],m->file_bytes,MW_MODEL_TENSORS)){
    case MW_SOURCE_OK:break;
#ifdef MW_FLASH_NEXT
    case MW_SOURCE_NONE:
        stage=L"No NVMe drive or GPT partition with 512-byte sectors holds the Flash Next image";
        return MW_EFI_ERROR(14);
    case MW_SOURCE_AMBIGUOUS:
        stage=L"More than one drive holds the Flash Next image. Leave one attached";
        return MW_EFI_ERROR(3);
#else
    case MW_SOURCE_NONE:
        stage=L"No NVMe drive or GPT partition with 512-byte sectors starts with the 122B image";
        return MW_EFI_ERROR(14);
    case MW_SOURCE_AMBIGUOUS:
        stage=L"More than one drive starts with the 122B image. Leave one attached";
        return MW_EFI_ERROR(3);
#endif
    default:
        stage=L"Listing drives";return source.error?source.error:MW_EFI_ERROR(3);
    }
#ifdef MW_FLASH_NEXT
    mw_chat_boot("Checking the model header...",0);
    if((e=header()))return e;
#endif
    mw_chat_boot("Checking processors and memory...",0);
    stage=L"Checking firmware processors";
    if((e=mw_workers_open(bs))){stage=mw_workers_stage();return e;}
    stage=L"Not enough free memory for model state, streaming buffers and firmware";
    U free_bytes=available();
    if(free_bytes<=HEADROOM)return MW_EFI_ERROR(9);
    U left=free_bytes-HEADROOM;
    static MwStreamConfig config;
    mw_bulk_zero(&config,sizeof config);
    config.model=m;config.spans=mw_stream_spans;config.span_count=MW_STREAM_SPAN_COUNT;
    config.fixed_sha=mw_stream_fixed_sha256;config.expert_sha=EXPERT_SHA;
    config.slot_bytes=MW_STREAM_SLOT_BYTES;
#ifdef MW_FLASH_NEXT
    config.table=mw_stream_table;config.table_sha=mw_stream_block_sha256;
#endif
    if((e=take(work,&left))||(e=take(MW_ROW_STATE_BYTES,&left))||
       (e=take(sizeof(MwChatLog),&left))||(e=weights(&config,left)))return e;
    U total=0;
    for(unsigned i=0;i<held;i++)total+=rounded(area_bytes[i]);
    static MwStreamSource provider;
    provider=(MwStreamSource){m->file_bytes,(void*)area[WINDOW],&source,fetch,mw_workers_hash,area_bytes[WINDOW]};
    stage=L"Model tables";
    if(mw_stream_bind(&stream,&provider,&config,(void*)area[WORK],area_bytes[WORK]))return MW_EFI_ERROR(2);
    alive();
    if(unwatched)return broken();
    /* Probe high memory if present. Each sample starts 192 bytes into a
     * sector like the expert planes, so direct interiors need not be page aligned. */
    B *sample=config.part[0];
    for(unsigned i=0;i<MW_STREAM_PARTS&&config.part_count[i];i++){
        if(config.part_count[i]<SAMPLE_SLOTS)continue;
        B *last=config.part[i]+(config.part_count[i]-SAMPLE_SLOTS)*config.slot_bytes;
        if((uintptr_t)last>(uintptr_t)sample)sample=last;
    }
    if(area_bytes[WINDOW]==MW_SOURCE_WINDOW&&
       mw_source_choose(&source,m->head.offset,sample,SAMPLE_SLOTS*config.slot_bytes))return broken();
    /* Every fixed byte is read and its digest matched before any use. */
    if(mw_stream_load(&stream))return broken();
    alive();
    stage=L"Model workspace";
    if(mw_text_init(&owner,m,CONTEXT,(void*)area[WORK],work,MW_TEXT_PACKED_MAX,mw_stream_read,&stream,scope,0)||
       !owner.ready||owner.failed||owner.pos||owner.state_bytes!=MW_ROW_STATE_BYTES)return MW_EFI_ERROR(21);
    owner.rows=mw_workers_rows;owner.group=mw_workers_group;owner.borrow=mw_stream_span;
    stage=L"Tokenizer data";
    if(mw_tokenizer_open(mw_tokenizer_blob_start,(uintptr_t)mw_tokenizer_blob_end-(uintptr_t)mw_tokenizer_blob_start,&codec))
        return MW_EFI_ERROR(21);
    mw_chat_start((MwChatLog*)area[LOG],(unsigned)(total>>20),tsc_hz());
    mw_chat_reader(source.mode,source.ticks);
    mw_chat_capacity(free_bytes>>20,config.slots);
    mw_chat_cpus(0,mw_workers_enabled(),0);
    return terminal();
}
static void say(Console *o,const uint16_t *s){o->text(o,s);}
U MW_EFI mw_physical_main(void *image,System *st){
    (void)image;
    if(!st||!st->boot||!st->out||!st->out->text||!st->boot->watch||!st->boot->stall||
       !st->boot->pages||!st->boot->free_pages||bs)return MW_EFI_ERROR(2);
    bs=st->boot;unwatched=0;stage=no_watchdog;
    alive();
    int display=0;
    U e=unwatched?unwatched:session(st,&display);
    U closed=mw_workers_close();
    if(!e&&closed){stage=L"Closing firmware processors";e=closed;}
    U io_closed=mw_source_close(&source);
    if(!e&&io_closed){stage=L"Closing drive events";e=io_closed;}
    /* Paint over the conversation before its picture buffer goes back with the image. */
    mw_chat_boot("Returning to firmware...",100);
    mw_bulk_zero(&owner,sizeof owner);mw_bulk_zero(&stream,sizeof stream);
    U freed=release();
    if(!e&&freed){stage=L"Returning memory to firmware";e=freed;}
    /* Returning the original graphics mode can drop remote console video.
     * Keep the failure readable before that switch, not just afterwards. */
    int shown=e&&display&&!mw_efi_screen_error();
    if(shown){
        mw_chat_failure(stage,e);
        bs->stall(15000000);
    }
    mw_efi_screen_close();
    if(!e&&mw_efi_screen_error()){stage=L"Firmware console or timer";e=mw_efi_screen_error();}
    Console *o=st->out;
    if(!e)say(o,mw_efi_screen_expired()?L"BoneMarrow closed: no key for a while.\r\n":L"BoneMarrow session ended.\r\n");
    else{
        uint16_t code[]=L"\r\nStatus 0000000000000000. ";
        for(unsigned i=0;i<16;i++)code[9+i]="0123456789ABCDEF"[(e>>(60-4*i))&15];
        say(o,L"BoneMarrow stopped: ");say(o,stage);say(o,code);
        say(o,shown?L"Returning to firmware in 5 seconds.\r\n":L"Returning to firmware in 20 seconds.\r\n");
        alive();
        bs->stall(shown?5000000:20000000);
    }
    bs=NULL;
    return e;
}
