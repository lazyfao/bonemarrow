/* SPDX-License-Identifier: Apache-2.0 */
#include "efi_screen.h"
#include "local_chat.h"

static const MwEfiGuid gop_guid={0x9042a9de,0x23dc,0x4a38,{0x96,0xfb,0x7a,0xde,0xd0,0x80,0x51,0x6a}};
static Services *bs;
static Console *out;
static Keyboard *in;
static Gop *gop;
static uint32_t original,changed;
static U left,top;
static unsigned waits,expired,typed,polls;
static U failure;
static void record(U e){if(e&&!failure)failure=e;}
U mw_efi_screen_error(void){return failure;}

static int fits(const MwGopInfo *i,U size){
    return i&&size>=sizeof *i&&i->w>=MW_WIDTH&&i->h>=MW_HEIGHT&&i->w<=16384&&i->h<=16384;
}
int mw_efi_screen_open(System *st){
    if(gop||!st||!st->boot||!st->out||!st->in||!st->in->read||!st->out->clear||!st->out->text)return -1;
    failure=polls=0;
    Services *s=st->boot;Gop *g=0;
    if(!s->handle||!s->protocol||!s->release||!s->stall||!s->watch)return -1;
    /* The console's own display first: with several adapters it is the one
     * the firmware menu uses. */
    if((!st->out_handle||s->handle((void*)st->out_handle,&gop_guid,(void**)&g)||!g)&&
       (s->protocol(&gop_guid,0,(void**)&g)||!g))return -1;
    if(!g->query||!g->set||!g->blt||!g->mode||g->mode->count>4096)return -1;
    const uint32_t first=g->mode->index;
    if(!fits(g->mode->info,g->mode->size)){
        /* Exactly 1024x768 when offered, otherwise the smallest that fits. */
        uint32_t best=UINT32_MAX;U area=UINT64_MAX;
        for(uint32_t k=0;k<g->mode->count;k++){
            MwGopInfo *i=0;U size=0;
            if(g->query(g,k,&size,&i)||!i)continue;
            if(fits(i,size)&&(U)i->w*i->h<area){best=k;area=(U)i->w*i->h;}
            s->release(i);
        }
        if(best==UINT32_MAX||g->set(g,best))return -1;
        if(!fits(g->mode->info,g->mode->size)){g->set(g,first);return -1;}
        changed=1;
    }
    bs=s;out=st->out;in=st->in;gop=g;original=first;
    left=(g->mode->info->w-MW_WIDTH)/2;top=(g->mode->info->h-MW_HEIGHT)/2;
    waits=expired=typed=0;
    static const uint32_t paper=0x141c25;
    record(g->blt(g,&paper,0,0,0,0,0,g->mode->info->w,g->mode->info->h,0));
    return 0;
}
void mw_efi_screen_close(void){
    if(!gop)return;
    if(changed)record(gop->set(gop,original));
    record(out->clear(out));
    gop=0;changed=0;
}
int mw_efi_screen_expired(void){return expired!=0;}
void mw_screen_copy(const uint32_t *pixels,unsigned first,unsigned end){
    if(!gop||first>=end||end>MW_HEIGHT)return;
    record(gop->blt(gop,pixels,2,0,first,left,top+first,MW_WIDTH,end-first,MW_WIDTH*4));
}
/* One queued key. 0 when the queue is empty or the keyboard fails. */
static int poll(int *code){
    MwEfiKey k={0,0};
    U e=in->read(in,&k);
    if(e){if(e!=MW_EFI_NOT_READY)record(e);return 0;}
    static const uint8_t scan[]={[3]=RIGHT,[4]=LEFT,[5]=HOME,[6]=END,[8]=DELETE_KEY,
                                 [9]=PGUP,[10]=PGDN,[11]=HELP,[23]=27};
    int c=0;
    if(k.ch>=32&&k.ch<=126)c=k.ch;
    else if(k.ch==8||k.ch==9||k.ch==13)c=k.ch;
    else if(k.ch==23)c=WORD;              /* Ctrl+W, where firmware reports it */
    else if(k.ch==21)c=27;                /* Ctrl+U */
    else if(!k.ch&&k.scan<sizeof scan)c=scan[k.scan];
    *code=c;
    return 1;
}
int mw_screen_key(void){
    /* Close help, discard the draft, then leave as the user would. */
    static const char quit[]="\033\033/quit\r";
    /* A key resets the idle timeout, never the watchdog refresh interval. */
    if(!(++polls&127))record(bs->watch(MW_WATCHDOG_SECONDS,0x10001,0,0));
    if(expired||failure){
        if(typed<sizeof quit-1)return quit[typed++];
        return 0;
    }
    int c=0;
    if(!poll(&c))return 0;
    waits=0;
    return c;
}
int mw_screen_stop(void){
    int stop=0,c=0;
    for(unsigned i=0;i<128&&poll(&c);i++)stop|=c==27;
    return stop||failure;
}
void mw_screen_drain(void){(void)mw_screen_stop();}
void mw_screen_wait(void){
    enum { MS=8 };
    record(bs->stall(MS*1000));
    /* Stall lasts at least as long as asked, so this never fires early. */
    if(++waits>=MW_IDLE_SECONDS*1000u/MS)expired=1;
}
#if defined(MW_LOCAL_CHECK) || defined(MW_LOCAL_FIXTURE)
void mw_screen_event(const char *name,unsigned pos,unsigned n){(void)name;(void)pos;(void)n;}
#endif
