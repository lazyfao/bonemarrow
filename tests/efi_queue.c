/* SPDX-License-Identifier: Apache-2.0
 * Delay firmware writes until completion. Complete a pair backwards. */
#include "efi_source.h"
#include <stdio.h>
#include <assert.h>
#include <string.h>
#include <stdlib.h>
#define ERR MW_EFI_ERROR
static unsigned char data[20<<20],window[MW_SOURCE_WINDOW] __attribute__((aligned(4096)));
static MwEfiMedia media={.present=1,.media_id=1,.block_size=512,.last_block=sizeof(data)/512-1,.io_align=64};
static unsigned issued,joined,live,peak,created,closed,direct,refuse,fault,wait_error,media_change,corrupt,small;
static U read_sync(MwEfiBlock *,uint32_t,U,U,void *) MW_EFI;
static MwEfiBlock disk={.media=&media,.read=read_sync};
typedef struct { MwReadToken *token; U at,n; void *dst; unsigned id; int done; } Event;
static Event ev[2];
static U MW_EFI create(uint32_t kind,U tpl,void *fn,void *ctx,void **out){
    assert(!kind&&!tpl&&!fn&&!ctx&&created<2);*out=ev+created++;return 0;
}
static U MW_EFI close_event(void *a){assert(!live&&!((Event*)a)->token);closed++;return 0;}
static void bounds(U lba,U n,void *buf){
    assert(n&&n<=MW_SOURCE_CHUNK&&!(n%512)&&lba*512+n<=sizeof data&&!((uintptr_t)buf%64));
    if(buf!=window&&buf!=window+MW_SOURCE_CHUNK)direct++;
}
static U MW_EFI read_sync(MwEfiBlock *b,uint32_t id,U lba,U n,void *buf){
    assert(b==&disk&&id==media.media_id);bounds(lba,n,buf);
    if(small&&n>131072)return ERR(4);
    memcpy(buf,data+512*lba,n);return 0;
}
static U MW_EFI submit(MwBlock2 *b,uint32_t id,U lba,MwReadToken *t,U n,void *buf){
    assert(b->media==&media&&id==media.media_id&&t->status==MW_EFI_NOT_READY);
    bounds(lba,n,buf);Event *p=t->event;assert(!p->token);
    if(++issued==refuse||small)return ERR(9);
    *p=(Event){t,lba*512,n,buf,issued,0};live++;if(peak<live)peak=live;return 0;
}
static U MW_EFI check(void *event){
    Event *p=event;assert(p->token&&live);
    for(int i=1;i>=0;i--){
        Event *e=ev+i;
        if(e->token&&!e->done){
            memcpy(e->dst,data+e->at,e->n);
            if(e->id==corrupt)((unsigned char*)e->dst)[e->n/2]^=1;
            if(e->id==media_change)media.media_id++;
            e->token->status=e->id==fault?ERR(7):0;e->done=1;
        }
    }
    assert(p->done);p->token=NULL;live--;joined++;return 0;
}
static U MW_EFI wait(U count,void **events,U *index){
    assert(count==1);*index=0;
    if(wait_error&&((Event*)*events)->id==wait_error)return ERR(2);
    return check(*events);
}
int main(void){
    Services bs={.create=create,.wait=wait,.check=check,.close=close_event};
    MwBlock2 q={.media=&media,.read=submit};
    unsigned char *slot=aligned_alloc(4096,5<<20);assert(slot);
    for(U i=0;i<sizeof data;i++)data[i]=(i*1999u+i/541u)^(i>>18);
    for(unsigned test=0;test<7;test++){
        media.media_id=1;
        MwSource s={.block=&disk,.media_id=1,.last_block=media.last_block,.window=window,.bytes=sizeof data,.io2=&q,.bs=&bs};
        created=closed=live=peak=issued=joined=direct=0;
        refuse=test==1||test==2?2:0;fault=test==2?1:0;
        wait_error=test==3;media_change=test==4;corrupt=test==5;small=test==6;
        int bad=mw_source_choose(&s,192,slot,5<<20);
        assert(!live&&created==2);
        if(test==0){
            assert(!bad&&direct&&peak==2&&joined==issued);
            for(unsigned i=0;i<MW_MODES;i++){
                assert(s.ticks[i]);s.mode=i;
                for(unsigned offset=0;offset<512;offset+=31){
                    U n=2162688+offset;unsigned char *p=slot+4096+offset%64;
                    p[-1]=17;p[n]=99;
                    assert(!mw_source_read(&s,offset,p,n)&&!memcmp(p,data+offset,n));
                    assert(p[-1]==17&&p[n]==99&&!live);
                }
                assert(!mw_source_read(&s,sizeof data-1,slot,1)&&slot[0]==data[sizeof data-1]);
            }
            s.mode=MW_DIRECT_QUEUE;refuse=issued+2;
            assert(mw_source_read(&s,0,slot,2<<20)&&s.error==ERR(9)&&!live);
            assert(mw_source_read(&s,0,slot,512)&&issued==refuse);
        }else if(test==1)assert(!bad&&!s.ticks[MW_QUEUE]&&s.ticks[MW_DIRECT_QUEUE]&&joined+1==issued);
        else if(test==6)assert(!bad&&s.mode==MW_SMALL&&s.ticks[0]&&!s.ticks[1]&&!s.ticks[2]&&!s.ticks[3]&&!s.ticks[4]);
        else assert(bad&&s.error==ERR(test==2?7:test==3?2:test==4?13:27));
        assert(!mw_source_close(&s)&&closed==2&&!live);
    }
    free(slot);puts("EFI queue: all five paths, reversed pairs, edges, late error, wait failure, fallback and corruption passed");
}
