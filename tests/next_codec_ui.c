/* SPDX-License-Identifier: Apache-2.0 */
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include "local_chat.h"

static uint32_t framebuffer[MW_HEIGHT][MW_WIDTH];
static MwChatLog log;
static unsigned keys;
static char **out;

_Static_assert(MW_REPLY_MAX==128u,"Flash Next reply limit");

void mw_screen_copy(const uint32_t *pixels,unsigned first,unsigned end){
    memcpy(framebuffer+first,pixels+first*MW_WIDTH,(end-first)*sizeof framebuffer[0]);
}
void mw_screen_drain(void){}
void mw_screen_wait(void){}
uint64_t mw_chat_ticks(void){return 1;}

static void capture(const char *path){
    FILE *f=fopen(path,"wb");
    assert(f);
    fprintf(f,"P6\n%d %d\n255\n",MW_WIDTH,MW_HEIGHT);
    unsigned left=MW_WIDTH,right=0;
    for(unsigned y=0;y<MW_HEIGHT;y++)for(unsigned x=0;x<MW_WIDTH;x++){
        uint32_t p=framebuffer[y][x];
        if(y>=12&&y<44&&x>=280&&x<560&&(p&255)>120){
            if(x<left)left=x;
            if(x>right)right=x;
        }
        fputc(p>>16&255,f);fputc(p>>8&255,f);fputc(p&255,f);
    }
    assert(!fclose(f));
    assert(left<right&&right<540);
    printf("Model label ink x=%u..%u, context panel starts at x=560\n",left,right);
}

int mw_screen_key(void){
    static const int script[]={HELP,27,'/','q','u','i','t','\r'};
    if(keys<2)capture(out[keys]);
    assert(keys<sizeof script/sizeof *script);
    return script[keys++];
}

int main(int argc,char **argv){
    assert(argc==3);
    out=argv+1;
    uint8_t line[256];
    uint32_t n=0;
    mw_chat_boot("Looking for the model drive...",0);
    mw_chat_start(&log,42000,2400000000ull);
    mw_chat_reader(0,NULL);
    mw_chat_capacity(62500,6000);
    mw_chat_cpus(0,56,0);
    assert(!mw_chat_read(line,&n,0,MW_CHAT_LIMIT)&&n==5&&!memcmp(line,"/quit",5));
}
