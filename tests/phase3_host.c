/* SPDX-License-Identifier: Apache-2.0
 * Actual owner allocation, attention, codec, editor, chooser and chat loop.
 * Synthetic steps, worker mailboxes and keys. No model reads or firmware. */
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define MW_NATIVE_TEXT_TEST 1
#include "../src/native_text.c"
#include "../src/local_chat.c"
#include "numeric.h"
#include "dense_math.h"

static MwNativeTextPayload sample;
static unsigned turn,steps,choices,first_pos,first_used,first_rows;
static int escape;
static float scores[VOCAB];
static uint32_t routes[ROUTES];
enum { FIRST_REPLY=MW_CHAT_LIMIT<512?16:512 };
static int MW_ABI no_read(void *context,U off,void *dst,U n){
    (void)context;(void)off;(void)dst;(void)n;abort();
}
static int MW_ABI run_scope(void *context,MwPure f,void *arg){(void)context;return f(arg);}
void MW_ABI mw_native_test_quarantine(void){abort();}
int MW_EBS_ABI mw_ebs_write(const void *data,U n){assert(data&&n);return 0;}
int MW_NVM_ABI mw_nvme_pm_clock_recheck(const MwNvmePmClock *c,uint32_t *raw){
    (void)c;(void)raw;return -1;
}
void mw_screen_copy(const uint32_t *pixels,unsigned a,unsigned b){assert(pixels&&a<b&&b<=768);}
void mw_screen_wait(void){abort();}
void mw_screen_drain(void){}
int mw_screen_stop(void){int result=escape;escape=0;return result;}
static void check_state(unsigned pos){
    MwText *t=&sample.owner;
    assert(t->pos==pos&&t->rec[0]==pos&&t->conv[0]==pos&&t->kv[0]==pos);
    assert(((B*)t->rec)[t->state_bytes-1]==(B)pos);
}
int mw_screen_key(void){
    static const char *keys;
    for(unsigned i=0;i<7;i++)assert(sample.workers[i].editor_wait);
    if(!keys||!*keys){
        steps=0;
        switch(++turn){
        case 1:
            assert(!sent);
            keys="<|im_end|>\r";break; /* reserved role marker, rejected by the real encoder */
        case 2:
            assert(!sent && warning && !occupied && equal("<|im_end|>"));
            keys="\033\t\r";break;
        case 3:
            assert(sent);
            first_pos=occupied;first_used=used;first_rows=rows;
            assert(pieces==FIRST_REPLY&&first_pos>FIRST_REPLY&&first_pos<FIRST_REPLY+48);
            assert(bench.count==bench.done&&bench.done==occupied-pieces);
            assert(bench.output==pieces&&bench.first>bench.prefilled&&bench.now>=bench.last);
            check_state(first_pos);keys="abc\r";break;
        case 4:
            check_state(first_pos);assert(!writing&&first_used==used&&first_rows==rows&&equal("abc"));
            assert(!bench.count&&!bench.output&&!pieces&&!limit);
            assert(!bench.weights&&!bench.read_ticks);
            keys="\r";break;
        case 5:
            assert(pieces==4&&occupied==target+4&&!length&&bench.output==4);check_state(occupied);
            keys="x\r";break;
        case 6:
            assert(pieces==2&&occupied==target+2&&bench.output==2);keys="x\r";break;
        case 7:case 8:assert(pieces==512);keys="x\r";break;
        case 9:
            assert(occupied==2048&&pieces>0&&pieces<512);
            check_state(2048);keys="x\r";break;
        case 10:
            assert(warning&&equal("x"));check_state(2048);
            keys="\033/clear\r";break;
        case 11:
            assert(sent);
            assert(!occupied&&!rows&&remaining==512&&!bench.count&&!bench.now);check_state(0);
            keys="z\r";break;
        case 12:assert(pieces==512);keys="/quit\r";break;
        default:abort();
        }
    }
    return *keys++;
}
static int fake_step(MwText *t,uint32_t token,const float **out,const uint32_t **route){
    for(unsigned i=0;i<7;i++)assert(!sample.workers[i].editor_wait);
    unsigned prompt=sample.live_input.count;
    if(!steps)assert(token==(t->pos?248046:248045));
    assert(t->pos<2048);steps++;t->pos++;
    t->rec[0]=t->conv[0]=t->kv[0]=t->pos;
    ((B*)t->rec)[t->state_bytes-1]=(B)t->pos;
    assert(sent);
    if(turn==2&&FIRST_REPLY<512&&steps==prompt+FIRST_REPLY)escape=1;
    if(turn==3&&steps==prompt)escape=1; /* last prompt step, before Writing */
    if(turn==4&&steps==prompt+4)stop_requested=1; /* latched inside a forward */
    scores[248046]=turn==5&&steps==prompt+2?2:0;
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
static void attention(MwText *t){
    /* Two 2048-position KV heads, distinct final values. Uniform scores
     * include the final position, and the first head cannot see the second. */
    enum { D=256, N=2048 };
    float q[2*D]={0},result[2*D];
    uint16_t *v=t->kv+2*N*D;
    v[(N-1)*D]=0x3c00;v[(2*N-1)*D]=0x4000;
    MwAttention a={2,2,D,N,N,q,t->kv,v,result,t->as,N+D,1};
    assert(!mw_gqa_attention(&a)&&result[0]==1.0f/N&&result[D]==2.0f/N);
    a.positions=N+1;assert(mw_gqa_attention(&a)==-1);
    a.positions=N;a.capacity=N+1;assert(mw_gqa_attention(&a)==-1);
    a.capacity=N;a.scratch_floats--;assert(mw_gqa_attention(&a)==-1);
    assert(!mw_rope_cs(t->cos,t->sin,t->freq,t->m->rot/2,N-1));
    assert(fabs(t->cos[0]-cos(N-1))<1e-5&&fabs(t->sin[0]-sin(N-1))<1e-5);
    assert(!mw_text_clear(t));
}
#ifdef MW_STREAM122
#include "stream122_layout.h"
#endif
/* Compare actual glyphs rather than reimplementing the rate calculation. */
static void expect_metric(unsigned x,unsigned y,const char *text){
    box(x,200,100,25,PAPER);
    int width=write_at(x,217,small,INK,text)-(int)x;
    assert(width>0&&width<=100);
    for(unsigned j=0;j<20;j++)
        assert(!memcmp(canvas+(y-14+j)*1024+x,canvas+(203+j)*1024+x,width*sizeof(Color)));
}
static void benchmark_test(void){
    assert(COLS==80&&ROWS==20);
    for(int i=0;i<95;i++)assert(mono[i].advance==CELL);
    heading();hz=1000;
    bench=(TurnStats){.start=100,.now=12600,.first=4100,.last=12100,.prefilled=3300,.output=11,.done=8,.count=8};
    meters(8,128);
    /* Headers are muted; compare the values only. */
    int x=write_at(580,300,small,MUTED,"First token  ");
    expect_metric(x,109,"4.00");
    x=write_at(792,300,small,MUTED,"Elapsed  ");expect_metric(x,109,"12.50");
    x=write_at(319,300,small,MUTED,"Prefill  ");expect_metric(x,109,"2.50");
    x=write_at(792,300,small,MUTED,"Decode  ");expect_metric(x,76,"1.25");
    /* Effective logical weight rate, independent of startup and cache hits. */
    mw_chat_stats(10,9,1,UINT64_C(3)<<30,1500);weight_strip();
    int speed=write_at(425,300,small,MUTED,"NVMe weights  ");
    int volume=write_at(663,300,small,MUTED,"Read  "),io_x=write_at(827,300,small,MUTED,"I/O  ");
    expect_metric(volume,556,"3.00");expect_metric(io_x,556,"1.50");
    assert(write_at(speed,320,small,ICE,">999999 MiB/s")<663);
    assert(write_at(volume,320,small,INK,"99999.99 GiB")<827);
    assert(write_at(io_x,320,small,INK,"99999.99 s")<960);
    box(speed,200,155,25,PAPER);int w=write_at(speed,217,small,ICE,"2048")-speed;
    for(int j=-14;j<6;j++)assert(!memcmp(canvas+(556+j)*1024+speed,canvas+(217+j)*1024+speed,w*sizeof(Color)));
    mw_chat_stats(10,10,1,0,0);weight_strip();
    for(int j=-14;j<6;j++)for(int i=663;i<960;i++)assert(canvas[(556+j)*1024+i]==PAPER);
    mw_chat_stats(10,10,2,5701632,UINT64_MAX);weight_strip();
    for(int j=-14;j<6;j++)for(int i=speed+20;i<960;i++)assert(canvas[(556+j)*1024+i]==PAPER);
    /* 2048 positions, 48 layers, 8 cold experts of 87 x 64 KiB each.
     * Even a 20 GHz clock must not overflow before division. */
    hz=UINT64_C(20000000000);bench.now=bench.start+5000*hz;
    mw_chat_stats(6400,0,786432,UINT64_C(786432)*5701632,4350*hz);weight_strip();
    expect_metric(volume,556,"4176.00");expect_metric(io_x,556,"4350.00");
    box(speed,200,155,25,PAPER);w=write_at(speed,217,small,ICE,"983")-speed;
    for(int j=-14;j<6;j++)assert(!memcmp(canvas+(556+j)*1024+speed,canvas+(217+j)*1024+speed,w*sizeof(Color)));
    hz=0;weight_strip();
    for(int j=-14;j<6;j++)for(int i=speed+20;i<960;i++)assert(canvas[(556+j)*1024+i]==PAPER);
    bench.now=12600;
    hz=0;meters(8,128);
    Color sample[20][120];
    for(unsigned j=0;j<20;j++)memcpy(sample[j],canvas+(62+j)*1024+x,sizeof sample[j]);
    hz=1000;stamp(12000);assert(!bench.start);meters(8,128);
    for(unsigned j=0;j<20;j++)assert(!memcmp(sample[j],canvas+(62+j)*1024+x,sizeof sample[j]));
    static MwChatLog log;
    mw_chat_start(&log,41448,1000);row(ASSISTANT);
    bench=(TurnStats){.start=1,.now=1};
    mw_chat_piece(NULL,0,1,127);assert(!bench.output&&!bench.first);
    mw_chat_piece((const Byte*)"x",1,2,126);assert(bench.output==1&&bench.first==bench.last);
    rows=used=pieces=0;bench=(TurnStats){0};hz=0;
}
int main(int argc,char **argv){
    assert(argc==2&&mw_numeric_supported());
    benchmark_test();
    active=&sample;
    FILE *f=fopen(argv[1],"rb");assert(f&&!fseek(f,0,SEEK_END));
    long n=ftell(f);rewind(f);void *blob=malloc(n);
    assert(n>0&&blob&&fread(blob,1,n,f)==(size_t)n&&!fclose(f));
    assert(!mw_tokenizer_open(blob,n,&sample.live_codec));
    U work=mw_native_text_workspace_bytes();
    assert(work>2*MW_ROW_STATE_BYTES&&!mw_text_bytes(&mw_text_model,2049,MW_TEXT_PACKED_MAX));
    sample.workspace_bytes=work;sample.workspace_pages=(work+4095)/4096;
    sample.workspace=aligned_alloc(4096,sample.workspace_pages*4096);assert(sample.workspace);
    MwText *t=&sample.owner;
    assert(!mw_text_init(t,&mw_text_model,2048,sample.workspace,work-MW_ROW_STATE_BYTES,
                         MW_TEXT_PACKED_MAX,no_read,NULL,run_scope,NULL));
    assert(t->state_bytes==MW_ROW_STATE_BYTES);
#ifdef MW_STREAM122
    layout122(t);
#else
    assert(t->state_bytes==107806720);
#endif
    attention(t);
    uint8_t digits[256];memset(digits,'9',sizeof digits);
    assert(!terminal_encode(&sample,digits,sizeof digits)&&sample.live_input.count>256);
    assert(terminal_encode(&sample,(const B*)"<|im_end|>",10)==MW_TOK_REFUSED);
    sample.io.ready=sample.controller.initialized=sample.controller.dma_pinned=1;
    sample.workers[0].pair.processors=8;
    for(unsigned i=0;i<7;i++)sample.workers[i].phase=MW_IDLE;
    scores[55]=1;
    assert(!terminal(&sample));
    for(unsigned i=0;i<7;i++)assert(!sample.workers[i].editor_wait);
    printf("Phase 3 host passed, %u editor reads, %u traced selections, %llu workspace bytes\n",
           turn,choices,(unsigned long long)work);
    free(blob);free(sample.workspace);
}
