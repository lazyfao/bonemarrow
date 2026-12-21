/* SPDX-License-Identifier: Apache-2.0
 * Native console. Pixel coordinates in the single admitted mode, baselines
 * for text. Integer coverage blending in RAM, write-only scanout.
 */
#include "local_chat.h"
#ifdef MW_EFI_STREAM
#include "efi_source.h"
#endif
typedef uint32_t Color;
typedef uint8_t Byte;
typedef struct { Byte advance,alpha[1600]; } Glyph;
#include "glyphs.h"
#include "intro_data.h"

enum {
    PAPER=0x141c25, INK=0xf0f4f6, MUTED=0xa9b9c8, EDGE=0x334351, PANEL=0x202d3a,
    COPPER=0xffb279, ICE=0x82d6de, GREEN=0x86dbac, WARN=0xff967f,
    COLS=80, ROWS=20, PITCH=20, CELL=10, TEXT_X=151, TOP=120, BASELINE=143
};
static Color canvas[MW_HEIGHT*MW_WIDTH];
static void flush(unsigned from,unsigned to){mw_screen_copy(canvas,from,to);}
static void box(int x,int y,int w,int h,Color c){
    if(x<0||y<0||w<1||h<1||w>MW_WIDTH-x||h>MW_HEIGHT-y)return;
    for(int i=y;i<y+h;i++)for(int j=x;j<x+w;j++)canvas[i*MW_WIDTH+j]=c;
}
static Color tint(Color bg,Color fg,unsigned a){
    unsigned m=0xff00ff,b=256-a;
    return ((((fg&m)*a+(bg&m)*b)>>8)&m)|((((fg&0xff00)*a+(bg&0xff00)*b)>>8)&0xff00);
}
static int letter(int x,int y,const Glyph *font,Color c,Byte code){
    const Glyph *g=&font[(code>=32&&code<=126?code:'?')-32];
    if(x>=2&&y>=30&&x+38<=MW_WIDTH&&y+10<=MW_HEIGHT){
        for(int i=0;i<40;i++)for(int j=0;j<40;j++){
            unsigned a=g->alpha[i*40+j];
            if(a){
                Color *p=&canvas[(y-30+i)*MW_WIDTH+x-2+j];
                *p=tint(*p,c,a);
            }
        }
    }
    return x+g->advance;
}
static int write_at(int x,int y,const Glyph *font,Color c,const char *s){
    while(*s)x=letter(x,y,font,c,*s++);
    return x;
}
static int number(int x,int y,const Glyph *font,Color c,unsigned v){
    if(v>9)x=number(x,y,font,c,v/10);
    return letter(x,y,font,c,'0'+v%10);
}
static int key(int x,int y,const char *s){
    int width=18;
    for(const char *p=s;*p;p++)width+=label[*p-32].advance;
    box(x,y-18,width,26,EDGE);
    write_at(x+9,y+1,label,INK,s);
    return x+width+9;
}
static void mark(int x,int y){
    for(int j=0;j<3;j++)for(int i=0;i<24;i++)
        box(x+j*10+(23-i)/3,y+i,7,1,j==1?0xe88a58:COPPER);
}
static MwChatLog *scrollback;
static unsigned engine_mib,cache,hit_rate,limit,writing;
#ifdef MW_EFI_STREAM
static unsigned capacity,participants,processors;
static unsigned reader;
static const uint64_t *samples;
void mw_chat_reader(unsigned mode,const uint64_t *ticks){reader=mode;samples=ticks;}
static int concurrent;
static uint64_t available_mib;
void mw_chat_capacity(uint64_t mib,unsigned slots){available_mib=mib;capacity=slots;}
void mw_chat_cpus(unsigned observed,unsigned enabled,int async_team){participants=observed;processors=enabled;concurrent=async_team;}
#endif
static unsigned previous_rows,previous_used,previous_length,previous_caret;
static uint64_t hz,entered;
static unsigned pieces;
/* Enter to displayed text, not the earlier sampling decision. Sample at
 * step boundaries only, on the boot CPU. No new timer interrupts. */
typedef struct {
    uint64_t start,now,prefilled,first,last;
    uint64_t weights,read_ticks;
    unsigned count,done,output;
} TurnStats;
static TurnStats bench;
/* One introduction per boot. A cleared transcript is not a fresh boot. */
static unsigned sent,frame;
static uint64_t frame_tick;
void mw_chat_start(MwChatLog *log,unsigned ram_mib,uint64_t tsc_hz){
    scrollback=log;engine_mib=ram_mib;hz=tsc_hz;
    sent=frame=0;frame_tick=mw_chat_ticks();
}
void mw_chat_stats(unsigned slots,uint64_t hits,uint64_t misses,uint64_t bytes,uint64_t ticks){
    bench.weights=bytes;bench.read_ticks=ticks;
    cache=slots;
    while(hits>UINT64_MAX/100||misses>UINT64_MAX/100){hits>>=1;misses>>=1;}
    hit_rate=hits+misses?hits*100/(hits+misses):0;
}
void mw_chat_bound(unsigned bound){limit=bound;}
static void stamp(uint64_t tick){
    if(tick<=bench.now)bench.start=0;
    bench.now=tick;
}
/* Hundredths. Distinguish missing, sub-resolution and out-of-range. */
static void metric(int x,int y,const char *name,uint64_t num,uint64_t den,const char *unit){
    x=write_at(x,y,small,MUTED,name);
    if(!bench.start||!hz||!num||!den||num>UINT64_MAX/100){
        write_at(x,y,small,MUTED,"--");return;
    }
    uint64_t v=num*100/den;
    if(!v)x=write_at(x,y,small,INK,"<0.01");
    else if(v>=10000000)x=write_at(x,y,small,INK,">99999");
    else{
        x=number(x,y,small,INK,(unsigned)v/100);
        x=letter(x,y,small,INK,'.');
        x=letter(x,y,small,INK,'0'+v/10%10);
        x=letter(x,y,small,INK,'0'+v%10);
    }
    write_at(x,y,small,MUTED,unit);
}
/* The two admitted expert layouts are exact multiples of 64 KiB. Scale
 * before multiplying by TSC Hz: bytes * Hz overflows even on short prompts. */
static void weight_strip(void){
    box(420,536,550,28,PAPER);
#ifdef MW_EFI_STREAM
    static const char *const names[]={"128K","512K","Q2","Direct","Direct Q2"};
    if(!sent&&samples&&samples[0]&&hz){
        int x=write_at(425,556,small,MUTED,"Boot MiB/s   ");
        for(unsigned i=0;i<MW_MODES;i++){
            x=write_at(x,556,small,reader==i?ICE:MUTED,names[i])+6;
            uint64_t rate=samples[i]?16*hz/samples[i]:0;
            if(rate&&rate<=99999)x=number(x,556,small,reader==i?ICE:INK,(unsigned)rate);
            else x=write_at(x,556,small,MUTED,"--");
            x+=18;
        }
        return;
    }
    int x=write_at(425,556,small,MUTED,"NVMe ");
    x=write_at(x,556,small,MUTED,names[reader])+8;
#else
    int x=write_at(425,556,small,MUTED,"NVMe weights  ");
#endif
    /* Physical reads include staged tails. Round down to 64 KiB. */
    uint64_t units=bench.weights>>16,t=bench.read_ticks;
    if(!bench.count||!bench.done||!bench.weights){
        write_at(x,556,small,MUTED,bench.done?"No reads this turn":"--");return;
    }
    if(!bench.start||!hz||!t||t>bench.now-bench.start||t>UINT64_MAX/16||
#ifndef MW_EFI_STREAM
       (bench.weights&65535)||
#endif
       units>UINT64_MAX/hz){
        write_at(x,556,small,MUTED,"--");return;
    }
    uint64_t rate=units*hz/(16*t);
    if(!rate)x=write_at(x,556,small,INK,"<1");
    else if(rate>999999)x=write_at(x,556,small,INK,">999999");
    else x=number(x,556,small,ICE,(unsigned)rate);
    write_at(x,556,small,MUTED," MiB/s");
    metric(663,556,"Read  ",bench.weights,1u<<30," GiB");
    metric(827,556,"I/O  ",t,hz," s");
}
static void meters(unsigned pos,unsigned left){
    box(560,8,420,48,PAPER);
    write_at(580,33,small,MUTED,"Context");
    int x=number(652,33,label,INK,pos);
    write_at(x+3,33,small,MUTED,"/ 2048");
    box(580,45,168,5,EDGE);box(580,45,168*pos/2048,5,pos>1536?COPPER:ICE);
    (void)left;
    write_at(792,33,small,MUTED,"Reply");
    x=number(850,33,label,INK,pieces);
    unsigned cap=limit?limit:MW_REPLY_MAX;
    x=write_at(x+3,33,small,MUTED,"/ ");
    number(x,33,small,MUTED,cap);
    box(792,45,168,5,EDGE);box(792,45,168*pieces/cap,5,ICE);
    box(64,55,912,32,PAPER);
#ifdef MW_EFI_STREAM
    x=write_at(64,76,small,MUTED,"RAM  ");
    x=number(x,76,small,INK,engine_mib);
    x=write_at(x,76,small,MUTED," / ");
    if(available_mib>99999999)x=write_at(x,76,small,MUTED,">99999999");
    else x=number(x,76,small,MUTED,(unsigned)available_mib);
    write_at(x,76,small,MUTED," MiB");
    x=write_at(278,76,small,MUTED,"Cache  ");
    x=number(x,76,small,INK,cache);
    x=write_at(x,76,small,MUTED," / ");
    x=number(x,76,small,MUTED,capacity);
    x=write_at(x,76,small,MUTED,"    Hits  ");
    if(cache){x=number(x,76,small,INK,hit_rate);letter(x,76,small,MUTED,'%');}
    else write_at(x,76,small,MUTED,"--");
    x=write_at(580,76,small,MUTED,participants>1?(concurrent?"CPUs async  ":"CPUs sync  "):"Row CPUs  ");
    x=number(x,76,small,INK,participants);
    x=write_at(x,76,small,MUTED," / ");
    if(processors)number(x,76,small,MUTED,processors);
    else write_at(x,76,small,MUTED,"?");
#else
    x=write_at(64,76,small,MUTED,"Engine RAM  ");
    x=number(x,76,small,INK,engine_mib);
    write_at(x,76,small,MUTED," MiB");
    x=write_at(319,76,small,MUTED,"Expert cache  ");
    x=number(x,76,small,INK,cache);
    x=write_at(x,76,small,MUTED," / ");
    x=number(x,76,small,MUTED,MW_CHAT_SLOTS);
    write_at(x,76,small,MUTED," slots");
    x=write_at(580,76,small,MUTED,"Cache hits  ");
    if(cache){x=number(x,76,small,INK,hit_rate);letter(x,76,small,MUTED,'%');}
    else write_at(x,76,small,MUTED,"--");
#endif
    metric(792,76,"Decode  ",bench.output>1?(bench.output-1)*hz:0,bench.last-bench.first," tok/s");
    box(64,89,896,30,PAPER);
    x=write_at(64,109,small,MUTED,"Prompt  ");
    if(bench.count){
        x=number(x,109,small,INK,bench.done);
        x=write_at(x,109,small,MUTED," / ");
        number(x,109,small,MUTED,bench.count);
    }else write_at(x,109,small,MUTED,"--");
    metric(319,109,"Prefill  ",bench.done*hz,bench.prefilled-bench.start," tok/s");
    metric(580,109,"First token  ",bench.output?bench.first-bench.start:0,hz," s");
    metric(792,109,"Elapsed  ",bench.now-bench.start,hz," s");
    box(64,119,896,1,EDGE);
}
static void heading(void){
    box(0,0,MW_WIDTH,MW_HEIGHT,PAPER);
    const int y=17;
    mark(64,y);
    int x=write_at(113,y+20,brand,INK,"BoneMarrow");
    box(x+21,y+1,1,24,EDGE);
#ifdef MW_LOCAL_FIXTURE
    write_at(x+42,y+19,label,COPPER,"Fixture replay  /  No model");
#elif defined(MW_FLASH_NEXT)
    write_at(x+42,y+19,label,ICE,"Qwen3.8 / Flash-Next");
#elif defined(MW_STREAM122)
    write_at(x+42,y+19,label,ICE,"Qwen3.5  /  122B-A10B");
#else
    write_at(x+42,y+19,label,ICE,"Qwen3.5  /  35B-A3B");
#endif
    box(64,88,896,1,EDGE);
}
/* The supplied 66x24 Chrome cycle, one cell per ASCII glyph. At 10x16
 * it fits above the keyboard hint without scaling or clipping a row. */
enum { ART_Y=TOP, ART_END=TOP+24*16, FRAMES=100, ART_FPS=25 };
_Static_assert(sizeof bm_ascii==FRAMES*66*24 && sizeof bm_rgb==3+3*sizeof bm_ascii,"intro size");
static Color rgb(const Byte *p){return (p[0]<<16)|(p[1]<<8)|p[2];}
static void artwork(unsigned index){
    Color bg=rgb(bm_rgb);
    box(0,ART_Y,MW_WIDTH,ART_END-ART_Y,bg);
    for(unsigned i=0;i<24*66;i++){
        unsigned at=index*(24*66)+i;
        Byte ch=bm_ascii[at];
        if(ch!=' ')letter((MW_WIDTH-66*CELL)/2+i%66*CELL,ART_Y+i/66*16+12,
                         mono,rgb(bm_rgb+3+3*at),ch);
    }
}
void mw_chat_boot(const char *stage,unsigned percent){
    heading();artwork(0);
    write_at(80,568,title,INK,"Starting BoneMarrow");
    write_at(80,612,label,MUTED,stage);
    box(80,650,740,6,EDGE);
    if(percent<=100){
        box(80,650,740*percent/100,6,COPPER);
        int x=number(855,659,label,COPPER,percent);
        letter(x,659,label,COPPER,'%');
    }
    flush(0,MW_HEIGHT);
}
#ifdef MW_EFI_STREAM
void mw_chat_failure(const uint16_t *stage,uint64_t status){
    char message[96],code[]="UEFI status 0000000000000000";
    unsigned i=0;
    for(;i+1<sizeof message&&stage[i];i++)message[i]=(char)stage[i];
    message[i]=0;
    for(i=0;i<16;i++)code[12+i]="0123456789ABCDEF"[(status>>(60-4*i))&15];
    heading();artwork(0);
    write_at(80,568,title,WARN,"BoneMarrow stopped");
    write_at(80,612,label,INK,message);
    write_at(80,650,label,MUTED,code);
    write_at(80,700,small,MUTED,"Returning to firmware in 20 seconds.");
    flush(0,MW_HEIGHT);
}
#endif
void mw_chat_error(unsigned code){
    box(0,521,1024,247,PAPER);
    write_at(64,594,brand,WARN,"Session stopped");
    int x=write_at(64,633,label,INK,"Guest check failed. Press Esc to exit.   Error");
    number(x+6,633,label,WARN,code);
    flush(521,768);
}

#ifdef MW_LOCAL_FIXTURE
#define SPEAKER "Replay"
#else
#define SPEAKER "Qwen"
#endif
static const char example[]="Write a Python function for the greatest common divisor.";
static Byte draft[256];
static unsigned length,caret,blocked,help,scroll,occupied,remaining,busy;
void mw_chat_event(const char *name){
    (void)name;
    mw_screen_event(name,occupied,remaining);
}
static const char *note;
static unsigned warning;

/* Line starts include message spacing and role tags. */
enum { USER=1, ASSISTANT, GAP, CONT };
#define log_bytes scrollback->bytes
#define role scrollback->roles
#define offset scrollback->offsets
static unsigned rows,used;
static void row(Byte who){
    if(rows>=sizeof role)return;
    offset[rows]=used;role[rows++]=who;offset[rows]=used;
}
static void append(Byte c){
    if(c=='\n'){row(CONT);return;}
    if(!rows||used==sizeof log_bytes)return;
    if(used-offset[rows-1]>=COLS)row(CONT);
    if(c=='\t'){
        unsigned n=4-(used-offset[rows-1])%4;
        while(n--)append(' ');
        return;
    }
    log_bytes[used++]=c>=32&&c<127?c:'?';
    offset[rows]=used;
}
static void animate(void){
    if(sent||help)return;
    uint64_t now=mw_chat_ticks();
    /* Keep the cycle in phase across slow paints. Fallback is visual only. */
    uint64_t period=(hz?hz:2400000000ull)/ART_FPS;
    if(!period||now-frame_tick<period)return;
    uint64_t steps=(now-frame_tick)/period;
    frame_tick+=steps*period;
    frame=(frame+steps%FRAMES)%FRAMES;
    artwork(frame);flush(ART_Y,ART_END);
}
static void welcome(void){
    if(!sent)artwork(frame);
    int x=key(64,523,"Tab");
    write_at(x,523,small,MUTED,"Insert an example prompt");
#ifdef MW_LOCAL_FIXTURE
    write_at(656,523,small,COPPER,"Scripted answers and simulated metrics");
#endif
}
static void guide(void){
    static const char *keys[]={"Left / Right","Home / End","Backspace / Del","Ctrl+W / Esc","PgUp / PgDn","/clear","/quit"};
    static const char *actions[]={"Move the cursor","Jump to the start or end","Erase the previous or next character",
        "Erase a word or discard the draft","Scroll through the conversation",
        "Clear history without reloading the model",
        "End this session"};
    write_at(64,148,brand,INK,"Keyboard help");
    write_at(802,148,label,COPPER,"US keyboard");
    for(int i=0;i<7;i++){
        write_at(64,194+39*i,label,ICE,keys[i]);
        write_at(276,194+39*i,small,INK,actions[i]);
    }
    write_at(64,455,small,MUTED,"Esc cancels a prompt or stops a reply after the current token. Completed output stays.");
#ifdef MW_EFI_STREAM
    write_at(64,483,small,MUTED,"RAM: allocated / available at boot. Row CPUs: computed rows / enabled. NVMe: weight bytes per read second.");
#else
    write_at(64,483,small,MUTED,"NVMe weights: expert data / time in guest reads this turn. Excludes RAM hits, padding and startup.");
#endif
#ifdef MW_FLASH_NEXT
    write_at(64,513,small,MUTED,"2048 positions include formatting. Each reply uses up to 128 selections, including the stop.");
#else
    write_at(64,513,small,MUTED,"2048 positions include formatting. Each reply uses up to 512 selections, including the stop.");
#endif
}
static void transcript(void){
    box(0,TOP,1024,536-TOP,PAPER);
    if(help)guide();
    else if(!rows)welcome();
    else{
        unsigned first=rows>ROWS?rows-ROWS-scroll:0;
        for(unsigned i=first;i<rows&&i<first+ROWS;i++){
            int y=BASELINE+(i-first)*PITCH;
            if(role[i]==USER||role[i]==ASSISTANT){
                int me=role[i]==USER;
                box(64,y-12,4,14,me?COPPER:ICE);
                write_at(81,y,label,me?COPPER:ICE,me?"You":SPEAKER);
            }
            for(unsigned j=offset[i];j<offset[i+1];j++)
                letter(TEXT_X+CELL*(j-offset[i]),y,mono,INK,log_bytes[j]);
        }
        if(rows>ROWS){
            int height=522-(TOP+20),h=height*ROWS/rows;if(h<12)h=12;
            box(969,TOP+20,3,height,EDGE);
            box(969,TOP+20+(height-h)*first/(rows-ROWS),3,h,MUTED);
        }
    }
    flush(TOP,536);
}
/* Prefer a nearby word boundary for user text. In the compact layout
 * three breaks at >=65 columns leave <=61 bytes plus cursor on row four.
 * Model output always uses fixed columns to preserve code alignment. */
static unsigned next_break(unsigned start){
    unsigned end=start+COLS;
    unsigned minimum=COLS==80?65:63;
    if(end<=length)for(unsigned i=end;i>=start+minimum;i--)
        if(draft[i-1]==' ')return i;
    return end;
}
static void editor(void){
    box(0,536,1024,232,PAPER);
    Color status=warning?WARN:busy?ICE:GREEN;
    box(65,545,9,9,status);
    int right=write_at(85,556,label,status,note?note:"Ready");
    if(!scroll&&right<410)weight_strip();
    if(scroll)write_at(762,556,small,MUTED,"PgDn for newer lines");
    box(64,577,896,119,PANEL);box(64,577,3,119,(busy||help)?EDGE:COPPER);
    if(help){
        write_at(88,642,label,INK,"Press F1 or Esc to return to your draft.");
        flush(536,768);return;
    }
    if(!busy){
        for(int i=0;i<8;i++){
            box(86+i,592+i,3,2,COPPER);box(86+i,607-i,3,2,COPPER);
        }
        if(!length)write_at(121,606,mono,MUTED,"Type a message...");
        for(unsigned start=0,y=606;start<=length;y+=PITCH){
            unsigned end=next_break(start);
            for(unsigned i=start;i<end&&i<length;i++)
                letter(115+CELL*(i-start),y,mono,INK,draft[i]);
            if(caret>=start&&caret<end)box(113+CELL*(caret-start),y-18,2,22,COPPER);
            start=end;
        }
        int x=number(880+(length<100?9:0)+(length<10?9:0),684,small,length==256?WARN:MUTED,length);
        write_at(x+2,684,small,MUTED,"/ 256");
        write_at(key(64,735,"Enter"),735,label,COPPER,"Send");
        write_at(key(217,735,"Esc"),735,small,MUTED,"Discard");
        write_at(key(370,735,"PgUp / PgDn"),735,small,MUTED,"Scroll");
        write_at(key(576,735,"F1"),735,small,MUTED,"Help");
        write_at(760,735,label,MUTED,"/clear");
        write_at(918,735,label,MUTED,"/quit");
    }else{
        if(limit&&length==0){
            int x=key(88,626,"Esc");
            write_at(x,626,label,COPPER,writing?"Stop reply":"Cancel prompt");
            x=write_at(88,662,small,MUTED,"Reply limit this turn  ");
            x=number(x,662,small,INK,limit);
            write_at(x,662,small,MUTED," tokens including stop");
        }
    }
    flush(536,768);
}
static void message(const char *s,unsigned warn){note=s;warning=warn;}
static void discard(void){length=caret=blocked=0;}
static int equal(const char *s){
    unsigned i=0;while(i<length&&s[i]&&draft[i]==(Byte)s[i])i++;
    return i==length&&!s[i];
}
static void erase(unsigned from,unsigned to){
    for(unsigned i=to;i<length;i++)draft[from+i-to]=draft[i];
    length-=to-from;caret=from;
    if(to>from)blocked=0;
}
static int edit(int k){
    if(k==BAD_KEY){discard();message("Keyboard error. Retype your message.",1);return 0;}
    if(help){
        if(k==27||k==HELP){help=0;transcript();}
        return 0;
    }
    if(k==PGUP||k==PGDN){
        unsigned max=rows>ROWS?rows-ROWS:0;
        if(k==PGUP)scroll=scroll+ROWS>max?max:scroll+ROWS;
        else scroll=scroll<ROWS?0:scroll-ROWS;
        transcript();return 0;
    }
    if(k==HELP||(k=='\r'&&equal("/help"))){
        if(k!=HELP)discard();
        help=1;transcript();return 0;
    }
    if(k=='\r'){
        if(blocked)return 0;
        if(equal("/quit")||equal("/clear"))return 1;
        if(length&&draft[0]=='/'){message("Unknown command. Press F1 for help.",1);return 0;}
        if(!remaining){message("Output spent. Use /quit to exit.",1);return 0;}
        for(unsigned i=0;i<length;i++)if(draft[i]!=' ')return 1;
        message("Type a message before sending.",1);return 0;
    }
    if(k==LEFT&&caret)caret--;
    if(k==RIGHT&&caret<length)caret++;
    if(k==HOME)caret=0;
    if(k==END)caret=length;
    if(k==27)discard();
    if(k=='\b'&&caret)erase(caret-1,caret);
    if(k==DELETE_KEY&&caret<length)erase(caret,caret+1);
    if(k==WORD){
        unsigned i=caret;
        while(i&&draft[i-1]==' ')i--;
        while(i&&draft[i-1]!=' ')i--;
        erase(i,caret);
    }
    if(k=='\t'&&!length){
        for(unsigned i=0;example[i];i++)draft[length++]=example[i];
        caret=length;
    }
    if(k>=32&&k<=126){
        if(length==256)blocked=1;
        else{
            for(unsigned i=length;i>caret;i--)draft[i]=draft[i-1];
            draft[caret++]=k;length++;
        }
    }
    if(blocked)message("256-byte limit. Delete a character or press Esc before sending.",1);
    else message(remaining?0:"Output spent. Use /quit to exit.",!remaining);
    return 0;
}
int mw_chat_read(Byte line[256],uint32_t *n,unsigned pos,unsigned left){
    occupied=pos;remaining=left;busy=0;
    mw_screen_drain();
    meters(pos,left);flush(8,TOP);
    transcript();
    /* Ignore keys that arrived during the transition back to the editor. */
    mw_screen_drain();
    editor();
    mw_chat_event("READY");
    for(;;){
        animate();
        int k=mw_screen_key();
        if(!k){
            mw_screen_wait();
            continue;
        }
        if(edit(k))break;
        editor();
        mw_screen_event("EDIT",length,caret);
    }
    entered=mw_chat_ticks();
    for(unsigned i=0;i<length;i++)line[i]=draft[i];
    *n=length;
    if(equal("/quit")){message("Closing session...",0);busy=1;editor();mw_chat_event("QUIT");}
    return 0;
}
void mw_chat_notice(unsigned reason){
    if(reason==CLEARED){
        pieces=limit=writing=0;bench=(TurnStats){0};
        rows=used=scroll=occupied=0;discard();message("Conversation cleared",0);
        mw_chat_event("CLEAR");
    }else if(reason==LIMIT)message("Output spent. Use /quit to exit.",1);
    else if(reason==FULL)message("No room for a reply. Shorten the prompt or press Esc and type /clear.",1);
    else message("Cannot encode this prompt. Edit it or press Esc.",1);
}
static unsigned target;
void mw_chat_accept(unsigned count){
    sent=1;
    previous_rows=rows;previous_used=used;previous_length=length;previous_caret=caret;
    pieces=writing=0;
    bench=(TurnStats){.start=entered,.now=entered,.count=count};
    meters(occupied,remaining);flush(8,TOP);
    if(rows)row(GAP);
    row(USER);
    for(unsigned start=0;start<length;){
        if(start)row(CONT);
        unsigned end=next_break(start);
        for(unsigned i=start;i<end&&i<length;i++)append(draft[i]);
        start=end;
    }
    row(GAP);row(ASSISTANT);
    discard();scroll=0;busy=1;target=occupied+count;
    message("Reading prompt...",0);
    mw_chat_event("ACCEPT");
    transcript();editor();
}
void mw_chat_cancel(void){
    rows=previous_rows;used=previous_used;length=previous_length;caret=previous_caret;
    pieces=limit=writing=0;bench=(TurnStats){0};
    message("Prompt cancelled. Edit or resend your draft.",0);
    mw_chat_event("CANCEL");
}
void mw_chat_prompt(unsigned pos){
    stamp(mw_chat_ticks());bench.done=pos-occupied;bench.prefilled=bench.now;
    weight_strip();flush(536,564);
    meters(pos,remaining);flush(8,TOP);
    box(64,570,896*(pos-occupied)/(target-occupied),2,ICE);flush(570,572);
    if(pos==target){writing=1;message("Writing reply...",0);editor();}
}
void mw_chat_piece(const Byte *p,unsigned n,unsigned pos,unsigned left){
    for(unsigned i=0;i<n;i++)append(p[i]);
    pieces++;
    transcript();stamp(mw_chat_ticks());
    if(n){
        if(!bench.output++)bench.first=bench.now;
        bench.last=bench.now;
    }
    weight_strip();flush(536,564);
    meters(pos,left);flush(8,TOP);
}
void mw_chat_end(unsigned stopped,unsigned pos,unsigned left){
    occupied=pos;remaining=left;
    stamp(mw_chat_ticks());
    mw_chat_event(stopped==INTERRUPTED?"INTERRUPT":stopped?"COMPLETE":"CAPPED");
    if(rows&&role[rows-1]==ASSISTANT&&used==offset[rows-1]){
        const char *s="(No visible output)";
        while(*s)append(*s++);
    }
    if(pos==2048){message("Context full. Use /clear to start a new conversation.",1);return;}
    if(stopped==INTERRUPTED){message("Reply stopped. You can continue the conversation.",0);return;}
    if(!stopped)message("Reply stopped at the output limit.",1);
    else message(0,0);
}
