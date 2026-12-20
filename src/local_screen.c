/* SPDX-License-Identifier: Apache-2.0
 * Disposable Q35 only. EFI GOP offsets per EDK2 GraphicsOutput.h.
 * One stdvga BAR at 00:02.0, translated set 1 on the built-in i8042.
 */
#include "local_chat.h"
#include "efi_disk_reader.h"
#include "nvme_platform.h"

typedef uint64_t U;
typedef uint32_t P;
typedef uint8_t B;
typedef U (MW_EFI *Fn)();
typedef struct { P version,w,h,format,mask[4],stride; } Info;
typedef struct { P count,index; Info *info; U size,base,bytes; } Mode;
typedef struct { Fn query,set,blt; Mode *mode; } Gop;
#define SERVICE(offset) (*(Fn*)((B*)bs+(offset)))
static U address;
static P stride;
static volatile P *fb;
#include "local_idle.h"
static _Alignas(16) MwGate gates[256];
static uintptr_t lapic;
void mw_screen_wait(void){mw_idle_wait(lapic);}

static int suitable(const Info *i,U size){
    return i&&size>=sizeof *i&&i->w==MW_WIDTH&&i->h==MW_HEIGHT&&
           i->format==1&&i->stride>=MW_WIDTH&&i->stride<=4096;
}
static int valid(const Mode *m){
    if(!m||!suitable(m->info,m->size)||m->index>=m->count)return 0;
    return m->base>=0x80000000u&&!(m->base&4095)&&
           m->base<UINT64_C(0x100000000)&&m->bytes<=UINT64_C(0x100000000)-m->base&&
           m->bytes>=(U)m->info->stride*MW_HEIGHT*4&&m->bytes<=16u*1024*1024;
}
int mw_screen_prepare(void *bs){
    static const MwEfiGuid guid={0x9042a9de,0x23dc,0x4a38,{0x96,0xfb,0x7a,0xde,0xd0,0x80,0x51,0x6a}};
    Gop *g=0;
    if(SERVICE(320)(&guid,(void*)0,&g)||!g||!g->query||!g->set||!g->mode||g->mode->count>256)return -1;
    for(P k=0;k<g->mode->count&&!valid(g->mode);k++){
        Info *i=0;U size=0;
        if(g->query(g,k,&size,&i))continue;
        int match=suitable(i,size);
        if(!i||SERVICE(72)(i))return -1;
        if(match&&g->set(g,k))return -1;
    }
    if(!valid(g->mode))return -1;
    address=g->mode->base;stride=g->mode->info->stride;
    return 0;
}
static P pci(P offset){
    P saved,value;
    __asm__ volatile("inl %%dx,%%eax":"=a"(saved):"d"(0xcf8));
    __asm__ volatile("outl %%eax,%%dx"::"a"(0x80001000u|offset),"d"(0xcf8));
    __asm__ volatile("inl %%dx,%%eax":"=a"(value):"d"(0xcfc));
    __asm__ volatile("outl %%eax,%%dx"::"a"(saved),"d"(0xcf8));
    return value;
}
static B inb(unsigned short port){
    B c;__asm__ volatile("inb %1,%0":"=a"(c):"Nd"(port));return c;
}
int mw_screen_start(void){
    MwNvmeCpu cpu;
    if(!address||pci(0)!=0x11111234||!(pci(4)&2)||(pci(16)&~15u)!=address||
       inb(0x64)==255||mw_nvme_cpu_snapshot(&cpu))return -1;
    U bytes=(U)stride*MW_HEIGHT*4;
    for(U at=address;bytes;){
        U n=bytes>(1u<<20)?1u<<20:bytes;
        if(mw_nvme_identity_range(&cpu,mw_nvme_table_read,&cpu,at,n,0))return -1;
        at+=n;bytes-=n;
    }
    P lo,hi;
    __asm__ volatile("rdmsr":"=a"(lo),"=d"(hi):"c"(0x1b));
    lapic=lo&~4095u;
    if(hi||!lapic||(lo&0xd00)!=0x900||mw_nvme_identity_range(&cpu,mw_nvme_table_read,&cpu,lapic,4096,0))
        return -1;
    mw_idle_setup(gates,lapic);
    fb=(volatile P*)(uintptr_t)address;
    return 0;
}
void mw_screen_copy(const P *pixels,unsigned first,unsigned end){
    if(!fb||end>MW_HEIGHT)return;
    for(unsigned y=first;y<end;y++){
        volatile P *dst=fb+y*stride;
        const P *src=pixels+y*MW_WIDTH;
        unsigned n=MW_WIDTH;
        __asm__ volatile("rep movsl":"+D"(dst),"+S"(src),"+c"(n)::"memory");
    }
}

static unsigned ext,shift,ctrl,caps;
static int decode(B c){
    static const char plain[]="\0\0331234567890-=\b\tqwertyuiop[]\r\0asdfghjkl;'`\0\\zxcvbnm,./\0*\0 ";
    static const char upper[]="\0\033!@#$%^&*()_+\b\tQWERTYUIOP{}\r\0ASDFGHJKL:\"~\0|ZXCVBNM<>?\0*\0 ";
    if(c==0xe0){ext=1;return 0;}
    unsigned e=ext,k=c&127,up=c&128;ext=0;
    if(k==29){
        unsigned bit=e?2:1;
        ctrl=up?ctrl&~bit:ctrl|bit;
        return 0;
    }
    if(e){
        if(up)return 0;
        switch(k){
        case 28:return '\r';case 71:return HOME;case 79:return END;
        case 75:return LEFT;case 77:return RIGHT;case 83:return DELETE_KEY;
        case 73:return PGUP;case 81:return PGDN;default:return 0;
        }
    }
    if(k==42||k==54){
        unsigned bit=k==42?1:2;
        shift=up?shift&~bit:shift|bit;
        return 0;
    }
    if(up)return 0;
    if(k==58){caps^=1;return 0;}
    if(k==59)return HELP;
    if(k>=sizeof plain)return 0;
    int ch=plain[k];
    if(ctrl)return ch=='w'?WORD:ch=='u'?27:0;
    return (!!shift^(caps&&ch>='a'&&ch<='z'))?upper[k]:ch;
}
/* Consume the whole busy queue, including releases. Ignore repeats of a
 * key pressed while busy until its matching break. Esc is physical set 1,
 * independent of Ctrl, Caps and Shift. Keep E0 across polls. */
static B held[256];
static int busy_key(B c){
    if(c==0xe0){ext=1;return 0;}
    unsigned key=(c&127)+128*ext;
    ext=0;
    held[key]=!(c&128);
    return key==1&&c==1;
}
int mw_screen_stop(void){
    int stop=0;
    for(unsigned i=0;i<128;i++){
        B status=inb(0x64);
        if(!(status&1))break;
        B c=inb(0x60);
        if(!(status&0xe0))stop|=busy_key(c);
    }
    return stop;
}
void mw_screen_drain(void){
    (void)mw_screen_stop();
    shift=ctrl=0;
}
int mw_screen_key(void){
    B status=inb(0x64);
    if(!(status&1))return 0;
    B c=inb(0x60);
    if(status&0xc0){ext=shift=ctrl=0;return BAD_KEY;}
    if(status&32)return 0;
    if(c!=0xe0){
        unsigned key=(c&127)+128*ext;
        if(held[key]){busy_key(c);return 0;}
        /* Do not let holding Enter resubmit a restored draft, or an Esc
         * repeat discard it when returning to the editor. */
        if(!(c&128)&&(key==1||(c&127)==28))held[key]=1;
    }
    return decode(c);
}

#if defined(MW_LOCAL_CHECK) || defined(MW_LOCAL_FIXTURE)
/* QEMU debugcon. Local events carry decimal counters, never chat bytes. */
static void debug(B b){__asm__ volatile("outb %0,$0xe9"::"a"(b):"memory");}
static void count(unsigned value){
    debug(' ');
    if(value>=1000)debug('0'+value/1000);
    debug('0'+value/100%10);debug('0'+value/10%10);debug('0'+value%10);
}
void mw_screen_event(const char *name,unsigned pos,unsigned left){
    for(const char *s="MW-LOCAL-";*s;s++)debug(*s);
    while(*name)debug(*name++);
    count(pos);count(left);debug('\n');
}
#endif

#ifdef MW_LOCAL_CHAT
/* The display build has no UART. Retain the engine's checked
 * call sites but consume no payload or FX records on either host channel. */
static int online;
void MW_EBS_ABI mw_ebs_start_output(void){
    __asm__ volatile("cli");
    if(mw_screen_start())mw_ebs_fail(0x430);
    online=1;
    mw_chat_boot("Checking virtual hardware...",0);
}
int MW_EBS_ABI mw_ebs_write(const void *p,U n){return !p&&n;}
int MW_EBS_ABI mw_ebs_report(const char *s,const U *p,unsigned n){return !s||!p||!n||n>6;}
void MW_EBS_ABI mw_ebs_stop(unsigned success,U code){
    __asm__ volatile("cli");
    mw_chat_event(success?"DONE":"ERROR");
    if(!success&&online){
        mw_chat_error((unsigned)code);
        while(mw_screen_key()!=27)__asm__ volatile("pause");
    }
    __asm__ volatile("outl %0,$0xf4"::"a"(success?16:17));
    for(;;)__asm__ volatile("hlt");
}
void MW_EBS_ABI mw_ebs_fail(U code){mw_ebs_stop(0,code);}
#endif
