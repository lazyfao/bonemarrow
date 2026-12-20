/* SPDX-License-Identifier: Apache-2.0
 * Disposable Q35 boot. Only this backend contains scripted answers.
 */
#include "efi_disk_reader.h"
#include "local_chat.h"
typedef uint64_t U;
typedef uint8_t B;
typedef U (MW_EFI *Fn)();
#define CALL(off,...) ((*(Fn*)((B*)bs+(off)))(__VA_ARGS__))
static U map[32768];

static void stop(unsigned code) __attribute__((noreturn));
static void stop(unsigned code){
    __asm__ volatile("cli; outl %0,$0xf4"::"a"(code));
    for(;;)__asm__ volatile("hlt");
}
static U ticks(void){
    unsigned lo,hi;
    __asm__ volatile("rdtsc":"=a"(lo),"=d"(hi));
    return ((U)hi<<32)|lo;
}
static void delay(unsigned millions){
    U start=ticks();
    while(ticks()-start<(U)millions*1000000)__asm__ volatile("pause");
}
static int command(const B *line,unsigned n,const char *s){
    unsigned i=0;while(i<n&&s[i]&&line[i]==(B)s[i])i++;
    return i==n&&!s[i];
}
static void replay(void){
    const char *samples[]={
        "def gcd(a, b):\n    a, b = abs(a), abs(b)\n    while b:\n        a, b = b, a % b\n    return a",
        "For gcd(54, 24), the remainders are 6 and 0.\nThe function returns 6.",
    };
    unsigned pos=0,left=MW_CHAT_LIMIT;
    static MwChatLog log;
    mw_chat_start(&log,6300,2400000000ull);
    for(;;){
        B line[256];uint32_t n;
        left=MW_REPLY_MAX;
        mw_chat_read(line,&n,pos,left);
        if(command(line,n,"/quit"))return;
        if(command(line,n,"/clear")){pos=0;mw_chat_notice(CLEARED);continue;}
        /* Explicit synthetic accounting. One byte per input position plus
         * framing, one four-byte piece per selection, one stop. */
        unsigned count=n+12,limit=2048-pos>count?2048-pos-count:0;
        if(!limit){mw_chat_notice(FULL);continue;}
        if(limit>left)limit=left;
        mw_chat_bound(limit);
        const B *p=(const B*)samples[pos!=0];
        mw_chat_accept(count);
        mw_chat_stats(2048,7,3,0,0); /* no actual NVMe in this fixture */
        mw_chat_prompt(pos+1);delay(1800);
        if(mw_screen_stop()){mw_chat_cancel();continue;}
        pos+=count;mw_chat_prompt(pos);
        unsigned stopped=0;
        for(unsigned i=0;i<limit;i++){
            if(mw_screen_stop()){stopped=INTERRUPTED;break;}
            left--;
            if(!*p){stopped=1;break;}
            unsigned bytes=0;while(bytes<4&&p[bytes])bytes++;
            mw_chat_piece(p,bytes,++pos,left);p+=bytes;
            delay(100);
        }
        mw_chat_end(stopped,pos,left);
    }
}
U MW_EFI fixture(void *image,void *st){
    void *bs=*(void**)((B*)st+96);
    if(CALL(256,0ULL,0ULL,0ULL,(void*)0)||mw_screen_prepare(bs))stop(18);
    for(int i=0;i<2;i++){
        U bytes=sizeof map,key=0,stride=0;uint32_t version=0;
        if(CALL(56,&bytes,map,&key,&stride,&version))stop(19);
        U e=CALL(232,image,key);
        if(!e){
            __asm__ volatile("cli");
            if(mw_screen_start())stop(20);
            mw_chat_boot("Preparing the keyboard and replay...",100);
            delay(1800);
            replay();
            mw_chat_event("DONE");
            stop(16);
        }
        if(e!=MW_EFI_ERROR(2))break;
    }
    stop(21);
}
