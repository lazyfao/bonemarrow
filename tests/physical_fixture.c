/* SPDX-License-Identifier: Apache-2.0
 * The chat console on firmware display and keys with one scripted answer and
 * no model. Only tests/physical.py boots it, under OVMF.
 */
#include "efi_screen.h"
#include "local_chat.h"
#include "worker_case.h"
void *memcpy(void *d,const void *s,size_t n){mw_bulk_copy(d,s,n);return d;}
typedef uint8_t B;
static int command(const B *line,unsigned n,const char *s){
    unsigned i=0;while(i<n&&s[i]&&line[i]==(B)s[i])i++;
    return i==n&&!s[i];
}
U MW_EFI fixture(void *image,System *st){
    static MwChatLog log;
    (void)image;
    if(!st||!st->boot||st->boot->watch(MW_WATCHDOG_SECONDS,0x10001,0,0)||mw_efi_screen_open(st))return MW_EFI_ERROR(3);
    if(!mw_cpu_ready()||mw_workers_open(st->boot)||mw_workers_enabled()!=3){
        st->out->text(st->out,L"CPU probe failed");return MW_EFI_ERROR(3);
    }
    int failed=mw_workers_begin()||numeric_case(8,272,0)||numeric_case(12,144,1)||
               mw_workers_observed()!=3;
    if(mw_workers_end()||failed){
        mw_workers_close();st->out->text(st->out,L"CPU rows failed");return MW_EFI_ERROR(3);
    }
    mw_chat_cpus(mw_workers_observed(),mw_workers_enabled(),mw_workers_async());
    if(mw_workers_close())return MW_EFI_ERROR(3);
    st->out->text(st->out,L"MP rows 3/3 match serial");
    mw_chat_capacity(480,2);
    mw_chat_boot("Scripted answer, no model...",100);
    mw_chat_start(&log,0,0);
    for(unsigned pos=0;;){
        B line[256];uint32_t n;
        mw_chat_read(line,&n,pos,MW_REPLY_MAX);
        if(command(line,n,"/quit"))break;
        if(command(line,n,"/clear")){pos=0;mw_chat_notice(CLEARED);continue;}
        unsigned count=n+12,left=MW_REPLY_MAX,stopped=1;
        if(pos+count+left>2048){mw_chat_notice(FULL);continue;}
        mw_chat_bound(left);
        mw_chat_accept(count);
        pos+=count;mw_chat_prompt(pos);
        for(const char *p="This reply is scripted. No model is loaded.";*p;p++){
            st->boot->stall(150000);
            if(mw_screen_stop()){stopped=INTERRUPTED;break;}
            mw_chat_piece((const B*)p,1,++pos,--left);
        }
        mw_chat_end(stopped,pos,left);
    }
    mw_efi_screen_close();
    st->out->text(st->out,mw_efi_screen_expired()?L"BoneMarrow closed: no key for a while.\r\n":L"BoneMarrow session ended.\r\n");
    return 0;
}
