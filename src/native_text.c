/* SPDX-License-Identifier: Apache-2.0
 * One disposable native-storage model consumer. No EFI service or allocation
 * after entry. Reuses the checked text owner/cycle, vector-state wrapper and
 * native NVMe owner. Storage reads occur only after the pure scope is restored.
 */
#include "native_text.h"
#include "local_chat.h"
#include "text_cycle_probe.h"
#include "text_model.h" /* exact host-generated role metadata, not weights */
#include "resident_model.h" /* logical image length */
#include "stream_model.h" /* fixed spans, slot geometry, extent digests; NOT weights */
#include "image_sha256.h"
_Static_assert(MW_LANE_PARTS==MW_STREAM_PARTS&&MW_STREAM_PART_SLOTS&&
               MW_STREAM_SLOTS<=MW_STREAM_PART_SLOTS*MW_STREAM_PARTS,"cache parts");
#include "row_history.h" /* Terminal builds carry only the expected state size. */
#include "text_math.h"
#ifdef MW_STREAM122
#define FILE_BYTES UINT64_C(76536964288)
#else
#define FILE_BYTES UINT64_C(22016023168)
#endif
#define CONTEXT MW_CONTEXT_MAX
#include "bulk_memory.h"
#if !defined(MW_STREAM_PARALLEL_HASH)
#error Phase 3 needs parallel Stream8 chat
#endif
_Static_assert(MW_STREAM_SLOTS==MW_CHAT_SLOTS&&MW_TOK_CONTEXT==CONTEXT,"interactive capacities");
static int stop_requested;
#define VOCAB 248320u
#define ROUTES (MW_TEXT_MAX_LAYERS*8u)
#define TOKEN 760u
_Static_assert(MW_TEXT_BIAS==0,"native offsets are absolute on the raw namespace");
typedef uint64_t U;typedef uint8_t B;
static MwNativeTextPayload *active;
static MwPure pending;static void *pending_arg;
static unsigned cpu_bad;
extern int64_t MW_ABI mw_vector_call(int64_t (MW_ABI *)(void));
extern U mw_scope_xcr_before,mw_scope_xcr_after;
#ifdef MW_NATIVE_TEXT_TEST
extern void MW_ABI mw_native_test_snapshot(U*,U*,uint32_t*);
extern void MW_ABI mw_native_test_quarantine(void) __attribute__((noreturn));
#define snapshot mw_native_test_snapshot
#define quarantine mw_native_test_quarantine
#else
static void snapshot(U *cr4,U *flags,uint32_t *mx){
    __asm__ volatile("mov %%cr4,%0;pushfq;popq %1;stmxcsr %2":"=&r"(*cr4),"=&r"(*flags),"=m"(*mx));
}
static __attribute__((noreturn)) void quarantine(void){
    __asm__ volatile("cli");for(;;)__asm__ volatile("hlt");
}
#endif
static U status(int e){return (U)(int64_t)e;}
static int put(const void *p,U n){
    if(!active||pending||active->io.in_scope||cpu_bad)return 1;
    int e=mw_ebs_write(p,n);
    if(e)active->sink_error=1;
    return e;
}
static int text(const char *s){U n=0;while(s[n])n++;return put(s,n);}
/* Model STEP/RESULT have eight fields. The existing scalar reporter's six-field
 * contract remains unchanged; this concrete bounded binary consumer owns its
 * longer frame. Prefixes are short literals, never payload delimiters. */
static int fields(const char *s,const U *v,unsigned n){
    char b[224];U at=0;
    if(!s||!v||!n||n>8)return 1;
    while(s[at]){if(at>=79)return 1;b[at]=s[at];at++;}
    if(at+(U)n*17>sizeof b)return 1;
    for(unsigned i=0;i<n;i++){
        for(unsigned j=0;j<16;j++)b[at++]="0123456789abcdef"[(v[i]>>((15-j)*4))&15];
        b[at++]=i+1==n?'\n':' ';
    }
    return put(b,at);
}
static U stream_allocated(const MwNativeTextPayload *p){
    U total=(p->image_pages+p->workspace_pages)*4096+MW_NVM_ARENA_BYTES+((sizeof *p+4095)&~UINT64_C(4095));
    for(unsigned i=0;i<MW_STREAM_PARTS;i++)total+=mw_native_text_part_pages(i)*4096;
    return total;
}
static int64_t MW_ABI thunk(void){
    return pending(pending_arg);
}
int MW_ABI mw_lane_control_ready(void *context){
    return active&&context==active&&!pending&&!active->io.in_scope&&!cpu_bad;
}
static int MW_ABI scope(void *context,MwPure fn,void *arg){
    MwNativeTextPayload *p=context;U c0,c1,f0,f1;uint32_t m0,m1;
    if(!p||p!=active||!fn||pending||p->io.in_scope||cpu_bad)return MW_TEXT_SCOPE;
    pending=fn;pending_arg=arg;p->io.in_scope=1;
    snapshot(&c0,&f0,&m0);int64_t e=mw_vector_call(thunk);snapshot(&c1,&f1,&m1);
    pending=NULL;pending_arg=NULL;p->io.in_scope=0;p->scopes++;
    if(c0!=c1||mw_scope_xcr_before!=mw_scope_xcr_after||((f0^f1)&512)||((m0^m1)&0xffc0)){
        cpu_bad=1;quarantine(); /* NO ordinary I/O, cleanup or return after mismatch */
    }
    return e?MW_TEXT_ARITH:0;
}
/* Entry to a read or borrow may evict a slot. Unknown ownership never
 * returns the buffers. */
static void stream_idle(const void *context){
    if(!active||context!=&active->io)quarantine();
#ifdef MW_STREAM_PARALLEL_HASH
    if(!mw_lane_control_ready(active))quarantine();
#endif
    /* Latch only. Never unwind a model call, a helper job or a DMA. */
    if(!(active->io.calls&31))stop_requested|=mw_screen_stop();
    MwSmpPayload *s=MW_TEAM(active);
    for(unsigned i=0;i<mw_smp_helpers(s);i++){
#ifdef MW_STREAM_PARALLEL_HASH
        if(__atomic_load_n(&s[i].phase,__ATOMIC_ACQUIRE)!=MW_IDLE||
           s[i].lane.hash_issued!=s[i].lane.hash_completed)quarantine();
#endif
        if(s[i].lane.issued!=s[i].lane.completed)quarantine();
    }
}
#ifdef MW_STREAM_SHA7
/* All seven lanes, already mapped and idle. Plane k of the next miss is hash
 * job 3*misses+k+1 on each, independent of the row sequence. Check the whole
 * team before publishing anything. */
void MW_ABI mw_stream_hash7_submit(MwStreamRead *r,unsigned k,const void *data,U n){
    if(!mw_lane_control_ready(active)||r!=&active->io||k>2||n<7||n>MW_NVM_MAX_READ||
       r->controller->outstanding||r->misses>=UINT64_MAX/3)quarantine();
    MwSmpPayload *s=MW_TEAM(active);
    const U done=3*r->misses+k;
    if(mw_smp_helpers(s)!=7)quarantine();
    for(unsigned j=0;j<7;j++){
        const MwLane *l=&s[j].lane;
        if(l->phase!=&s[j].phase||__atomic_load_n(l->phase,__ATOMIC_ACQUIRE)!=MW_IDLE||
           l->issued!=l->completed||l->hash_issued!=done||l->hash_completed!=done)quarantine();
    }
    for(unsigned j=0;j<7;j++){
        MwLane *l=&s[j].lane;
        const U first=n*j/7;
        l->hash_data=(const B*)data+first;l->hash_bytes=n*(j+1)/7-first;l->hash_issued=done+1;
        __atomic_store_n(l->phase,MW_HASH_RUN,__ATOMIC_RELEASE);
    }
}
int MW_ABI mw_stream_hash7_join(MwStreamRead *r,unsigned k,B digest[7][32]){
    if(!mw_lane_control_ready(active)||r!=&active->io||k>2)quarantine();
    MwSmpPayload *s=MW_TEAM(active);
    const U job=3*r->misses+k+1;
    int bad=0;
    for(unsigned j=0;j<7;j++){
        MwLane *l=&s[j].lane;
        if(mw_smp_wait(s+j,MW_HASH_DONE)||__atomic_load_n(l->phase,__ATOMIC_ACQUIRE)!=MW_HASH_DONE||
           l->hash_issued!=job||l->hash_completed!=job)quarantine();
        bad|=l->status;
        for(unsigned i=0;i<32;i++)digest[j][i]=l->digest[i];
        __atomic_store_n(l->phase,MW_IDLE,__ATOMIC_RELEASE);
    }
    return bad;
}
#elif defined(MW_STREAM_PARALLEL_HASH)
/* Fixed lanes 0 and 1, already mapped and idle. Hash jobs use the next
 * miss number, independent of the row sequence. */
int MW_ABI mw_stream_hash_plane(MwStreamRead *r,unsigned k,const void *data,U n,B down[32]){
    if(!mw_lane_control_ready(active)||r!=&active->io||k>2||r->controller->outstanding)quarantine();
    MwSmpPayload *s=MW_TEAM(active);
    if(k==2)return mw_image_sha256(data,n,down);
    MwLane *l=&s[k].lane;
    if(l->phase!=&s[k].phase||__atomic_load_n(l->phase,__ATOMIC_ACQUIRE)!=MW_IDLE||
       l->issued!=l->completed||l->hash_issued!=r->misses||l->hash_completed!=r->misses)quarantine();
    l->hash_data=data;l->hash_bytes=n;l->hash_issued=r->misses+1;
    __atomic_store_n(l->phase,MW_HASH_RUN,__ATOMIC_RELEASE);
    return 0;
}
int MW_ABI mw_stream_hash_join(MwStreamRead *r,unsigned jobs,B digest[][32]){
    if(!mw_lane_control_ready(active)||r!=&active->io||jobs>2)quarantine();
    MwSmpPayload *s=MW_TEAM(active);
    int bad=0;
    for(unsigned k=0;k<jobs;k++){
        MwLane *l=&s[k].lane;
        if(mw_smp_wait(s+k,MW_HASH_DONE)||__atomic_load_n(l->phase,__ATOMIC_ACQUIRE)!=MW_HASH_DONE||
           l->hash_issued!=r->misses+1||l->hash_completed!=l->hash_issued)quarantine();
        bad|=l->status;
        for(unsigned j=0;j<32;j++)digest[k][j]=l->digest[j];
        __atomic_store_n(l->phase,MW_IDLE,__ATOMIC_RELEASE);
    }
    return bad;
}
#endif
static const void *MW_ABI stream_span(void *context,U off,U n){
    stream_idle(context);
    const void *lent=mw_stream_span(context,off,n);
    return lent;
}
static int MW_ABI read_progress(void *context,U offset,void *dst,U n){
    stream_idle(context);
    int refused=mw_stream_read(context,offset,dst,n);
    if(refused)return 1;
    MwStreamRead *r=context;
    (void)r; /* No observation I/O inside measured model calls. */
    return 0;
}
U MW_EBS_ABI mw_native_text_workspace_bytes(void){
    const MwTextModel *m=&mw_text_model;
    if(m->file_bytes!=FILE_BYTES||m->vocab!=VOCAB||m->layers!=MW_TEXT_MAX_LAYERS||m->used!=8)return 0;
    U need=mw_text_bytes(m,CONTEXT,MW_TEXT_PACKED_MAX);
    if(!need||MW_ROW_STATE_BYTES>UINT64_MAX-need)return 0;
    need+=MW_ROW_STATE_BYTES;
    return need;
}
_Static_assert(MW_RESIDENT_FILE_BYTES==FILE_BYTES,"sole approved resident image");
#define IMAGE_BYTES MW_STREAM_FIXED_BYTES
static U part_slots(unsigned i){
    const U first=(U)i*MW_STREAM_PART_SLOTS;
    if(i>=MW_STREAM_PARTS||first>=MW_STREAM_SLOTS)return 0;
    return MW_STREAM_SLOTS-first<MW_STREAM_PART_SLOTS?MW_STREAM_SLOTS-first:MW_STREAM_PART_SLOTS;
}
U MW_EBS_ABI mw_native_text_part_pages(unsigned i){return (part_slots(i)*MW_STREAM_SLOT_BYTES+4095)/4096;}
/* Here "frozen" is exact accounting on a live controller: every native read
 * since the fixed arena was verified is one of three per expert miss. */
static int storage_frozen(const MwNativeTextPayload *p){
    const MwNvme *c=&p->controller;const MwStreamRead *r=&p->io;
#ifdef MW_STREAM_SHA7
    /* Three plane jobs per published expert on every helper. */
    if(r->misses>UINT64_MAX/3)return 0;
    for(unsigned k=0;k<7;k++){
        const MwLane *l=&MW_TEAM(p)[k].lane;
        if(l->hash_issued!=3*r->misses||l->hash_completed!=3*r->misses)return 0;
    }
#elif defined(MW_STREAM_PARALLEL_HASH)
    for(unsigned k=0;k<2;k++){
        const MwLane *l=&MW_TEAM(p)[k].lane;
        if(l->hash_issued!=r->misses||l->hash_completed!=r->misses)return 0;
    }
#endif
    return r->ready&&!r->first_error&&c->initialized&&c->dma_pinned&&!c->failed&&!c->outstanding&&
        c->read_requests==p->loaded_requests+3*r->misses&&
        c->published_bytes==p->loaded_published+r->read_bytes;
}
U MW_EBS_ABI mw_native_text_image_bytes(void){return IMAGE_BYTES;}
static int ram(const MwNvmeCpu *cpu,const void *p,U bytes){
    U at=(U)(uintptr_t)p;if(!p||!bytes||bytes>UINT64_MAX-at)return -1;
    while(bytes){U n=bytes>(1u<<20)?(1u<<20):bytes;
        if(mw_nvme_identity_range(cpu,mw_nvme_table_read,(void*)cpu,at,n,6))return -1;
        at+=n;bytes-=n;
    }
    return 0;
}
static int readonly_ram(const MwNvmeCpu *cpu,const B *begin,U bytes){
    U at=(U)(uintptr_t)begin;if(!at||!bytes||bytes>UINT64_MAX-at)return 1;
    U end=at+bytes;
    while(at<end){MwNvmeMapping m={0};if(mw_nvme_mapping(cpu,mw_nvme_table_read,(void*)cpu,at,&m)||m.physical!=at||m.effective_type!=6)return 1;
        U n=4096-(at&4095);at+=n<end-at?n:end-at;}
    return 0;
}
extern const B mw_tokenizer_blob_start[],mw_tokenizer_blob_end[];
/* Constants are readable WB, not falsely required to be CPU-writable. The
 * interpreter separately excludes unsupported access-control modes. */
static int codec_ram(const MwNvmeCpu *cpu){
    U at=(U)(uintptr_t)mw_tokenizer_blob_start,end=(U)(uintptr_t)mw_tokenizer_blob_end;
    if(!at||end<=at||end-at>(32u<<20))return 1;
    return readonly_ram(cpu,mw_tokenizer_blob_start,end-at);
}
static int mapping(const MwNvmeCpu *cpu,unsigned kind,U at){
    MwNvmeMapping m={0};if(mw_nvme_mapping(cpu,mw_nvme_table_read,(void*)cpu,at,&m))return 1;
    U a[6]={kind,at,m.physical,m.page_bytes,m.leaf_entry,m.writable};
    U b[6]={kind,m.pat_index,m.pat_type,m.mtrr_type,m.effective_type,0};
    return fields("MW-NATIVE-TEXT-MAPPING ",a,6)||fields("MW-NATIVE-TEXT-TYPE ",b,6);
}
static void finish(MwNativeTextPayload *p,unsigned phase,int primary) MW_EBS_NORETURN;
static void finish(MwNativeTextPayload *p,unsigned phase,int primary){
    if(cpu_bad)quarantine();
    MwNvme *c=&p->controller;int q=0;
    /* Judge on-demand accounting while the controller is still live. */
    const int accounted=!p->io.ready||storage_frozen(p);
    if(p->transport.quiet_checks&&c->reset_ticks)q=mw_nvme_quiesce(c);
    U a[6]={status(q),c->dma_pinned,c->outstanding,c->initialized,c->read_commands,c->published_bytes};
    int failed=primary||p->io.first_error||p->sink_error||q||c->dma_pinned||c->outstanding||c->initialized;
    if(!accounted)failed=1;
    if(fields("MW-NATIVE-TEXT-QUIESCE ",a,6))failed=1;
    MwNvmeTransport *t=&p->transport;
    U pm[6]={t->pm_port,t->pm_elapsed,t->pm_reads,t->pm_wraps,t->pm_max_step,1};
    if(fields("MW-NATIVE-TEXT-PMSUM ",pm,6))failed=1;
    U result[8]={phase,status(primary),status(p->io.first_error),status(q),p->io.calls,p->io.bytes,p->scopes,p->sink_error};
    if(fields("MW-NATIVE-TEXT-STATUS ",result,8))failed=1;
    if(!failed&&text("MW-NATIVE-TEXT-DONE\n"))failed=1;
    /* All memory stays retained. Unresolved DMA ownership is not released by
     * a model clear or a printed result; external disposable-guest end contains it. */
    mw_ebs_stop(!failed,status(primary?primary:q));
}
#include "image_sha256.h"
extern const uint32_t mw_row_parallel;
extern const uint32_t mw_row_direct;
void MW_ABI mw_lane_quarantine(void){quarantine();}
int MW_ABI mw_lane_wait(void *ctx,unsigned state){
    MwNativeTextPayload *p=ctx;
    if(p!=active||pending||p->io.in_scope||cpu_bad)quarantine();
    MwSmpPayload *team=MW_TEAM(p);
    for(unsigned i=0;i<mw_smp_helpers(team);i++)
        if(mw_smp_wait(team+i,state))return -1;
    return 0;
}
static int generate(MwNativeTextPayload *p,unsigned limit,unsigned *spent){
    static const uint32_t stops[]={248044,248046,248063,248064,248065};
    MwText *t=&p->owner;MwTokenWork *w=&p->live_input;
    const float *scores=NULL;const uint32_t *routes=NULL;
    const unsigned count=w->count,base=t->pos;
    /* Only the persistent prefix and position carry over to the next step.
     * All workers have joined. Cache state and work counters stay cumulative. */
    if(t->state_bytes!=MW_ROW_STATE_BYTES||t->rec!=(float*)p->workspace||
       t->state_bytes>p->workspace_bytes/2)return MW_TEXT_ARITH;
    B *checkpoint=p->workspace+(p->workspace_bytes-MW_ROW_STATE_BYTES);
    mw_bulk_copy(checkpoint,t->rec,t->state_bytes);
    const U before_reads=p->io.read_bytes;
    p->io.turn_read_ticks=0;
    stop_requested=0;
    if(text("MW-LIVE-INPUT\n")||put(w->ids,count*4))return MW_TEXT_READ;
    for(unsigned i=0;i<count;i++){
        int e=i+1==count?mw_text_step(t,w->ids[i],&scores,&routes):mw_text_advance(t,w->ids[i],&routes);
        if(e)return e;
        if(t->failed||t->pos!=base+i+1||!routes||!storage_frozen(p))return MW_TEXT_ARITH;
        mw_chat_stats(p->io.used,p->io.hits,p->io.misses,p->io.read_bytes-before_reads,p->io.turn_read_ticks);
        /* Resolve the last prompt step before advertising Stop reply. */
        if(mw_screen_stop()||stop_requested){
            mw_bulk_copy(t->rec,checkpoint,t->state_bytes);
            t->pos=base;
            mw_chat_cancel();
            return 0;
        }
        mw_chat_prompt(t->pos);
    }
    unsigned selected=0,emitted=0,eog=0;
    while(selected<limit){
        if(mw_screen_stop()||stop_requested)break;
        MwCycleChoice choice;
        int e=mw_cycle_choose(scores,VOCAB,MW_TOK_ELIGIBLE,stops,5,&choice);
        if(e)return e;
        U decision[4]={selected,t->pos,choice.token,choice.eog};
        selected++;(*spent)++;
        if(fields("MW-LIVE-CHOICE ",decision,4))return MW_TEXT_READ;
        if(choice.eog){eog=1;break;}
        scores=NULL;routes=NULL;
        e=selected==limit?mw_text_advance(t,choice.token,&routes):mw_text_step(t,choice.token,&scores,&routes);
        if(e)return e;
        if(t->failed||t->pos!=base+count+selected||!routes||!storage_frozen(p))return MW_TEXT_ARITH;
        const B *piece;uint32_t n;
        if(mw_tokenizer_piece(&p->live_codec,choice.token,0,&piece,&n))return MW_TEXT_ARITH;
        U release[3]={emitted,t->pos,n};
        if(fields("MW-LIVE-PIECE ",release,3)||(n&&put(piece,n)))return MW_TEXT_READ;
        mw_chat_stats(p->io.used,p->io.hits,p->io.misses,p->io.read_bytes-before_reads,p->io.turn_read_ticks);
        mw_chat_piece(piece,n,t->pos,MW_CHAT_LIMIT-*spent);
        emitted++;
    }
    mw_chat_end(!eog&&selected<limit?INTERRUPTED:eog,t->pos,MW_CHAT_LIMIT-*spent);
    U done[7]={selected,emitted,eog,t->pos,p->io.borrowed,p->io.borrowed_bytes,p->io.bytes};
    return fields("MW-LIVE-END ",done,7)?MW_TEXT_READ:0;
}
/* The previous assistant stop wasn't fed. Append the role boundary only
 * when a complete new frame and its reply reserve have been admitted. */
static int terminal_encode(MwNativeTextPayload *p,const B *line,unsigned n){
    static const B boundary[]="<|im_end|>\n";
    static const B start[]="<|im_start|>user\n";
    static const B end[]="<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    B frame[256+sizeof boundary+sizeof start+sizeof end];
    unsigned k=0,prior=p->owner.pos!=0;
    if(prior)for(unsigned i=0;i<sizeof boundary-1;i++)frame[k++]=boundary[i];
    for(unsigned i=0;i<sizeof start-1;i++)frame[k++]=start[i];
    for(unsigned i=0;i<n;i++)frame[k++]=line[i];
    for(unsigned i=0;i<sizeof end-1;i++)frame[k++]=end[i];
    MwTokenWork *w=&p->live_input;w->capacity=CONTEXT;
    int rc=mw_tokenizer_encode(&p->live_codec,frame,k,1,w);
    if(rc)return rc;
    static const uint32_t tags[]={248046,248045,248046,248045,248068,248069};
    unsigned next=1-prior;
    for(unsigned i=0;i<w->count;i++)if(w->ids[i]>=MW_TOK_BASE){
        if(next==6||w->ids[i]!=tags[next++])return MW_TOK_REFUSED;
    }
    if(next!=6)return MW_TOK_REFUSED;
    return 0;
}
static int command(const B *line,unsigned n,const char *cmd){
    unsigned i=0;while(i<n&&cmd[i]&&line[i]==(B)cmd[i])i++;
    return i==n&&!cmd[i];
}
/* Calibrate once against the admitted Q35 PM clock. No assumptions about
 * guest CPU frequency. A bad clock leaves the rate unavailable. */
static U chat_hz(const MwNativeTextPayload *p){
    uint32_t first,now;
    if(mw_nvme_pm_clock_recheck(&p->clock,&first))return 0;
    U start=mw_chat_ticks();
    for(unsigned i=0;i<(1u<<20);i++){
        if(mw_nvme_pm_clock_recheck(&p->clock,&now))break;
        U span=(now-first)&MW_NVM_PM_MASK;
        if(span<MW_NVM_PM_HZ/16)continue;
        U ticks=mw_chat_ticks()-start;
        if(span>=MW_NVM_PM_HZ||ticks>UINT64_MAX/MW_NVM_PM_HZ)break;
        U hz=ticks*MW_NVM_PM_HZ/span;
        return hz<=UINT64_C(20000000000)?hz:0;
    }
    return 0;
}
static int terminal(MwNativeTextPayload *p){
    MwText *t=&p->owner;MwTokenWork *w=&p->live_input;
    unsigned spent=0;
    U frequency=chat_hz(p);
    mw_chat_start(&p->log,stream_allocated(p)>>20,frequency);
    for(;;){
        spent=0;
        const unsigned left=MW_CHAT_LIMIT-spent;
        U ready[]={t->pos,left};
        B line[256];uint32_t n=0;
        if(fields("MW-CHAT-READY ",ready,2))return MW_TEXT_READ;
        MwSmpPayload *team=MW_TEAM(p);
        if(!storage_frozen(p))return MW_TEXT_ARITH;
        stream_idle(&p->io);
        for(unsigned i=0;i<mw_smp_helpers(team);i++)__atomic_store_n(&team[i].editor_wait,1,__ATOMIC_RELEASE);
        int rx=mw_chat_read(line,&n,t->pos,left);
        for(unsigned i=0;i<mw_smp_helpers(team);i++)__atomic_store_n(&team[i].editor_wait,0,__ATOMIC_RELEASE);
        if(rx<0)return MW_TEXT_READ;
        if(!rx&&command(line,n,"/quit"))return 0;
        if(!rx&&command(line,n,"/clear")){
            MwTextCleared c={0};
            if(t->pos){int e=mw_cycle_clear_checked(t,&c);if(e)return e;}
            if(!storage_frozen(p)||t->pos||!t->ready||t->failed||t->state_bytes!=MW_ROW_STATE_BYTES)return MW_TEXT_ARITH;
            mw_chat_notice(CLEARED);
            U clear[]={c.position,c.populated,c.bytes,spent};
            if(fields("MW-CHAT-CLEAR ",clear,4))return MW_TEXT_READ;
            continue;
        }
        if(!left){if(text("MW-CHAT-LIMIT\n"))return MW_TEXT_READ;continue;}
        const unsigned base=t->pos;
        int enc=rx||!n||line[0]=='/'?MW_TOK_REFUSED:terminal_encode(p,line,n);
        if(enc==MW_TOK_DATA)return MW_TEXT_ARITH;
        unsigned limit=left<MW_REPLY_MAX?left:MW_REPLY_MAX;
        unsigned room=enc||base>=CONTEXT||w->count>=CONTEXT-base?0:CONTEXT-base-w->count;
        if(limit>room)limit=room;
        if(!limit){
            mw_chat_notice(enc&&enc!=MW_TOK_LIMIT?INVALID:FULL);
            if(text(enc&&enc!=MW_TOK_LIMIT?"MW-CHAT-INVALID\n":"MW-CHAT-FULL\n"))return MW_TEXT_READ;
            continue;
        }
        const unsigned count=w->count;
        U accepted[]={base,count,limit};
        if(fields("MW-CHAT-ACCEPT ",accepted,3))return MW_TEXT_READ;
        mw_chat_bound(limit);
        mw_chat_accept(count);
        int e=generate(p,limit,&spent);
        if(e)return e;
    }
}
/* Only the explicit span arm admits model pointers after checking all APs.
 * Tile, x and destination live through matching completion. */
static int history(MwNativeTextPayload *p){
    MwSmpPayload *s=MW_TEAM(p);MwText *t=&p->owner;
    U mode[4]={mw_row_parallel,34,32,0};
    if(mw_row_direct!=1)return MW_TEXT_REFUSED;
    mode[2]=MW_REPLY_MAX;
    mode[1]=0; /* actual prompt counts follow each line */
    mode[3]=mw_smp_helpers(s);
    if(!mw_row_parallel||(mode[3]!=1&&mode[3]!=3&&mode[3]!=7))return MW_TEXT_SCOPE;
    U policy[2]={1,mw_row_direct};
    if(mode[3]!=7||mw_row_direct>1||fields("MW-SPAN-MODE ",policy,2))return MW_TEXT_SCOPE;
    U admission[2]={1,mw_row_integer};
    if(mw_row_integer!=1)return MW_TEXT_SCOPE;
    if(mw_row_direct!=1||mw_row_integer>1||fields("MW-ROW-ADMISSION ",admission,2))return MW_TEXT_SCOPE;
    U grouping[2]={1,mw_row_group};
    if(mw_row_group!=1)return MW_TEXT_SCOPE;
    if(mw_row_integer!=1||mw_row_group>1||fields("MW-ROW-GROUP ",grouping,2))return MW_TEXT_SCOPE;
    if(mw_row_parallel>1||fields("MW-ROW-SETUP ",mode,4))return MW_TEXT_READ;
    mw_chat_boot("Starting eight CPUs...",100);
    U owner_bytes=p->workspace_bytes;
    owner_bytes-=MW_ROW_STATE_BYTES; /* Only the BSP owns the rollback tail. */
    if(mw_row_parallel){
        s->lane.ctx=p;s->lane.scope=scope;
        unsigned n=mw_smp_helpers(s);
        for(unsigned i=0;i<n;i++){
            s[i].lane.next=i+1<n?&s[i+1].lane:NULL;
            mw_smp_start(s+i,p->workspace,owner_bytes);
            U leaves=0;
            if(mw_row_direct){
                leaves=mw_smp_allow_model(s+i,p->io.image,p->io.source_bytes);
                if(!leaves)quarantine();
                /* The cache allocations, each checked in this helper's own map. */
                for(unsigned k=0;part_slots(k);k++){
                    U more=mw_smp_allow_model(s+i,p->part[k],part_slots(k)*MW_STREAM_SLOT_BYTES);
                    if(!more)quarantine();
                    leaves+=more;
                }
            }
            U map[5]={i,s[i].ap_id,s[i].lane.model,s[i].lane.model_bytes,leaves};
            if(fields("MW-SPAN-MAP ",map,5))quarantine();
        }
    }
    int rc=mw_text_init(t,&mw_text_model,CONTEXT,p->workspace,owner_bytes,
                        MW_TEXT_PACKED_MAX,read_progress,&p->io,scope,p);
    if(!rc&&(!t->ready||t->failed||t->pos||t->state_bytes!=MW_ROW_STATE_BYTES))rc=MW_TEXT_ARITH;
    if(!rc&&mw_row_parallel){t->rows=mw_lane_rows;t->rows_ctx=&s->lane;}
    if(!rc&&mw_row_direct)t->borrow=stream_span;
    if(!rc&&mw_row_group)t->group=mw_lane_group;
    if(!rc&&mw_tokenizer_open(mw_tokenizer_blob_start,(uintptr_t)mw_tokenizer_blob_end-(uintptr_t)mw_tokenizer_blob_start,&p->live_codec))rc=MW_TEXT_REFUSED;
    if(!rc&&text("MW-ROW-INITIALIZED\n"))rc=MW_TEXT_READ;
    if(!rc)rc=terminal(p);
    if(mw_row_parallel){
        if(text("MW-ROW-STOP\n"))rc=MW_TEXT_READ;
        mw_lane_stop(&s->lane);
        for(unsigned i=0;i<mw_smp_helpers(s);i++)mw_smp_result(s+i);
    }
    return rc;
}
void MW_EBS_ABI mw_native_text_enter(MwNativeTextPayload *p){
    active=p;pending=NULL;pending_arg=NULL;cpu_bad=0;
    if(!p||!p->arena||!p->workspace||p->arena_bytes!=MW_NVM_ARENA_BYTES||
       !p->workspace_bytes||p->workspace_bytes!=mw_native_text_workspace_bytes()||
       p->workspace_pages!=(p->workspace_bytes+4095)/4096)mw_ebs_fail(0x401);
    if(!p->image||((U)(uintptr_t)p->image&4095)||p->image_bytes!=IMAGE_BYTES||
       p->image_pages!=(IMAGE_BYTES+4095)/4096)mw_ebs_fail(0x426);
    for(unsigned i=0;i<MW_STREAM_PARTS;i++)
        if(!p->part[i]!=!part_slots(i)||((U)(uintptr_t)p->part[i]&4095))mw_ebs_fail(0x433);
    mw_ebs_start_output();if(text("MW-NATIVE-TEXT-BEGIN\n"))mw_ebs_stop(0,0x402);
    U first=0,last=0;uint32_t raw_first=0,raw_last=0;
    if(mw_nvme_pm_clock_recheck(&p->clock,&raw_first))mw_ebs_fail(0x403);
    first=raw_first;
    MwEbsPayload *life=&p->lifetime;
    U exit[6]={life->map_bytes,life->map_key,life->descriptor_size,life->descriptor_version,life->map_calls,life->exit_calls};
    U clock[6]={p->clock.lpc_id,p->clock.pmbase,p->clock.control,p->clock.port,MW_NVM_PM_TICKS_PER_MS,p->clock.span};
    if(fields("MW-NATIVE-TEXT-EXIT ",exit,6)||fields("MW-NATIVE-TEXT-PMCLOCK ",clock,6))mw_ebs_stop(0,0x404);
    MwNvmeCpu cpu;if(mw_nvme_cpu_snapshot(&cpu))mw_ebs_fail(0x405);
    U cf[6]={cpu.cr0,cpu.cr3,cpu.cr4,cpu.efer,cpu.maxphy,cpu.flags},mt[3]={cpu.pat,cpu.mtrr_cap,cpu.mtrr_default};
    if(fields("MW-NATIVE-TEXT-CPU ",cf,6)||fields("MW-NATIVE-TEXT-MEMORY ",mt,3))mw_ebs_stop(0,0x406);
    for(unsigned i=0;i<(cpu.mtrr_cap&255);i++){U a[3]={i,cpu.variable[i].base,cpu.variable[i].mask};if(fields("MW-NATIVE-TEXT-MTRR ",a,3))mw_ebs_stop(0,0x407);}
    MwNvmePci pci;if(mw_nvme_pci_snapshot(&pci))mw_ebs_fail(0x408);
    U pa[6]={MW_NVME_BDF,pci.vendor_device,pci.class_revision,pci.command_status,pci.header,pci.seen_caps};
    U pb[6]={pci.bar0,pci.bar1,pci.pm_control,pci.pcie_device_control,pci.msi_control,pci.msix_control};
    if(fields("MW-NATIVE-TEXT-PCI-A ",pa,6)||fields("MW-NATIVE-TEXT-PCI-B ",pb,6))mw_ebs_stop(0,0x409);
    if((pci.bar0&15)!=4||(pci.command_status&6)!=6||!(pci.seen_caps&2)||
       ((pci.seen_caps&1)&&(pci.pm_control&3))||(pci.pcie_device_control&0x810))mw_ebs_fail(0x40a);
    U bar=((U)pci.bar1<<32)|(pci.bar0&~15u),arena=(U)(uintptr_t)p->arena,work=(U)(uintptr_t)p->workspace;
    if(!bar||bar>=(UINT64_C(1)<<47)||MW_NVME_BAR_USED>UINT64_MAX-bar||
       p->workspace_pages>UINT64_MAX/4096||mw_nvme_identity_range(&cpu,mw_nvme_table_read,&cpu,bar,MW_NVME_BAR_USED,0)||
       ram(&cpu,p,sizeof(*p))||ram(&cpu,p->arena,p->arena_bytes)||ram(&cpu,p->workspace,p->workspace_pages*4096))mw_ebs_fail(0x40b);
    if(codec_ram(&cpu))mw_ebs_fail(0x421);
    if(p->image_pages>UINT64_MAX/4096||ram(&cpu,p->image,p->image_pages*4096))mw_ebs_fail(0x427);
    if(readonly_ram(&cpu,(const B*)mw_stream_spans,sizeof mw_stream_spans)||readonly_ram(&cpu,mw_stream_fixed_sha256,32)||
       readonly_ram(&cpu,mw_stream_expert_sha256[0],sizeof mw_stream_expert_sha256))mw_ebs_fail(0x432);
    for(unsigned i=0;part_slots(i);i++)
        if(ram(&cpu,p->part[i],mw_native_text_part_pages(i)*4096))mw_ebs_fail(0x434);
    U range[6]={bar,MW_NVME_BAR_USED,arena,p->arena_bytes,work,p->workspace_pages*4096};
    if(fields("MW-NATIVE-TEXT-RANGES ",range,6)||mapping(&cpu,0,bar)||mapping(&cpu,1,bar+MW_NVME_BAR_USED-1)||
       mapping(&cpu,2,arena)||mapping(&cpu,3,arena+p->arena_bytes-1)||mapping(&cpu,4,work)||mapping(&cpu,5,work+p->workspace_pages*4096-1))mw_ebs_stop(0,0x40c);
    U image[3]={(U)(uintptr_t)p->image,p->image_bytes,p->image_pages};
    if(fields("MW-RESIDENT-IMAGE ",image,3)||mapping(&cpu,6,image[0])||mapping(&cpu,7,image[0]+p->image_pages*4096-1))mw_ebs_stop(0,0x428);
    if(mw_nvme_pm_clock_recheck(&p->clock,&raw_last)||raw_first==raw_last)mw_ebs_fail(0x40d);
    last=raw_last;U samples[6]={p->clock.before,p->clock.after,first,last,24,1};
    if(fields("MW-NATIVE-TEXT-PMOBS ",samples,6))mw_ebs_stop(0,0x40d);
    MwNvmeOps ops;if(mw_nvme_transport_ops(&p->transport,bar,&p->clock,&ops))mw_ebs_fail(0x40e);
    int e=mw_nvme_open(&p->controller,&ops,p->arena,p->arena_bytes,FILE_BYTES);
    U opened[6]={status(e),p->controller.cap,p->controller.version,p->controller.namespace_blocks,p->controller.mdts,p->controller.max_transfer};
    U irq[6]={p->transport.quiet_before.command_status,p->transport.quiet_after.command_status,p->transport.quiet_after.msi_control,
        p->transport.quiet_after.msix_control,p->transport.quiet_checks,p->transport.config_writes};
    if(fields("MW-NATIVE-TEXT-OPEN ",opened,6)||fields("MW-NATIVE-TEXT-IRQ ",irq,6))finish(p,2,MW_TEXT_READ);
    if(e)finish(p,1,e);
    /* The controller stays open for routed experts. No model call before the
     * fixed arena is complete and its digest matches. */
    MwStreamConfig stream={&mw_text_model,mw_stream_spans,MW_STREAM_SPAN_COUNT,mw_stream_fixed_sha256,
        mw_stream_expert_sha256[0],p->image,MW_STREAM_FIXED_BYTES,MW_STREAM_SLOT_BYTES,MW_STREAM_SLOTS,
        MW_STREAM_PART_SLOTS,{0}};
    for(unsigned i=0;i<MW_STREAM_PARTS;i++)stream.part[i]=p->part[i];
    if((e=mw_stream_bind(&p->io,&p->controller,&stream,p->workspace,p->workspace_bytes)))finish(p,4,e);
    e=mw_stream_load(&p->io);
    if(e)finish(p,4,e);
    p->loaded_requests=p->controller.read_requests;p->loaded_commands=p->controller.read_commands;
    p->loaded_dma=p->controller.dma_bytes;p->loaded_published=p->controller.published_bytes;
    if(!storage_frozen(p))finish(p,4,MW_TEXT_READ);
    U media[5]={FILE_BYTES,p->controller.namespace_bytes,512,p->controller.namespace_blocks-1,1}; /* NSID1, not EFI MediaId */
    U ws[2]={p->workspace_bytes,p->workspace_pages};
    if(text("MW-ROW-BEGIN\n"))finish(p,2,MW_TEXT_READ);
    if(fields("MW-TEXT-MEDIA ",media,5)||fields("MW-TEXT-WORKSPACE ",ws,2))finish(p,2,MW_TEXT_READ);
    int rc=history(p);
    U model[8]={status(rc),p->io.calls,p->scopes,status(p->io.first_error),MW_TEAM(p)->lane.completed,0,0,p->owner.pos};
    if(fields("MW-CYCLE-RESULT ",model,8))finish(p,2,rc?rc:MW_TEXT_READ);
    if(rc)finish(p,3,rc);
    if(text("MW-ROW-DONE\n"))finish(p,2,MW_TEXT_READ);
    finish(p,0,0);
}
