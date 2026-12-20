/* SPDX-License-Identifier: Apache-2.0
 * Returning firmware only. Handles index private scratch, never APIC IDs.
 * The BSP owns all I/O, job publication and completion events. */
#include "efi_workers.h"
#include "efi_mp.h"
#include "image_sha256.h"
#include "gguf_math.h"
#include "dense_math.h"
#include "numeric.h"
#include "bulk_memory.h"
#include <stdatomic.h>

#ifdef MW_PHYSICAL_TEST
int mw_test_cpu(void);
void mw_test_snapshot(U *,U *,uint32_t *);
#define cpu mw_test_cpu
#define snapshot mw_test_snapshot
#else
static void snapshot(U *cr4,U *flags,uint32_t *mx){
    __asm__ volatile("mov %%cr4,%0;pushfq;popq %1;stmxcsr %2":"=&r"(*cr4),"=&r"(*flags),"=m"(*mx));
}
/* AVX2, FMA, F16C and XSAVE with x87, SSE and AVX state. Firmware must have
 * left x87/SSE usable. OSXSAVE itself is ours to set inside the scope. */
static int cpu(void){
    uint32_t a,b,c,d;U cr0,cr4,flags;
    __asm__ volatile("mov %%cr0,%0; mov %%cr4,%1; pushfq; popq %2":"=&r"(cr0),"=&r"(cr4),"=r"(flags));
    if((cr0&12)||!(cr4&512)||(flags&1024))return 0;
    __asm__ volatile("cpuid":"=a"(a),"=b"(b),"=c"(c),"=d"(d):"a"(0),"c"(0));if(a<13)return 0;
    __asm__ volatile("cpuid":"=a"(a),"=b"(b),"=c"(c),"=d"(d):"a"(1),"c"(0));
    const unsigned mask=(1u<<12)|(1u<<26)|(1u<<28)|(1u<<29);
    if((c&mask)!=mask||!(d&(1u<<24)))return 0;
    __asm__ volatile("cpuid":"=a"(a),"=b"(b),"=c"(c),"=d"(d):"a"(7),"c"(0));if(!(b&32))return 0;
    __asm__ volatile("cpuid":"=a"(a),"=b"(b),"=c"(c),"=d"(d):"a"(13),"c"(0));return (a&7)==7;
}
#endif
extern int MW_ABI mw_vector_call(MwPure,void *);
int mw_scoped(MwPure fn,void *arg){
    U c0,c1,f0,f1;uint32_t m0,m1;
    snapshot(&c0,&f0,&m0);
    int e=mw_vector_call(fn,arg);
    snapshot(&c1,&f1,&m1);
    if(c0!=c1||((f0^f1)&0x600)||m0!=m1)return MW_TEXT_SCOPE;
    return e;
}
static int MW_ABI ready(void *unused){
    (void)unused;
    /* One real Q8 row, exact FP32 result 3*2 + (-1)*2 = 4. No firmware
     * calls and no shared scratch. This does not count as participation. */
    static const uint8_t q[34]={0,0x3c,3,[33]=255};
    static const float x[32]={2,[31]=2};
    const struct mw_gguf_matrix m={8,32,1,sizeof q,q};
    float scratch[256],out;
    uint32_t bits;
    if(!mw_numeric_supported()||mw_gguf_matvec(&m,x,&out,scratch,256))return 1;
    mw_bulk_copy(&bits,&out,sizeof bits);
    return bits!=0x40800000u;
}
int mw_cpu_ready(void){return cpu()&&!mw_scoped(ready,NULL);}

typedef struct {
    _Alignas(64) float scratch[256];
    unsigned rank,enabled,eligible,usable,participated;
    U id;
    atomic_uint contacted;
    atomic_uint done;
    int rc;
} Worker;
typedef struct {
    const struct mw_gguf_matrix *gate,*up;
    const float *x;
    float *out,*other;
    const MwStreamHash *hash;
    U count;
} Job;
static struct {
    Services *bs;
    MwMpServices *mp;
    Worker *worker;
    U total,bsp,pages,dispatch_error;
    unsigned enabled,n,observed;
    int by_id;
    void *event;
    int active;
    atomic_uint epoch,stop,bad;
    Job job;
} team;
static Worker solo;
static const MwEfiGuid protocol={0x3fdda605,0xa76e,0x4f46,{0xad,0x29,0x12,0xf4,0x53,0x1b,0x3d,0x08}};
_Static_assert(offsetof(MwMpServices,all)==16&&offsetof(MwMpServices,who)==48,"PI MP services");
int mw_workers_async(void){return team.active;}
U mw_workers_error(void){return team.dispatch_error;}
unsigned mw_workers_enabled(void){return team.enabled;}
unsigned mw_workers_observed(void){return team.observed;}

/* On x86, PI ProcessorId is the hardware APIC ID, not a dense handle.
 * Prefer that identity when CPUID supplies it and the table agrees. This
 * avoids calling firmware concurrently from APs just to find scratch. */
#ifdef MW_PHYSICAL_TEST
U mw_test_id(void);
#define local_id mw_test_id
#else
static U local_id(void){
    uint32_t a,b,c,d;
    __asm__ volatile("cpuid":"=a"(a),"=b"(b),"=c"(c),"=d"(d):"a"(0xb),"c"(0));
    return (b&65535)?(U)d:UINT64_MAX;
}
#endif
static const uint16_t *site;
static unsigned seen,bsp_flags,healthy;
const uint16_t *mw_workers_stage(void){
    static uint16_t description[96];
    unsigned n=0;
    while(site[n]&&n<60){description[n]=site[n];n++;}
    /* enabled, observed enabled flags, healthy, BSP flags */
    unsigned v[]={team.enabled,seen,healthy,bsp_flags};
    for(unsigned i=0;i<4;i++){
        description[n++]=i?'/':' ';
        unsigned k=v[i]>9999?9999:v[i],d=1000;
        while(d>1&&k<d)d/=10;
        for(;d;d/=10)description[n++]='0'+k/d%10;
    }
    description[n]=0;return description;
}
static Worker *current(void){
    uintptr_t i=0;
    if(team.by_id){
        U id=local_id();
        for(;i<team.total&&team.worker[i].id!=id;i++);
    }else if(team.mp->who(team.mp,&i))i=team.total;
    if(i>=team.total||i==team.bsp){
        atomic_store(&team.bad,1);return NULL;
    }
    return team.worker+i;
}
static void MW_EFI probe(void *unused){
    (void)unused;
    Worker *w=current();
    if(!w)return;
    if(atomic_exchange(&w->contacted,1)){atomic_store(&team.bad,1);return;}
    if(!w->eligible)return;
    if(cpu()){
        int rc=mw_scoped(ready,NULL);
        if(rc==MW_TEXT_SCOPE)atomic_store(&team.bad,2);
        w->usable=!rc;
    }
    atomic_store(&w->done,1);
}
U mw_workers_open(Services *bs){
    mw_bulk_zero(&team,sizeof team);
    mw_bulk_zero(&solo,sizeof solo);
    team.bs=bs;team.worker=&solo;team.n=team.total=1;
    site=L"Locating firmware MP Services";
    seen=bsp_flags=healthy=0;
    MwMpServices *mp=NULL;
    U e=bs->protocol(&protocol,NULL,(void**)&mp);
    if(e==MW_EFI_ERROR(14)||e==MW_MP_UNSUPPORTED)return 0;
    if(e||!mp)return e?e:MW_MP_INVALID;
    /* Some implementations write only the low 32 bits of UINTN outputs. */
    uintptr_t total=0,enabled=0,bsp=0;
    site=L"Counting firmware processors";
    if(!mp->number)return MW_MP_INVALID;
    if((e=mp->number(mp,&total,&enabled)))return e;
    if(!enabled||enabled>total||total>UINT32_MAX)return MW_MP_INVALID;
    team.enabled=(unsigned)enabled;
    if(enabled==1)return 0;
    site=L"Identifying the boot processor";
    if(!mp->info||!mp->who||!mp->all)return MW_MP_INVALID;
    if((e=mp->who(mp,&bsp)))return e;
    if(bsp>=total)return MW_MP_INVALID;
    site=L"Allocating processor scratch";
    U at=0,pages=(total*sizeof(Worker)+4095)/4096;
    e=bs->pages(0,2,pages,&at);
    if(e)return e;
    team.worker=(Worker*)at;team.pages=pages;team.bsp=bsp;team.mp=mp;team.total=total;
    mw_bulk_zero(team.worker,pages*4096);
    team.by_id=local_id()!=UINT64_MAX;
    for(U i=0;i<total;i++){
        MwMpInfo info={0};
        site=L"Reading firmware processor information";
        if((e=mp->info(mp,i,&info)))return e;
        if(i==bsp)bsp_flags=info.status&7;
        site=L"Processor flags disagree with the boot processor handle";
        if(!!(info.status&1)!=(i==bsp))return MW_MP_INVALID;
        team.worker[i].id=info.id;
        if(i==bsp&&info.id!=local_id())team.by_id=0;
        if(team.by_id)for(U k=0;k<i;k++)if(team.worker[k].id==info.id)team.by_id=0;
        team.worker[i].enabled=!!(info.status&2);
        seen+=team.worker[i].enabled;
        team.worker[i].eligible=(info.status&6)==6;
        healthy+=team.worker[i].eligible;
    }
    site=L"Firmware enabled count disagrees with processor flags";
    if(seen!=enabled)return MW_MP_INVALID;
    /* RD450X reports the health bit clear on every enabled CPU, even
     * the working BSP. Only in that uniform case, use direct qualification
     * on enabled CPUs. Never override a selective health indication. */
    if(!healthy)for(U i=0;i<total;i++)team.worker[i].eligible=team.worker[i].enabled;
    site=L"Boot CPU disabled or excluded by firmware health flags";
    if(!team.worker[bsp].eligible)return MW_MP_INVALID;
    site=L"Checking the boot processor's vector result";
    if(!mw_cpu_ready())return MW_MP_INVALID;
    /* Synchronous probe before reserving weight memory. Only CPUs with the
     * required vector controls participate in later arithmetic. */
    site=L"Starting firmware processor probe";
    e=mp->all(mp,probe,0,NULL,0,&team,NULL);
    if(e)return e;
    site=atomic_load(&team.bad)==2?L"Restoring processor vector state":L"Missing or duplicate processor identity";
    if(atomic_load(&team.bad))return MW_MP_INVALID;
    team.worker[bsp].usable=1;
    site=L"An enabled processor did not complete the probe";
    for(U i=0;i<total;i++)if(i!=bsp&&team.worker[i].eligible){
        Worker *w=team.worker+i;
        if(!atomic_exchange(&w->done,0))return MW_MP_INVALID;
        if(w->usable)w->rank=team.n++;
    }
    if(team.n>1&&bs->create&&bs->wait&&bs->close&&bs->check){
        void *event=NULL;
        if(!bs->create(0,0,NULL,NULL,&event))team.event=event;
    }
    return 0;
}

/* Split only between rows. Group boundaries preserve whole eight-wide SiLU
 * vectors. Neither socket nor rank affects accumulation order within a row. */
static int MW_ABI compute(void *arg){
    Worker *w=arg;const Job *j=&team.job;
    U unit=j->up?8:1,blocks=j->gate->rows/unit;
    U first=unit*(blocks*w->rank/team.n);
    U count=unit*(blocks*(w->rank+1)/team.n)-first;
    if(!count)return 0;
    if(mw_gguf_matvec_range(j->gate,j->x,j->out,w->scratch,256,first,count))return MW_TEXT_ARITH;
    if(j->up&&(mw_gguf_matvec_range(j->up,j->x,j->other,w->scratch,256,first,count)||
               mw_silu_mul(j->out+first,j->other+first,count)))return MW_TEXT_ARITH;
    w->participated=1;
    return 0;
}
static void execute(Worker *w,unsigned epoch){
    const Job *j=&team.job;
    w->rc=0;
    if(j->hash){
        for(U i=w->rank;i<j->count;i+=team.n){
            const MwStreamHash *h=j->hash+i;
            if(mw_image_sha256(h->data,h->bytes,h->digest)){w->rc=MW_STREAM_INTEGRITY;break;}
        }
    }else if(j->gate)w->rc=mw_scoped(compute,w);
    atomic_store_explicit(&w->done,epoch,memory_order_release);
}
static void MW_EFI once(void *unused){
    (void)unused;
    Worker *w=current();
    if(w&&w->usable)execute(w,atomic_load(&team.epoch));
}
static void MW_EFI loop(void *unused){
    (void)unused;
    Worker *w=current();
    if(!w||!w->usable)return;
    unsigned last=atomic_load(&w->done);
    while(!atomic_load(&team.stop)){
        unsigned next=atomic_load_explicit(&team.epoch,memory_order_acquire);
        if(next==last){__asm__ volatile("pause");continue;}
        execute(w,next);last=next;
    }
}
U mw_workers_begin(void){
    if(team.active)return MW_MP_INVALID;
    team.observed=0;
    for(U i=0;i<team.total;i++)team.worker[i].participated=0;
    if(!team.event)return 0;
    atomic_store(&team.stop,0);
    U e=team.mp->all(team.mp,loop,0,team.event,0,&team,NULL);
    /* PI permits refusal of nonblocking calls after ReadyToBoot. No AP
     * started on refusal. Keep using blocking parallel calls in that case. */
    if(e==MW_MP_UNSUPPORTED)return 0;
    if(!e)team.active=1;
    return e;
}
U mw_workers_end(void){
    if(!team.active)return 0;
    atomic_store(&team.stop,1);
    U index=0,e=team.bs->wait(1,&team.event,&index);
    /* Never unload code or release memory under a live AP. If WaitForEvent
     * fails, recover the fence via CheckEvent or leave the watchdog armed. */
    if(e)while(team.bs->check(team.event))__asm__ volatile("pause");
    team.active=0;
    return e?e:atomic_load(&team.bad)?MW_MP_INVALID:0;
}
U mw_workers_close(void){
    U e=mw_workers_end();
    if(team.event){
        U rc=team.bs->close(team.event);
        if(!e)e=rc;
        team.event=NULL;
    }
    if(team.pages){
        mw_bulk_zero(team.worker,team.pages*4096);
        U rc=team.bs->free_pages((U)team.worker,team.pages);
        if(!e)e=rc;
        team.pages=0;
    }
    mw_bulk_zero(&solo,sizeof solo);
    return e;
}
static int dispatch(Job j){
    /* The epoch publishes the immutable job. Each done publishes private
     * status and output before the BSP may reuse any of the buffers. */
    team.job=j;
    unsigned epoch=atomic_fetch_add(&team.epoch,1)+1;
    execute(team.worker+team.bsp,epoch);
    if(!team.active&&team.n>1){
        U error=team.mp->all(team.mp,once,0,NULL,0,&team,NULL);
        if(error){team.dispatch_error=error;return MW_TEXT_SCOPE;}
    }
    unsigned seen=0;
    int rc=0;
    for(U i=0;i<team.total;i++){
        Worker *w=team.worker+i;
        if(i!=team.bsp&&!w->usable)continue;
        while(atomic_load_explicit(&w->done,memory_order_acquire)!=epoch){
            if(!team.active)return MW_TEXT_SCOPE;
            if(atomic_load(&team.bad)){
                mw_workers_end(); /* other ranges can still hold borrowed pointers */
                return MW_TEXT_SCOPE;
            }
            __asm__ volatile("pause");
        }
        if(w->rc)rc=w->rc;
        seen+=w->participated;
    }
    if(atomic_load(&team.bad))return MW_TEXT_SCOPE;
    if(!rc&&j.gate)team.observed=seen;
    return rc;
}
int MW_ABI mw_workers_group(void *ctx,const struct mw_gguf_matrix *g,const struct mw_gguf_matrix *u,
                            const float *x,float *out,float *other,float *scratch){
    (void)ctx;
    size_t bn,stride;
    if(!g||mw_gguf_range_layout(g,x,out,scratch,256,0,g->rows,&bn,&stride)||
       (u&&(u->rows!=g->rows||g->rows%8||mw_gguf_range_layout(u,x,other,scratch,256,0,u->rows,&bn,&stride))))
        return MW_TEXT_ARITH;
    return dispatch((Job){.gate=g,.up=u,.x=x,.out=out,.other=other});
}
int MW_ABI mw_workers_rows(void *ctx,const struct mw_gguf_matrix *g,const float *x,float *out,float *scratch){
    return mw_workers_group(ctx,g,NULL,x,out,NULL,scratch);
}
int MW_ABI mw_workers_hash(void *ctx,const MwStreamHash *h,U count){
    (void)ctx;
    int rc=dispatch((Job){.hash=h,.count=count});
    if(rc&&!team.dispatch_error)team.dispatch_error=MW_MP_INVALID;
    return rc;
}
