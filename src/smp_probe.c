/* SPDX-License-Identifier: Apache-2.0
 * One synthetic BSP+AP row job. No firmware call or memory reclamation after
 * EBS. An uncertain AP is externally disposed with ALL storage retained.
 */
#include "smp_probe.h"
#include "bulk_memory.h"
#include "local_idle.h"
typedef uint64_t U;typedef uint8_t B;
extern const B mw_smp_trampoline[],mw_smp_trampoline_end[];
extern void MW_EBS_ABI mw_smp_park(volatile uint32_t*) MW_EBS_NORETURN;
typedef struct {uint32_t a;uint16_t b,c;B d[8];} Guid;
static const Guid mp_guid={0x3fdda605,0xa76e,0x4f46,{0xad,0x29,0x12,0xf4,0x53,0x1b,0x3d,0x08}};
static const Guid image_guid={0x5b1b31a1,0x9562,0x11d2,{0x8e,0x3f,0,0xa0,0xc9,0x69,0x72,0x3b}};
typedef U (MW_MP_EFI *EfiFn)();
#define CALL(bs,off,...) (((EfiFn)*(void**)((B*)(bs)+(off)))(__VA_ARGS__))
static U msr(unsigned n){uint32_t a,d;__asm__ volatile("rdmsr":"=a"(a),"=d"(d):"c"(n));return ((U)d<<32)|a;}
static void cpuid(unsigned n,uint32_t *a,uint32_t *b,uint32_t *c,uint32_t *d){__asm__ volatile("cpuid":"=a"(*a),"=b"(*b),"=c"(*c),"=d"(*d):"a"(n),"c"(0));}
static int isa(void){
    uint32_t a,b,c,d;cpuid(0,&a,&b,&c,&d);if(a<13)return -1;
    cpuid(1,&a,&b,&c,&d);if(!(d&(1u<<9))||(c&((1u<<12)|(1u<<26)|(1u<<28)|(1u<<29)))!=((1u<<12)|(1u<<26)|(1u<<28)|(1u<<29)))return -1;
    cpuid(7,&a,&b,&c,&d);if(!(b&(1u<<5)))return -1;
    cpuid(13,&a,&b,&c,&d);return (a&7)==7?0:-1;
}
static U apic_base(void){U a=msr(0x1b);if(!(a&2048)||(a&1024))return 0;U base=a&UINT64_C(0x000ffffffffff000);return base&&base<=0xfffff000?base:0;}
static uint32_t ar(U base,unsigned off){return *(const volatile uint32_t*)(uintptr_t)(base+off);}
static void aw(U base,unsigned off,uint32_t v){*(volatile uint32_t*)(uintptr_t)(base+off)=v;__asm__ volatile("mfence":::"memory");}
static unsigned phase(MwSmpPayload *p){return __atomic_load_n(&p->phase,__ATOMIC_ACQUIRE);}
static void put_phase(MwSmpPayload *p,unsigned value){__atomic_store_n(&p->phase,value,__ATOMIC_RELEASE);}
static int range(const MwNvmeCpu *c,U at,U n,unsigned type){
    if(!n||n>UINT64_MAX-at)return -1;
    while(n){U part=n>(1u<<20)?1u<<20:n;if(mw_nvme_identity_range(c,mw_nvme_table_read,(void*)c,at,part,type))return -1;at+=part;n-=part;}return 0;
}
static int executable(const MwNvmeCpu *c,U at){MwNvmeMapping m;return mw_nvme_mapping(c,mw_nvme_table_read,(void*)c,at,&m)||m.physical!=at||m.effective_type!=6||(m.leaf_entry>>63)?-1:0;}
static void idt(MwSmpPayload *p){
    U handler=(U)(uintptr_t)mw_smp_halt;
    for(unsigned i=0;i<256;i++){
        B *d=p->idt+i*16;mw_bulk_fill(d,0,16);
        d[0]=(B)handler;d[1]=(B)(handler>>8);d[2]=24;d[5]=0x8e;
        d[6]=(B)(handler>>16);d[7]=(B)(handler>>24);
        for(unsigned j=0;j<4;j++)d[8+j]=(B)(handler>>(32+j*8));
    }
    p->idtr[0]=255;p->idtr[1]=15;U base=(U)(uintptr_t)p->idt;mw_bulk_copy(p->idtr+2,&base,8);
}
U MW_EBS_ABI mw_smp_prepare(void *image,void *bs,MwSmpPayload *p){
    if(!image||!bs||!p||isa())return MW_MP_UNSUPPORTED;
    p->apic_base=apic_base();if(!p->apic_base)return MW_MP_UNSUPPORTED;
    MwMpServices *mp=0;U e=CALL(bs,320,&mp_guid,(void*)0,&mp);if(e)return e;
    unsigned helpers=1;
    MwMpPair pairs[MW_MAX_HELPERS];
    e=mw_mp_team(mp,ar(p->apic_base,0x20)>>24,pairs);if(e)return e;
    helpers=(unsigned)pairs[0].processors-1;
    for(unsigned i=0;i<helpers;i++)p[i].pair=pairs[i];
    void *loaded=0;e=CALL(bs,152,image,&image_guid,&loaded);if(e)return e;if(!loaded)return MW_MP_UNSUPPORTED;
    p->image_base=*(U*)((B*)loaded+64);p->image_bytes=*(U*)((B*)loaded+72);
    if(!p->image_base||!p->image_bytes||p->image_bytes>0x1000000||p->image_base>((U)MW_SMP_GIB<<30)-p->image_bytes||
       (U)(uintptr_t)p>UINT64_C(0x100000000)-helpers*sizeof *p||((U)(uintptr_t)p->tables&4095)||
       (U)(uintptr_t)mw_smp_ap_main<p->image_base||(U)(uintptr_t)mw_smp_ap_main-p->image_base>=p->image_bytes)return MW_MP_UNSUPPORTED;
    U bytes=(U)(mw_smp_trampoline_end-mw_smp_trampoline);if(bytes<74||bytes>4096||*(const U*)(mw_smp_trampoline+8)!=UINT64_C(0x315041574d))return MW_MP_UNSUPPORTED;
    /* A private vector page per AP also keeps its real-mode GDT live. */
    U first=0x9ffff;e=CALL(bs,40,1,1,(U)helpers,&first);if(e)return e;
    MwSmpPayload *team=p;
    team->low_page=first;
    if(!first||(first&4095)||first>0xa0000-helpers*4096)return MW_MP_UNSUPPORTED;
    for(unsigned i=0;i<helpers;i++){
        p=team+i;
        U at=first+(U)i*4096;
        p->low_page=at;p->image_base=team->image_base;p->image_bytes=team->image_bytes;
        p->apic_base=team->apic_base;
        if(mw_nvme_cpu_snapshot(&p->bsp_cpu)||!mw_smp_bootstrap_cpu(&p->bsp_cpu)||
           mw_smp_identity_tables(p->tables,(U)(uintptr_t)p->tables,p->apic_base))return MW_MP_UNSUPPORTED;
        if((p->bsp_cpu.pat&255)!=6||((p->bsp_cpu.pat>>24)&255)!=0)return MW_MP_UNSUPPORTED;
        idt(p);mw_bulk_fill((void*)(uintptr_t)at,0,4096);mw_bulk_copy((void*)(uintptr_t)at,mw_smp_trampoline,bytes);
        uint32_t boot[8]={(uint32_t)(uintptr_t)p->tables,(uint32_t)p->bsp_cpu.cr4,(uint32_t)(p->bsp_cpu.efer&0x900),
            (uint32_t)p->bsp_cpu.pat,(uint32_t)(p->bsp_cpu.pat>>32),(uint32_t)(uintptr_t)p,
            (uint32_t)(uintptr_t)(p->stack+sizeof p->stack),(uint32_t)(uintptr_t)mw_smp_ap_main};
        mw_bulk_copy((B*)(uintptr_t)at+16,boot,sizeof boot);mw_bulk_copy((B*)(uintptr_t)at+64,p->idtr,10);
        U entry=(U)(uintptr_t)mw_smp_ap_main;
        mw_bulk_copy((B*)(uintptr_t)at+80,&entry,8);
    }
    e=mw_nvme_pm_clock_admit(bs,&team->clock);if(e)return e;
    for(unsigned i=1;i<helpers;i++)team[i].clock=team->clock;
    return 0;
}
typedef struct { MwPure fn; void *arg; } ApCall;
static int64_t MW_ABI ap_work(void *v){ApCall *a=v;return a->fn(a->arg);}
static int MW_ABI ap_scope(void *ctx,MwPure fn,void *arg){
    MwSmpPayload *p=ctx;ApCall call={fn,arg};
    return mw_smp_vector(ap_work,&call,&p->ap_vector)?MW_TEXT_ARITH:0;
}
static int same_memory(const MwNvmeCpu *a,const MwNvmeCpu *b){
    if(a->maxphy!=b->maxphy||a->flags!=b->flags||a->pat!=b->pat||a->mtrr_cap!=b->mtrr_cap||a->mtrr_default!=b->mtrr_default||a->fixed_count!=b->fixed_count)return 0;
    const B *x=(const B*)a->variable,*y=(const B*)b->variable;
    for(unsigned i=0;i<sizeof a->variable+sizeof a->fixed;i++)if(x[i]!=y[i])return 0;
    return 1;
}
void MW_EBS_ABI mw_smp_ap_main(MwSmpPayload *p){
    if(!p)mw_smp_halt();
    /* Own IDT before any C arithmetic; no handler returns or uses firmware. */
    __asm__ volatile("lidt %0"::"m"(*(const B(*)[10])p->idtr):"memory");
    if(isa()||apic_base()!=p->apic_base||mw_nvme_cpu_snapshot(&p->ap_cpu)||
       !mw_smp_bootstrap_cpu(&p->ap_cpu)||p->ap_cpu.cr4!=p->bsp_cpu.cr4||
       !same_memory(&p->bsp_cpu,&p->ap_cpu)||p->ap_cpu.cr3!=(U)(uintptr_t)p->tables){p->error=1;put_phase(p,6);mw_smp_halt();}
    p->ap_id=ar(p->apic_base,0x20)>>24;
    if(p->ap_id!=p->pair.ap_id||(msr(0x1b)&256)||((ar(p->apic_base,0x30)>>16)&255)<5){p->error=2;put_phase(p,6);mw_smp_halt();}
    /* AP-owned local sources only. Phase 3 enables its wake timer below. */
    const unsigned lvt[]={0x320,0x330,0x340,0x350,0x360,0x370};
    for(unsigned i=0;i<6;i++){aw(p->apic_base,lvt[i],ar(p->apic_base,lvt[i])|0x10000);p->ap_apic_writes++;}
    uint64_t seen=0;
    mw_idle_setup((MwGate*)p->idt,p->apic_base);
    put_phase(p,MW_IDLE);
    for(;;){
        /* A late wake can delay the first dispatch by one timer period.
         * The BSP still waits for the normal job or park acknowledgement. */
        if(__atomic_load_n(&p->editor_wait,__ATOMIC_ACQUIRE)){
            mw_idle_wait(p->apic_base);
            continue;
        }
        int rc=mw_lane_poll(&p->lane,&seen,p->ap_scratch,ap_scope,p);
        if(rc<0)mw_smp_halt();
        if(rc)break;
        __asm__ volatile("pause");
    }
    mw_smp_park(&p->phase); /* assembly publishes park-entry then never touches job data */
}
static uint32_t pm(void){uint32_t n;__asm__ volatile("inl %1,%0":"=a"(n):"Nd"((uint16_t)MW_NVM_PM_PORT):"memory");return n&MW_NVM_PM_MASK;}
static int wait_idle(U apic){uint32_t start=pm();while(ar(apic,0x300)&4096){if(((pm()-start)&MW_NVM_PM_MASK)>MW_NVM_PM_HZ/10)return -1;__asm__ volatile("pause");}return 0;}
static int send(MwSmpPayload *p,uint32_t low){
    if(wait_idle(p->apic_base))return -1;
    aw(p->apic_base,0x310,p->pair.ap_id<<24);aw(p->apic_base,0x300,low);p->bsp_ipi_writes++;return wait_idle(p->apic_base);
}
static void delay(unsigned ticks){uint32_t start=pm();while(((pm()-start)&MW_NVM_PM_MASK)<ticks)__asm__ volatile("pause");}
static int await(MwSmpPayload *p,unsigned wanted){
    /* Most joins need only a cache-line load. Never do port I/O in a scope. */
    if(phase(p)==wanted)return 0;
    uint32_t start=pm();unsigned polls=0;
    while(phase(p)!=wanted){
        if(phase(p)==MW_FAULT||p->ap_vector.bad||*(volatile uint32_t*)(uintptr_t)(p->low_page+56))return -1;
        if(!(++polls&63)&&((pm()-start)&MW_NVM_PM_MASK)>MW_NVM_PM_HZ)return -1;
        __asm__ volatile("pause");
    }return 0;
}
static void report(const char *s,const U *v,unsigned n){if(mw_ebs_report(s,v,n))mw_ebs_stop(0,0x701);}
static void cpu_report(unsigned which,const MwNvmeCpu *c){
    U control[6]={which,c->cr0,c->cr3,c->cr4,c->efer,c->flags};report("MW-SMP-CPU ",control,6);
    U memory[6]={which,c->pat,c->mtrr_cap,c->mtrr_default,c->maxphy,c->fixed_count};report("MW-SMP-MEMORY ",memory,6);
    for(unsigned i=0;i<(c->mtrr_cap&255);i++){U v[4]={which,i,c->variable[i].base,c->variable[i].mask};report("MW-SMP-MTRR ",v,4);}
    for(unsigned i=0;i<c->fixed_count;i++){U v[3]={which,i,c->fixed[i]};report("MW-SMP-FIXED ",v,3);}
}
static void vector_report(unsigned which,const MwSmpVector *v){
    U controls[6]={which,v->cr4_before,v->cr4_after,v->xcr_before,v->xcr_after,v->bad};report("MW-SMP-VECTOR ",controls,6);
    U flags[6]={which,v->flags_before,v->flags_after,(U)v->result,1024,0};report("MW-SMP-VECTOR-FLAGS ",flags,6);
    if(mw_ebs_write("MW-SMP-FX\n",10)||mw_ebs_write(v->before_fx,512)||mw_ebs_write(v->after_fx,512))mw_ebs_stop(0,0x70e);
}
int MW_EBS_ABI mw_smp_wait(MwSmpPayload *p,unsigned state){return await(p,state);}
void MW_EBS_ABI mw_smp_start(MwSmpPayload *p,const void *work,U bytes){
    MwNvmeCpu final_cpu;
    if(mw_nvme_cpu_snapshot(&final_cpu)||!mw_smp_bootstrap_cpu(&final_cpu)||
       final_cpu.cr4!=p->bsp_cpu.cr4||final_cpu.pat!=p->bsp_cpu.pat||
       apic_base()!=p->apic_base||!(msr(0x1b)&256))mw_ebs_fail(0x702);
    p->bsp_cpu=final_cpu;
    MwNvmeCpu private_cpu=p->bsp_cpu;private_cpu.cr3=(U)(uintptr_t)p->tables;private_cpu.flags&=~4u;
    if(range(&p->bsp_cpu,p->apic_base,4096,0)||range(&private_cpu,p->apic_base,4096,0)||
       range(&p->bsp_cpu,(U)(uintptr_t)p,sizeof *p,6)||range(&private_cpu,(U)(uintptr_t)p,sizeof *p,6)||
       range(&private_cpu,p->low_page,4096,6)||range(&private_cpu,p->image_base,p->image_bytes,6)||
       executable(&private_cpu,p->low_page)||executable(&private_cpu,(U)(uintptr_t)mw_smp_ap_main)||executable(&private_cpu,(U)(uintptr_t)mw_smp_halt))mw_ebs_fail(0x703);
    uint32_t now;if(mw_nvme_pm_clock_recheck(&p->clock,&now))mw_ebs_fail(0x704);
    U address=(U)(uintptr_t)work;
    if(!address||address>=UINT64_C(0x100000000)||bytes>UINT64_C(0x100000000)-address||
       range(&private_cpu,address,bytes,6))mw_ebs_fail(0x710);
    p->lane.phase=&p->phase;p->lane.base=address;p->lane.bytes=bytes;
    U who[6]={p->pair.bsp_handle,p->pair.ap_handle,p->pair.bsp_id,p->pair.ap_id,p->apic_base,p->low_page};report("MW-SMP-IDENTITY ",who,6);
    U storage[6]={(U)(uintptr_t)p,sizeof *p,(U)(uintptr_t)p->tables,(U)(uintptr_t)p->stack,p->image_base,p->image_bytes};report("MW-SMP-STORAGE ",storage,6);
    cpu_report(0,&p->bsp_cpu);
    __asm__ volatile("mfence":::"memory");
    if(send(p,0x4500))mw_ebs_fail(0x706);
    delay(MW_NVM_PM_HZ/100); /* INIT10ms */
    if(send(p,0x4600|(unsigned)(p->low_page>>12)))mw_ebs_fail(0x707);
    delay(MW_NVM_PM_HZ/5000); /* SIPI200us */
    if(!phase(p)&&send(p,0x4600|(unsigned)(p->low_page>>12)))mw_ebs_fail(0x708);
    if(await(p,1))mw_ebs_fail(0x709);
    U cpu[6]={p->ap_id,p->ap_cpu.cr0,p->ap_cpu.cr3,p->ap_cpu.cr4,p->ap_cpu.efer,p->ap_apic_writes};report("MW-SMP-AP ",cpu,6);
    cpu_report(1,&p->ap_cpu);
}
void MW_EBS_ABI mw_smp_result(MwSmpPayload *p){
    U worker[3]={p->pair.ap_handle,p->ap_id,p->low_page};
    report("MW-ROW-WORKER ",worker,3);
    U drain[6]={phase(p),p->error,p->bsp_ipi_writes,p->ap_vector.bad,p->lane.issued,p->lane.completed};
    report("MW-ROW-PARK ",drain,6);
    /* /quit at the first prompt: there is no last vector call to report. */
    if(!p->lane.issued)return;
    vector_report(2,&p->ap_vector);
}
