/* SPDX-License-Identifier: Apache-2.0
 * Concurrent fake PI MP Services. Count successful kernel rows by actual
 * calling thread, independently of the console counters. */
#include <assert.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "efi_mp.h"
#include "image_sha256.h"
#include "worker_case.h"

enum { MAX=65, NONE=MAX };
static _Thread_local unsigned handle;
static unsigned total,bsp,disabled=NONE,unhealthy=NONE,unsupported=NONE,broken=NONE;
static unsigned bad_who=NONE,starts,joined,live,blocking,wait_error,allocated,event_open;
static U start_error;
static int mapped,wrong_flags,missing=NONE,no_health;
static unsigned failed_check=NONE;
U mw_test_id(void){return mapped?1000+handle*3:UINT64_MAX;}
static pthread_t threads[MAX];
static void (MW_EFI *procedure)(void *);
static unsigned rows[MAX];
static float *private_scratch[MAX];
static unsigned enabled(void){return total-(disabled<total);}
int mw_test_cpu(void){return handle!=unsupported;}
void mw_test_snapshot(U *cr4,U *flags,uint32_t *mx){*cr4=512;*flags=0x202;*mx=0x1f80;}
int MW_ABI mw_vector_call(MwPure fn,void *arg){int rc=fn(arg);return handle==failed_check?1:rc;}
int __real_mw_gguf_matvec_range(const struct mw_gguf_matrix *,const float *,float *,float *,size_t,size_t,size_t);
int __wrap_mw_gguf_matvec_range(const struct mw_gguf_matrix *m,const float *x,float *out,float *s,size_t cap,size_t first,size_t n){
    assert(handle<total&&n);
    if(handle==broken)return -2;
    if(private_scratch[handle])assert(private_scratch[handle]==s);
    private_scratch[handle]=s;
    int e=__real_mw_gguf_matvec_range(m,x,out,s,cap,first,n);
    if(!e)rows[handle]+=n;
    return e;
}
static U MW_EFI number(MwMpServices *mp,uintptr_t *all,uintptr_t *on){
    assert(mp&&handle==bsp);*all=total;*on=enabled();return 0;
}
static U MW_EFI info(MwMpServices *mp,uintptr_t i,MwMpInfo *p){
    assert(mp&&i<total&&handle==bsp);
    p->id=1000+i*3;
    p->status=(i==bsp)|(i!=disabled?2:0)|(i!=unhealthy?4:0);
    if(wrong_flags&&i==bsp)p->status^=1;
    if(no_health)p->status&=~4u;
    return 0;
}
static U MW_EFI who(MwMpServices *mp,uintptr_t *id){
    assert(mp);*id=handle;return handle==bad_who?MW_MP_INVALID:0;
}
static void *ap(void *arg){
    handle=(uintptr_t)arg;if(handle!=(unsigned)missing)procedure(NULL);return NULL;
}
static void join(void){
    assert(live&&handle==bsp);
    for(unsigned i=0;i<total;i++)if(i!=bsp&&i!=disabled)assert(!pthread_join(threads[i],NULL));
    live=0;joined++;
}
static U MW_EFI all(MwMpServices *mp,void (MW_EFI *fn)(void*),uint8_t single,void *event,
                    uintptr_t timeout,void *arg,uintptr_t **failed){
    assert(mp&&fn&&!single&&!timeout&&arg&&!failed&&!live&&handle==bsp);
    if(start_error)return start_error;
    if(event&&blocking)return MW_MP_UNSUPPORTED;
    starts++;live=1;procedure=fn;
    for(unsigned i=0;i<total;i++)if(i!=bsp&&i!=disabled)
        assert(!pthread_create(threads+i,NULL,ap,(void*)(uintptr_t)i));
    if(!event)join();
    return 0;
}
static MwMpServices mp={.number=number,.info=info,.all=all,.who=who};
static U MW_EFI protocol(const MwEfiGuid *id,void *reg,void **out){
    assert(id->a==0x3fdda605&&!reg);*out=&mp;return 0;
}
static U MW_EFI pages(uint32_t type,uint32_t memory,U n,U *at){
    assert(!type&&memory==2&&!allocated);*at=(U)aligned_alloc(4096,n*4096);assert(*at);
    allocated=n;return 0;
}
static U MW_EFI release(U at,U n){
    assert(!live&&n==allocated);
    for(U i=0;i<n*4096;i++)assert(!((uint8_t*)at)[i]);
    free((void*)at);allocated=0;return 0;
}
static U MW_EFI create(uint32_t type,U tpl,void *cb,void *ctx,void **event){
    assert(!type&&!tpl&&!cb&&!ctx&&!event_open);event_open=1;*event=&event_open;return 0;
}
static U MW_EFI wait(U n,void **events,U *index){
    assert(n==1&&*events==&event_open&&event_open);*index=0;
    if(wait_error)return MW_MP_INVALID;
    join();return 0;
}
static U MW_EFI check(void *event){assert(event==&event_open&&wait_error);join();return 0;}
static U MW_EFI close_event(void *event){
    assert(event==&event_open&&event_open&&!live);event_open=0;return 0;
}
static Services services={.pages=pages,.free_pages=release,.protocol=protocol,
                          .create=create,.wait=wait,.check=check,.close=close_event};
static void finish(void){
    assert(!mw_workers_close()&&!live&&!event_open&&!allocated&&starts==joined);
}
static void open_team(unsigned n,unsigned boot){
    total=n;handle=bsp=boot;
    memset(rows,0,sizeof rows);memset(private_scratch,0,sizeof private_scratch);
    assert(!mw_workers_open(&services)&&mw_workers_enabled()==enabled());
}
static void run(unsigned n,unsigned boot,unsigned usable){
    open_team(n,boot);
    unsigned before=starts;
    assert(!mw_workers_begin()&&!mw_workers_observed());
    assert(mw_workers_async()==(!blocking&&usable>1)&&!mw_workers_error());
    uint8_t digest[21][32],reference[32];
    MwStreamHash h[21];
    for(unsigned i=0;i<21;i++)h[i]=(MwStreamHash){packed+i,i+7,digest[i]};
    assert(!mw_workers_hash(NULL,h,21)&&!mw_workers_observed());
    for(unsigned i=0;i<21;i++){
        assert(!mw_image_sha256(h[i].data,h[i].bytes,reference)&&!memcmp(reference,digest[i],32));
    }
    assert(!numeric_case(8,272,0)&&!numeric_case(12,144,1)&&!numeric_case(13,176,0)&&!numeric_case(14,210,0));
    assert(!mw_workers_end()&&mw_workers_observed()==usable&&!live);
    unsigned count=0,sum=0;
    for(unsigned i=0;i<total;i++){
        assert(!!rows[i]==(i!=disabled&&i!=unhealthy&&i!=unsupported&&i!=failed_check));
        if(rows[i]){
            count++;sum+=rows[i];
            for(unsigned k=0;k<i;k++)assert(private_scratch[i]!=private_scratch[k]);
        }
    }
    assert(count==usable&&sum==ROWS*3+512*2&&rows[boot]);
    assert(starts-before==(usable==1?0:blocking?5:1));
    assert(!mw_workers_begin()&&!mw_workers_observed()&&!mw_workers_end());
    finish();
    printf("MP %u/%u BSP %u, %s, %u verified rows, Q4/Q5/Q6/Q8 match serial\n",
           count,enabled(),boot,blocking?"blocking":"reusable",sum);
}
int main(void){
    run(1,0,1);run(3,2,3);run(7,3,7);run(56,37,56);
    mapped=1;bad_who=22;run(56,37,56);bad_who=NONE;
    wrong_flags=1;assert(mw_workers_open(&services)==MW_MP_INVALID&&mw_workers_stage());finish();wrong_flags=0;
    missing=42;assert(mw_workers_open(&services)==MW_MP_INVALID&&mw_workers_stage());finish();missing=NONE;
    no_health=1;run(56,0,56);
    disabled=2;failed_check=4;run(9,7,7);
    failed_check=bsp;assert(mw_workers_open(&services)==MW_MP_INVALID);finish();
    no_health=0;failed_check=NONE;unhealthy=bsp;
    assert(mw_workers_open(&services)==MW_MP_INVALID);finish();
    disabled=2;unhealthy=3;unsupported=4;run(9,7,6);
    disabled=unhealthy=unsupported=NONE;
    blocking=1;run(56,48,56);run(65,0,65);
    open_team(5,1);
    assert(!mw_workers_begin());
    start_error=MW_MP_INVALID;
    assert(numeric_case(12,144,0)&&mw_workers_error()==start_error);start_error=0;finish();
    blocking=0;mapped=0;
    open_team(5,1);
    start_error=MW_MP_INVALID;
    assert(mw_workers_begin()==start_error);start_error=0;finish();
    open_team(5,1);
    broken=4;assert(!mw_workers_begin()&&numeric_case(12,144,0));
    wait_error=1;assert(mw_workers_end()==MW_MP_INVALID&&!live);
    finish();wait_error=0;broken=NONE;
    open_team(5,1);
    bad_who=4;
    assert(!mw_workers_begin()&&numeric_case(12,144,0));
    finish();
    puts("MP startup, worker, identity and join faults drained");
}
