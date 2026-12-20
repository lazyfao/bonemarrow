/* SPDX-License-Identifier: Apache-2.0 */
#include "text_cycle_probe.h"
_Static_assert(sizeof(float)==4 && sizeof(uint32_t)==4,"binary32 consumer");
static int finite32(float x){ union {float f;uint32_t u;} v={.f=x};return (v.u&0x7f800000u)!=0x7f800000u; }
/* Selection runs after the arithmetic scope has restored firmware's FP
 * controls. Integer IEEE-binary32 ordering avoids DAZ/FTZ changing subnormal
 * comparisons or requiring a second FP-environment owner. Signed zeros tie. */
static uint32_t ordered(float x){union {float f;uint32_t u;} v={.f=x};uint32_t u=v.u;
    if(!(u&0x7fffffffu))u=0;
    return (u&0x80000000u)?~u:(u^0x80000000u);
}
int MW_ABI mw_cycle_choose(const float *x,uint32_t v,uint32_t n,
                           const uint32_t *eog,uint32_t ne,MwCycleChoice *out)
{
    if(!x||!out||!v||!n||n>v||ne>32||(ne&&!eog))return MW_TEXT_REFUSED;
    for(uint32_t i=0;i<ne;i++)if(eog[i]>=n)return MW_TEXT_REFUSED;
    for(uint32_t i=0;i<v;i++)if(!finite32(x[i]))return MW_TEXT_ARITH;
    uint32_t best=0;
    for(uint32_t i=1;i<n;i++)if(ordered(x[i])>ordered(x[best]))best=i;
    MwCycleChoice c={best,0};
    for(uint32_t i=0;i<ne;i++)if(best==eog[i])c.eog=1;
    *out=c;return 0;
}
static int nonzero(const void *p,uint64_t n)
{
    const uint8_t *b=p;
    for(uint64_t i=0;i<n;i++)if(b[i])return 1;
    return 0;
}
int MW_ABI mw_cycle_clear_checked(MwText *t,MwTextCleared *out){
    if(!t||!out||!t->ready||t->failed)return MW_TEXT_REFUSED;
    uintptr_t a=(uintptr_t)t->rec,b=(uintptr_t)t->conv,c=(uintptr_t)t->kv;
    if(!a||b<=a||c<=b||t->state_bytes<=c-a)return MW_TEXT_REFUSED;
    uint32_t before=t->pos;
    uint32_t populated=(uint32_t)nonzero(t->rec,b-a)|((uint32_t)nonzero(t->conv,c-b)<<1)|
        ((uint32_t)nonzero(t->kv,t->state_bytes-(c-a))<<2);
    if(populated!=7)return MW_TEXT_ARITH;
    int rc;if((rc=mw_text_clear(t)))return rc;
    if(t->pos||t->failed||nonzero(t->rec,t->state_bytes))return MW_TEXT_ARITH;
    *out=(MwTextCleared){before,populated,t->state_bytes};return 0;
}
static int observe_step(MwText *t,const MwCycleSink *s,MwCycleResult *r,
                         uint32_t kind,uint32_t token,
                         const float **last,const uint32_t **routes)
{
    uint32_t position=t->pos;
    int rc=mw_text_step(t,token,last,routes);
    if(rc)return rc;
    if(t->pos!=position+1||t->failed)return MW_TEXT_ARITH;
    MwCycleStep x={r->records,kind,token,position,*last,*routes};
    if(s->step(s->ctx,&x))return MW_TEXT_READ;
    r->records++;return 0;
}
int MW_ABI mw_cycle_run(MwText *t,const MwCyclePlan *p,const MwCycleSink *s,MwCycleResult *out)
{
    if(!t||!t->ready||t->failed||t->pos||!p||!s||!out||!s->step||!s->choice||!s->cleared||
       !p->prompt||!p->prompt_count||!p->generated_limit||p->generated_limit>32||
       !p->eligible_prefix||p->eligible_prefix>t->m->vocab||p->eog_count>32||
       (p->eog_count&&!p->eog)||(uint64_t)p->prompt_count+p->generated_limit>t->context)
        return MW_TEXT_REFUSED;
    for(uint32_t i=0;i<p->prompt_count;i++)if(p->prompt[i]>=t->m->vocab)return MW_TEXT_REFUSED;
    for(uint32_t i=0;i<p->eog_count;i++)if(p->eog[i]>=p->eligible_prefix)return MW_TEXT_REFUSED;
    /* The owner carves these three families into one bounded workspace prefix.
     * Observe its published pointers rather than repeat the geometry formula. */
    uintptr_t a=(uintptr_t)t->rec,b=(uintptr_t)t->conv,c=(uintptr_t)t->kv;
    if(!a||b<=a||c<=b||t->state_bytes<=c-a)return MW_TEXT_REFUSED;
    MwCycleResult r={0,0,0,0};const float *last=0;const uint32_t *routes=0;int rc;
    for(uint32_t i=0;i<p->prompt_count;i++)
        if((rc=observe_step(t,s,&r,MW_CYCLE_PROMPT,p->prompt[i],&last,&routes)))return rc;
    for(uint32_t i=0;i<p->generated_limit;i++){
        MwCycleChoice choice;
        if((rc=mw_cycle_choose(last,t->m->vocab,p->eligible_prefix,p->eog,p->eog_count,&choice)))return rc;
        if(s->choice(s->ctx,i,&choice))return MW_TEXT_READ;
        if(choice.eog){r.stopped_eog=1;break;}
        if((rc=observe_step(t,s,&r,MW_CYCLE_GENERATED,choice.token,&last,&routes)))return rc;
        r.emitted++;
    }
    MwTextCleared clear;if((rc=mw_cycle_clear_checked(t,&clear)))return rc;
    if(s->cleared(s->ctx,clear.position,clear.populated,clear.bytes))return MW_TEXT_READ;
    r.clears=1;
    if((rc=observe_step(t,s,&r,MW_CYCLE_REPLAY,p->prompt[0],&last,&routes)))return rc;
    *out=r;return 0;
}
