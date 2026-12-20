/* SPDX-License-Identifier: Apache-2.0. Single producer; one outstanding tile, bounded team. */
#include "smp_lane.h"
#ifdef MW_STREAM_PARALLEL_HASH
#include "image_sha256.h"
#endif
#include "dense_math.h"
typedef struct {
    const struct mw_gguf_matrix *m; const float *x; float *out,*scratch; size_t first,count;
    const struct mw_gguf_matrix *up; float *eu;
} Part;
static int MW_ABI rows(void *arg){
    const Part *a=arg;
    int rc=mw_gguf_matvec_range(a->m,a->x,a->out,a->scratch,256,a->first,a->count);
    if(!rc && a->eu){
        rc=mw_gguf_matvec_range(a->up,a->x,a->eu,a->scratch,256,a->first,a->count);
        if(!rc)rc=mw_silu_mul(a->out+a->first,a->eu+a->first,a->count);
    }
    return rc;
}
static unsigned phase(const MwLane *l){return __atomic_load_n(l->phase,__ATOMIC_ACQUIRE);}
static void publish(MwLane *l,unsigned state){__atomic_store_n(l->phase,state,__ATOMIC_RELEASE);}
static int inside(const MwLane *l,const void *ptr,uint64_t n){
    uintptr_t at=(uintptr_t)ptr;
    return l->base && l->bytes<=UINTPTR_MAX-l->base && at>=l->base && n &&
           n<=l->bytes && at-l->base<=l->bytes-n;
}
#ifdef MW_STREAM8
static int within(uintptr_t base,uint64_t bytes,const struct mw_gguf_matrix *m){
    uintptr_t at=(uintptr_t)m->data;
    return base && bytes<=UINTPTR_MAX-base && m->bytes<=bytes && at>=base && at-base<=bytes-m->bytes;
}
static int cached(const MwLane *l,const struct mw_gguf_matrix *m){
    for(unsigned i=0;i<MW_LANE_PARTS;i++)if(within(l->part[i].at,l->part[i].bytes,m))return 1;
    return 0;
}
/* The fixed arena or exactly one cache allocation. */
static int packed(const MwLane *l,const struct mw_gguf_matrix *m){
    if(!m->bytes || m->bytes>MW_TEXT_PACKED_MAX)return 0;
    return within(l->model,l->model_bytes,m)||cached(l,m);
}
#else
static int packed(const MwLane *l,const struct mw_gguf_matrix *m){
    uintptr_t at=(uintptr_t)m->data;
    return l->model && m->bytes && m->bytes<=MW_TEXT_PACKED_MAX && l->model_bytes<=UINTPTR_MAX-l->model &&
           m->bytes<=l->model_bytes && at>=l->model && at-l->model<=l->model_bytes-m->bytes;
}
#endif
/* Called only for byte windows already checked by inside(). */
static int overlaps(const void *a,size_t n,const void *b,size_t k){
    return (uintptr_t)a<(uintptr_t)b+k && (uintptr_t)b<(uintptr_t)a+n;
}
static int dispatch(void *context,const struct mw_gguf_matrix *m,
                    const float *x,float *out,float *scratch,const struct mw_gguf_matrix *up,float *eu){
    MwLane *l=context;
    if(!l||!l->phase||!l->scope)return MW_TEXT_SCOPE;
    unsigned cpus=1;
    for(MwLane *w=l;w;w=w->next){
        if(++cpus>8||!w->phase||phase(w)!=MW_IDLE||w->issued!=l->issued||w->issued!=w->completed)
            mw_lane_quarantine();
    }
    if(cpus!=2&&cpus!=4&&cpus!=8)return MW_TEXT_SCOPE;
    if(!m||!m->type||m->rows<256||l->issued==UINT64_MAX||
       m->columns>16384||m->rows>UINT64_MAX/4||
       !inside(l,x,m->columns*4)||!inside(l,out,m->rows*4)||!inside(l,scratch,1024))return MW_TEXT_ARITH;
    if(cpus!=8)return MW_TEXT_SCOPE;
    for(MwLane *w=l;w;w=w->next){
        if(w->base!=l->base||w->bytes!=l->bytes||w->model!=l->model||w->model_bytes!=l->model_bytes)
            return MW_TEXT_SCOPE;
#ifdef MW_STREAM8
        for(unsigned k=0;k<MW_LANE_PARTS;k++)
            if(w->part[k].at!=l->part[k].at||w->part[k].bytes!=l->part[k].bytes)return MW_TEXT_SCOPE;
#endif
    }
    if(!packed(l,m))return MW_TEXT_ARITH;
    if(up){
        size_t bn,stride,y=m->rows*4,z=m->columns*4;
        if(mw_row_integer!=1||mw_row_group!=1)return MW_TEXT_SCOPE;
        if(!up->type || up->rows!=m->rows || up->columns!=m->columns || m->rows%64 ||
           !packed(l,up) || !inside(l,eu,y) || overlaps(eu,y,out,y) ||
           overlaps(x,z,out,y) || overlaps(x,z,eu,y) || overlaps(scratch,1024,x,z) ||
           overlaps(scratch,1024,out,y) || overlaps(scratch,1024,eu,y) ||
           mw_gguf_range_layout(up,x,eu,scratch,256,0,0,&bn,&stride))return MW_TEXT_ARITH;
    }
    /* Check canonical full descriptor before exposing any work to the AP. */
    Part a={.m=m,.x=x,.out=out,.scratch=scratch};
    a.up=up;a.eu=eu;
    int e;
    if(mw_row_integer){
        size_t bn,stride;
        if(mw_row_integer!=1||!mw_lane_control_ready(l->ctx))return MW_TEXT_SCOPE;
        e=mw_gguf_range_layout(m,x,out,scratch,256,0,0,&bn,&stride)?MW_TEXT_ARITH:0;
    }else
    e=l->scope(l->ctx,rows,&a);
    if(e)return e;
    /* Exact half-open ranges, including tails. A single canonical validation
     * and a single BSP scope regardless of the number of helpers. */
    uint64_t job=l->issued+1;
    a.count=m->rows/cpus;
    size_t i=1;
    for(MwLane *w=l;w;w=w->next,i++){
        w->matrix=*m;w->x=x;w->out=out;w->issued=job;
        if(up)w->up=*up;
        w->eu=eu;
        w->split=m->rows*i/cpus;w->count=m->rows*(i+1)/cpus-w->split;
        publish(w,MW_RUN);
    }
    e=l->scope(l->ctx,rows,&a);
    /* The platform waits for the entire team outside vector state, even on
     * arithmetic error. Unknown ownership never returns the buffers. */
    if(mw_lane_wait(l->ctx,MW_DONE))mw_lane_quarantine();
    for(MwLane *w=l;w;w=w->next){
        if(phase(w)!=MW_DONE||w->completed!=job)mw_lane_quarantine();
        if(!e)e=w->status;
        publish(w,MW_IDLE);
    }
    return e;
}
int MW_ABI mw_lane_rows(void *ctx,const struct mw_gguf_matrix *m,const float *x,float *out,float *scratch){
    return dispatch(ctx,m,x,out,scratch,NULL,NULL);
}
int MW_ABI mw_lane_group(void *ctx,const struct mw_gguf_matrix *gate,const struct mw_gguf_matrix *up,
                         const float *x,float *eg,float *eu,float *scratch){
    if(!up||!eu)return MW_TEXT_ARITH;
    return dispatch(ctx,gate,x,eg,scratch,up,eu);
}
int MW_ABI mw_lane_poll(MwLane *l,uint64_t *seen,float *scratch,MwScope scope,void *ctx){
    unsigned state=phase(l);
    if(state==MW_STOP)return 1;
    if(state==MW_IDLE||state==MW_DONE)return 0;
#ifdef MW_STREAM_PARALLEL_HASH
    if(state==MW_HASH_DONE)return 0;
    if(state==MW_HASH_RUN){
        /* Integer-only, outside vector scopes. Inspect this AP's admitted
         * cache ranges, never the fixed arena or a BSP stack pointer. */
        struct mw_gguf_matrix plane={.data=l->hash_data,.bytes=l->hash_bytes};
        if(l->issued!=*seen||l->completed!=*seen||l->hash_completed==UINT64_MAX||
           l->hash_issued!=l->hash_completed+1||!plane.bytes||plane.bytes>MW_TEXT_PACKED_MAX||
           !cached(l,&plane)){
            publish(l,MW_FAULT);return -1;
        }
        publish(l,MW_HASH_BUSY);
        l->status=mw_image_sha256(plane.data,plane.bytes,l->digest);
        l->hash_completed=l->hash_issued;
        publish(l,MW_HASH_DONE);
        return 0;
    }
#endif
    if(state!=MW_RUN||*seen==UINT64_MAX||l->issued!=*seen+1||l->completed!=*seen){
        publish(l,MW_FAULT);return -1;
    }
    Part part={.m=&l->matrix,.x=l->x,.out=l->out,.scratch=scratch,.first=l->split,.count=l->count};
    part.up=&l->up;part.eu=l->eu;
    l->status=scope(ctx,rows,&part);
    l->completed=++*seen;
    publish(l,MW_DONE);
    return 0;
}
void MW_ABI mw_lane_stop(MwLane *l){
    for(MwLane *w=l;w;w=w->next){
        if(phase(w)!=MW_IDLE||w->issued!=l->issued||w->issued!=w->completed)mw_lane_quarantine();
        publish(w,MW_STOP);
    }
    if(mw_lane_wait(l->ctx,MW_PARKED))mw_lane_quarantine();
    for(MwLane *w=l;w;w=w->next)if(phase(w)!=MW_PARKED)mw_lane_quarantine();
}
