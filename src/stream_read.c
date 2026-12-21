/* SPDX-License-Identifier: Apache-2.0 */
#include "stream_read.h"
#include "image_sha256.h"
#include "bulk_memory.h"
#ifdef MW_EFI_STREAM
#include "efi_source.h"
#endif
#ifdef MW_LOCAL_CHAT
#include "local_chat.h"
#endif
typedef uint64_t U;typedef uint8_t B;
enum { NONE=0xffff };
static int extent(U p,U n){return p&&n&&n<=UINT64_MAX-p;}
static int overlaps(U a,U n,U b,U m){return a<b+m&&b<a+n;}
static int fail(MwStreamRead *r,int e){if(!r->first_error)r->first_error=e;return e;}
static const MwRole *role(const MwLayerRoles *L,unsigned i){return i==0?&L->gate_exps:i==1?&L->up_exps:&L->down_exps;}
/* Same position modulo 64 as in the file, so kernels see resident alignment. */
static U place(U at,U file){return ((at+63)&~UINT64_C(63))+(file&63);}
static U expert_place(U *at,U file,U bytes){
#ifdef MW_STREAM_DIRECT_SLOTS
    U logical=*at+(file&511u);
    *at+=mw_nvme_slot_bytes(bytes);
#else
    U logical=place(*at,file);
    *at=logical+bytes;
#endif
    return logical;
}
#ifndef MW_EFI_STREAM
/* a = SHA256(a || SHA256(extent)) */
static int chain(B a[32],const void *data,U n){
    B pair[64];
    for(unsigned i=0;i<32;i++)pair[i]=a[i];
    return mw_image_sha256(data,n,pair+32)||mw_image_sha256(pair,64,a);
}
#endif
#ifdef MW_EFI_STREAM
/* Every item's digest, on the caller's CPUs when it lends them. */
static int hash_all(MwStreamRead *r,const MwStreamHash *item,U n){
    MwStreamSource *s=r->controller;
    if(s->hash&&n>1)return s->hash(s->ctx,item,n);
    for(U i=0;i<n;i++)if(mw_image_sha256(item[i].data,item[i].bytes,item[i].digest))return 1;
    return 0;
}
/* a = SHA256(a || digest) */
static int append(B a[32],const B *digest){
    B pair[64];
    for(unsigned i=0;i<32;i++){pair[i]=a[i];pair[32+i]=digest[i];}
    return mw_image_sha256(pair,64,a);
}
#elif defined(MW_STREAM_SHA7)
#define TEAM7 1
/* Join plane k, then a = SHA256(a || SHA256(its seven segment digests)). */
static int join7(MwStreamRead *r,unsigned k,B a[32],B part[7][32]){
    B pair[64];
    for(unsigned i=0;i<32;i++)pair[i]=a[i];
    return mw_stream_hash7_join(r,k,part)||mw_image_sha256(part,7*32,pair+32)||mw_image_sha256(pair,64,a);
}
#endif
#ifdef MW_EFI_STREAM
/* Bind admits part counts that sum to slots. */
static B *slot_base(const MwStreamConfig *c,U slot){
    U i=0;
    while(slot>=c->part_count[i])slot-=c->part_count[i++];
    return c->part[i]+slot*c->slot_bytes;
}
void MW_ABI mw_stream_order(const MwStreamSpan *s,U n,uint16_t *order){
    for(U i=0;i<n;i++){
        U j=i;
        while(j&&s[order[j-1]].bytes>s[i].bytes){order[j]=order[j-1];j--;}
        order[j]=(uint16_t)i;
    }
}
int MW_ABI mw_stream_pack(const MwStreamSpan *s,const uint16_t *order,U pinned,const U *room,unsigned extents,
                          U *used,const U *base,U *at){
    for(unsigned e=0;e<extents;e++)used[e]=0;
    for(U k=pinned;k--;){
        const MwStreamSpan *p=s+order[k];const U need=MW_STREAM_SPAN_ROOM(p->bytes);
        unsigned e=0;
        while(e<extents&&(used[e]>room[e]||need>room[e]-used[e]))e++;
        if(e==extents)return 1;
        if(at)at[order[k]]=base[e]+used[e]+(p->offset&63);
        used[e]+=need;
    }
    return 0;
}
#else
/* Bind admits 1 <= slots, part_slots <= MW_STREAM_MAX_KEYS before these are used. */
static U parts(const MwStreamConfig *c){return 1+(c->slots-1)/c->part_slots;}
static U part_slots(const MwStreamConfig *c,U i){
    U left=c->slots-i*c->part_slots;
    return left<c->part_slots?left:c->part_slots;
}
static B *slot_base(const MwStreamConfig *c,U slot){
    return c->part[slot/c->part_slots]+(slot%c->part_slots)*c->slot_bytes;
}
#endif
static int same(const B *a,const B *b){
    unsigned different=0;
    for(unsigned i=0;i<32;i++)different|=(unsigned)(a[i]^b[i]);
    return !different;
}
#ifdef MW_EFI_STREAM
static int fetch(MwStreamSource *s,U at,void *dst,U n){return s->fetch(s->ctx,at,dst,n);}
#else
#define fetch mw_nvme_read
#endif
int MW_ABI mw_stream_bind(MwStreamRead *r,MwStreamSource *c,const MwStreamConfig *cfg,void *work,U work_bytes){
    if(!r||!c||!cfg||r->ready||r->first_error||r->in_scope||r->calls||r->controller)return MW_STREAM_STATE;
#ifdef MW_EFI_STREAM
    if(!c->fetch||!c->ctx)return MW_STREAM_STATE;
    U a=(U)(uintptr_t)c->window,arena_bytes=c->window_bytes;
    if(arena_bytes!=MW_SOURCE_WINDOW&&arena_bytes!=MW_NVM_BOUNCE_BYTES)return MW_STREAM_RANGE;
#else
    if(!c->initialized||c->failed||c->outstanding||!c->dma_pinned)return MW_STREAM_STATE;
    U a=(U)(uintptr_t)c->arena,arena_bytes=MW_NVM_ARENA_BYTES;
#endif
    const MwTextModel *m=cfg->model;
    U x=(U)(uintptr_t)work,self=(U)(uintptr_t)r,file=c->logical_bytes;
#ifdef MW_EFI_STREAM
    if(!m||!m->layer||!m->layers||m->layers>MW_TEXT_MAX_LAYERS||!m->experts||m->experts>MW_STREAM_MAX_EXPERTS||m->file_bytes!=file||
       !cfg->spans||!cfg->span_count||cfg->span_count>MW_STREAM_MAX_SPANS||!cfg->fixed_sha||!cfg->expert_sha||
       cfg->window||cfg->fixed_bytes||cfg->part_slots||!cfg->slot_bytes||(cfg->slot_bytes&63)||
       cfg->slot_bytes>(UINT64_C(1)<<32)||!cfg->slots||cfg->slots>(U)m->layers*m->experts||
       cfg->slots>MW_STREAM_MAX_KEYS||cfg->pinned>cfg->span_count||(!cfg->stage&&cfg->pinned<cfg->span_count))
        return MW_STREAM_RANGE;
#ifdef MW_FLASH_NEXT
    const MwStreamSpan *table=&cfg->table;
    if(table->bytes&&(!cfg->table_sha||!cfg->stage||table->offset>file||table->bytes>file-table->offset||
       (table->bytes-1)/MW_STREAM_BLOCK>=UINT32_MAX))return MW_STREAM_RANGE;
#endif
    /* Used cache parts first and summing to slots, then extents, the stage,
     * the workspace, the transfer window and r: all disjoint. */
    U at_[MW_STREAM_PARTS+MW_STREAM_EXTENTS+4],n_[MW_STREAM_PARTS+MW_STREAM_EXTENTS+4],slots=0;
    unsigned k=0,used=1;
    for(unsigned i=0;i<MW_STREAM_PARTS;i++){
        if(!cfg->part_count[i]){used=0;if(cfg->part[i])return MW_STREAM_RANGE;continue;}
        if(!used||cfg->part_count[i]>cfg->slots-slots)return MW_STREAM_RANGE;
        slots+=cfg->part_count[i];
        at_[k]=(U)(uintptr_t)cfg->part[i];n_[k++]=cfg->part_count[i]*cfg->slot_bytes;
    }
    if(slots!=cfg->slots)return MW_STREAM_RANGE;
    for(unsigned i=0;i<MW_STREAM_EXTENTS;i++){
        if(!cfg->extent[i].bytes)continue;
        at_[k]=(U)(uintptr_t)cfg->extent[i].at;n_[k++]=cfg->extent[i].bytes;
    }
    if(cfg->stage){at_[k]=(U)(uintptr_t)cfg->stage;n_[k++]=MW_STREAM_STAGE_BYTES;}
    for(unsigned i=0;i<k;i++)if(at_[i]&63)return MW_STREAM_RANGE;
    at_[k]=x;n_[k++]=work_bytes;at_[k]=a;n_[k++]=arena_bytes;at_[k]=self;n_[k++]=sizeof *r;
    for(unsigned i=0;i<k;i++){
        if(!extent(at_[i],n_[i]))return MW_STREAM_RANGE;
        for(unsigned j=0;j<i;j++)if(overlaps(at_[i],n_[i],at_[j],n_[j]))return MW_STREAM_RANGE;
    }
#else
    U w=(U)(uintptr_t)cfg->window;
    if(!m||!m->layer||!m->layers||m->layers>MW_TEXT_MAX_LAYERS||!m->experts||m->experts>MW_STREAM_MAX_EXPERTS||m->file_bytes!=c->logical_bytes||
       !cfg->spans||!cfg->span_count||cfg->span_count>MW_STREAM_MAX_SPANS||!cfg->fixed_sha||!cfg->expert_sha||
       !w||(w&63)||!cfg->fixed_bytes||(cfg->fixed_bytes&63)||!cfg->slot_bytes||(cfg->slot_bytes&63)||
       !cfg->slots||cfg->slots>(U)m->layers*m->experts||cfg->slot_bytes>(UINT64_C(1)<<32)||
       cfg->fixed_bytes>(UINT64_C(1)<<40)||cfg->slots>MW_STREAM_MAX_KEYS||!cfg->part_slots||
       cfg->part_slots>MW_STREAM_MAX_KEYS||parts(cfg)>MW_STREAM_PARTS)return MW_STREAM_RANGE;
    U window=cfg->fixed_bytes;
    if(!extent(w,window)||!extent(x,work_bytes)||!extent(a,arena_bytes)||
       overlaps(w,window,x,work_bytes)||overlaps(w,window,a,arena_bytes)||
       overlaps(w,window,self,sizeof *r)||overlaps(x,work_bytes,self,sizeof *r))return MW_STREAM_RANGE;
    /* Every part the cache needs, and no other, disjoint from everything. */
#ifdef MW_STREAM_DIRECT_SLOTS
    if(cfg->slot_bytes&(MW_NVM_PAGE-1u))return MW_STREAM_RANGE;
#endif
    for(U i=0;i<MW_STREAM_PARTS;i++){
        U at=(U)(uintptr_t)cfg->part[i];
        if(i>=parts(cfg)){if(at)return MW_STREAM_RANGE;continue;}
        U n=part_slots(cfg,i)*cfg->slot_bytes;
        if((at&63)||!extent(at,n)||overlaps(at,n,w,window)||overlaps(at,n,x,work_bytes)||
           overlaps(at,n,a,arena_bytes)||overlaps(at,n,self,sizeof *r))return MW_STREAM_RANGE;
#ifdef MW_STREAM_DIRECT_SLOTS
        if((at&(MW_NVM_PAGE-1u))||overlaps(at,n,(U)(uintptr_t)c,sizeof *c))return MW_STREAM_RANGE;
#endif
        for(U j=0;j<i;j++)
            if(overlaps(at,n,(U)(uintptr_t)cfg->part[j],part_slots(cfg,j)*cfg->slot_bytes))return MW_STREAM_RANGE;
    }
#endif
    /* Each expert is three whole native reads that fit one slot. */
    for(uint32_t i=0;i<m->layers;i++){
#ifdef MW_STREAM_DIRECT_SLOTS
        U sum=0;
#else
        U sum=384;
#endif
        for(unsigned k=0;k<3;k++){
            const MwRole *e=role(m->layer+i,k);
            if(!e->bytes||e->bytes>MW_NVM_MAX_READ||e->experts!=m->experts||e->offset>file||
               e->bytes*m->experts>file-e->offset)return MW_STREAM_RANGE;
#if defined(MW_EFI_STREAM) && defined(MW_FLASH_NEXT)
            if(table->bytes&&overlaps(table->offset,table->bytes,e->offset,e->bytes*m->experts))return MW_STREAM_RANGE;
#endif
#ifdef MW_STREAM_SHA7
            if(e->bytes<7)return MW_STREAM_RANGE; /* no empty segment */
#endif
#ifdef MW_STREAM_DIRECT_SLOTS
            sum+=mw_nvme_slot_bytes(e->bytes);
#else
            sum+=e->bytes;
#endif
        }
        if(sum>cfg->slot_bytes)return MW_STREAM_RANGE;
    }
    U end=0;
#ifndef MW_EFI_STREAM
    U at=0;
#endif
    for(U i=0;i<cfg->span_count;i++){
        const MwStreamSpan *s=cfg->spans+i;
        if(!s->bytes||s->offset<end||s->offset>file||s->bytes>file-s->offset)return MW_STREAM_RANGE;
        end=s->offset+s->bytes;
#ifdef MW_EFI_STREAM
        if(s->bytes>(UINT64_C(1)<<40))return MW_STREAM_RANGE;
#ifdef MW_FLASH_NEXT
        if(table->bytes&&overlaps(table->offset,table->bytes,s->offset,s->bytes))return MW_STREAM_RANGE;
#endif
#endif
        for(uint32_t j=0;j<m->layers;j++)for(unsigned k=0;k<3;k++){
            const MwRole *e=role(m->layer+j,k);
            if(overlaps(s->offset,s->bytes,e->offset,e->bytes*m->experts))return MW_STREAM_RANGE;
        }
#ifndef MW_EFI_STREAM
        at=place(at,s->offset);
        if(at>cfg->fixed_bytes||s->bytes>cfg->fixed_bytes-at)return MW_STREAM_RANGE;
        at+=s->bytes;
#endif
    }
#ifdef MW_EFI_STREAM
    /* Where each pinned span lives, and which chunk digests each streamed one owns. */
    U room[MW_STREAM_EXTENTS],held[MW_STREAM_EXTENTS],base[MW_STREAM_EXTENTS],chunks=0;
    for(unsigned i=0;i<MW_STREAM_EXTENTS;i++){room[i]=cfg->extent[i].bytes;base[i]=(U)(uintptr_t)cfg->extent[i].at;}
    mw_stream_order(cfg->spans,cfg->span_count,r->order);
    if(mw_stream_pack(cfg->spans,r->order,cfg->pinned,room,MW_STREAM_EXTENTS,held,base,r->at))return MW_STREAM_RANGE;
    for(U i=cfg->pinned;i<cfg->span_count;i++){
        const U n=(cfg->spans[r->order[i]].bytes+MW_STREAM_CHUNK-1)/MW_STREAM_CHUNK;
        if(n>MW_STREAM_MAX_CHUNKS-chunks)return MW_STREAM_RANGE;
        r->chunk_at[r->order[i]]=(uint32_t)chunks+1;chunks+=n;
    }
    for(unsigned i=0;i<MW_STREAM_MAX_KEYS;i++){r->slot_of[i]=0;r->key_of[i]=NONE;}
    r->config=*cfg;r->controller=c;r->chunks=(uint32_t)chunks;
#else
    at=0;
    for(U i=0;i<cfg->span_count;i++){at=place(at,cfg->spans[i].offset);r->at[i]=at;at+=cfg->spans[i].bytes;}
    for(unsigned i=0;i<MW_STREAM_MAX_KEYS;i++){r->slot_of[i]=0;r->key_of[i]=NONE;}
    r->config=*cfg;r->controller=c;r->image=cfg->window;r->source_bytes=window;
#endif
    r->workspace=work;r->workspace_bytes=work_bytes;
    return 0;
}
int MW_ABI mw_stream_load(MwStreamRead *r){
    if(!r||!r->controller||r->ready||r->first_error||r->in_scope||r->loaded_bytes)return MW_STREAM_STATE;
    const MwStreamConfig *cfg=&r->config;
    U total=0,next=0;
    for(U i=0;i<cfg->span_count;i++)total+=cfg->spans[i].bytes;
    for(U i=0;i<cfg->span_count;i++){
        const MwStreamSpan *s=cfg->spans+i;
#ifdef MW_EFI_STREAM
        MwImageHash whole={0};
        const U piece=r->chunk_at[i]?MW_STREAM_CHUNK:4u<<20;
#else
        const U piece=4u<<20;
#endif
        for(U done=0;done<s->bytes;){
            U n=s->bytes-done;
            if(n>piece)n=piece;
#ifdef MW_EFI_STREAM
            /* A streamed span passes through the stage once: its own digest
             * for the chain, and one per chunk for every later use. */
            B *dst=r->chunk_at[i]?cfg->stage:(B*)(uintptr_t)r->at[i]+done;
            int e=fetch(r->controller,s->offset+done,dst,n);
            if(!e&&r->chunk_at[i]&&
               (mw_image_slice(&whole,dst,n,done+n==s->bytes?r->span_sha[i]:NULL)||
                mw_image_sha256(dst,n,r->chunk_sha[r->chunk_at[i]-1+done/MW_STREAM_CHUNK])))e=MW_STREAM_INTEGRITY;
#else
            int e=fetch(r->controller,s->offset+done,cfg->window+r->at[i]+done,n);
#endif
            if(e)return fail(r,e);
            done+=n;r->loaded_bytes+=n;
#ifdef MW_LOCAL_CHAT
            /* Between completed commands only, once per 64 MiB. */
            if(r->loaded_bytes>=next){mw_chat_boot("Loading shared weights...",(unsigned)(r->loaded_bytes*100/total));next+=64u<<20;}
#endif
        }
    }
    (void)total;(void)next;
#ifdef MW_LOCAL_CHAT
    mw_chat_boot("Verifying shared weights...",100);
#endif
#ifdef MW_EFI_STREAM
    U items=0;
    for(U i=0;i<cfg->span_count;i++)if(!r->chunk_at[i])
        r->item[items++]=(MwStreamHash){(const B*)(uintptr_t)r->at[i],cfg->spans[i].bytes,r->span_sha[i]};
    if(items&&hash_all(r,r->item,items))return fail(r,MW_STREAM_INTEGRITY);
    for(U i=0;i<cfg->span_count;i++)if(append(r->digest,r->span_sha[i]))return fail(r,MW_STREAM_INTEGRITY);
#else
    for(U i=0;i<cfg->span_count;i++)
        if(chain(r->digest,cfg->window+r->at[i],cfg->spans[i].bytes))return fail(r,MW_STREAM_INTEGRITY);
#endif
    if(!same(r->digest,cfg->fixed_sha))return fail(r,MW_STREAM_INTEGRITY);
    r->ready=1;
    return 0;
}
/* Read, verify and map one expert. The victim is unmapped before any read. */
static B *miss(MwStreamRead *r,uint32_t layer,uint32_t expert){
    const MwStreamConfig *cfg=&r->config;const MwTextModel *m=cfg->model;
    U slot=r->used;
    if(slot==cfg->slots){
        slot=0;
        for(U i=1;i<cfg->slots;i++)if(r->stamp[i]<r->stamp[slot])slot=i;
        if(r->key_of[slot]==NONE){fail(r,MW_STREAM_STATE);return NULL;}
        r->slot_of[r->key_of[slot]]=0;r->key_of[slot]=NONE;r->evictions++;
    }
    B *base=slot_base(cfg,slot),a[32]={0};
    U at=0,bytes=0;
#ifdef MW_EFI_STREAM
    /* Three planes of seven segments, hashed together once all are read. */
    B part[21][32];
    MwStreamHash item[21];
#endif
#ifdef TEAM7
    /* Plane k is hash job 3*misses+k+1 on all seven lanes. */
    B part[7][32];
    unsigned flying=0;
    if(r->misses>=UINT64_MAX/3){fail(r,MW_STREAM_OVERFLOW);return NULL;}
#elif defined(MW_STREAM_PARALLEL_HASH)
    B digest[3][32];
    unsigned jobs=0;
    if(r->misses==UINT64_MAX){fail(r,MW_STREAM_OVERFLOW);return NULL;}
#endif
    for(unsigned k=0;k<3;k++){
        const MwRole *e=role(m->layer+layer,k);
        U off=e->offset+(U)expert*e->bytes;
        U region=at,logical=expert_place(&at,off,e->bytes);
#if defined(MW_LOCAL_CHAT) && defined(MW_PHASE3)
        U start=mw_chat_ticks();
#endif
#ifdef MW_STREAM_DIRECT_SLOTS
        int rc=mw_nvme_read_slot(r->controller,off,base+region,at-region,e->bytes);
#else
        (void)region;
        int rc=fetch(r->controller,off,base+logical,e->bytes);
#endif
        if(rc){fail(r,rc);break;}
#if defined(MW_LOCAL_CHAT) && defined(MW_PHASE3)
        /* One interval per matrix, not the sum of concurrent commands.
         * The previous hash may overlap this read; its join is outside. */
        U end=mw_chat_ticks();
        if(end<=start||end-start>UINT64_MAX-r->turn_read_ticks)r->turn_read_ticks=UINT64_MAX;
        else r->turn_read_ticks+=end-start;
#endif
#ifdef TEAM7
        /* The previous plane was hashed across this read. Join it before its
         * lanes take this plane. Down has no read to overlap. */
        int bad=0;
        if(flying){bad=join7(r,flying-1,a,part);flying=0;}
        if(!bad){mw_stream_hash7_submit(r,k,base+logical,e->bytes);flying=k+1;}
        if(flying==3){bad=join7(r,2,a,part);flying=0;}
#elif defined(MW_STREAM_PARALLEL_HASH)
        int bad=mw_stream_hash_plane(r,k,base+logical,e->bytes,digest[2]);
        if(!bad&&k<2)jobs++;
        if(k==2){
            /* Do not short circuit the join, even if down failed. */
            bad|=mw_stream_hash_join(r,jobs,digest);
            jobs=0;
            for(unsigned i=0;i<3&&!bad;i++){
                B pair[64];
                for(unsigned j=0;j<32;j++){pair[j]=a[j];pair[32+j]=digest[i][j];}
                bad=mw_image_sha256(pair,64,a);
            }
        }
#elif defined(MW_EFI_STREAM)
        int bad=0;
        for(unsigned j=0;j<7;j++){
            const U first=e->bytes*j/7;
            item[k*7+j]=(MwStreamHash){base+logical+first,e->bytes*(j+1)/7-first,part[k*7+j]};
        }
#else
        int bad=chain(a,base+logical,e->bytes);
#endif
        if(bad){fail(r,MW_STREAM_INTEGRITY);break;}
        bytes+=e->bytes;
    }
#ifdef TEAM7
    if(flying)mw_stream_hash7_join(r,flying-1,part); /* later read failed, preserve first_error */
#elif defined(MW_STREAM_PARALLEL_HASH)
    if(jobs)mw_stream_hash_join(r,jobs,digest); /* later read failed, preserve first_error */
#elif defined(MW_EFI_STREAM)
    /* a = SHA256(a || SHA256(the seven segment digests)) for gate, up, down. */
    if(!r->first_error){
        B plane[32];
        int bad=hash_all(r,item,21);
        for(unsigned k=0;k<3&&!bad;k++)bad=mw_image_sha256(part[k*7],7*32,plane)||append(a,plane);
        if(bad)fail(r,MW_STREAM_INTEGRITY);
    }
#endif
    if(r->first_error)return NULL;
    uint32_t key=layer*m->experts+expert;
    if(!same(a,cfg->expert_sha+(U)key*32)){fail(r,MW_STREAM_INTEGRITY);return NULL;}
    if(r->misses==UINT64_MAX||bytes>UINT64_MAX-r->read_bytes){fail(r,MW_STREAM_OVERFLOW);return NULL;}
    r->key_of[slot]=(uint16_t)key;r->slot_of[key]=(uint16_t)(slot+1);
    if(slot==r->used)r->used++;
    r->misses++;r->read_bytes+=bytes;
    return base;
}
#ifdef MW_EFI_STREAM
/* The digest chunk c of streamed span i must have. Index span_count is the
 * table, whose digests are linked into the image. */
static const B *chunk_sha(const MwStreamRead *r,U i,uint32_t c){
#ifdef MW_FLASH_NEXT
    if(i==r->config.span_count)return r->config.table_sha+(U)c*32;
#endif
    return r->chunk_sha[r->chunk_at[i]-1+c];
}
/* Part of a streamed span: read the chunks it touches into the half of the
 * stage not lent most recently and match each against the verified load. */
static const B *staged(MwStreamRead *r,U i,U within,U n){
    const MwStreamConfig *cfg=&r->config;const MwStreamSpan *s=cfg->spans+i;
    U chunk=MW_STREAM_CHUNK,lend=MW_STREAM_LEND;
#ifdef MW_FLASH_NEXT
    if(i==cfg->span_count){s=&cfg->table;chunk=lend=MW_STREAM_BLOCK;}
#endif
    if(n>lend){fail(r,MW_STREAM_RANGE);return NULL;}
    const uint32_t c0=(uint32_t)(within/chunk),count=(uint32_t)((within+n-1)/chunk)-c0+1;
    unsigned h=0;
    while(h<2&&!(r->staged[h][0]==i+1&&c0>=r->staged[h][1]&&c0+count<=r->staged[h][1]+r->staged[h][2]))h++;
    if(h==2){
        h=!r->staged_last;
        r->staged[h][0]=0;
        B *base=cfg->stage+h*MW_STREAM_STAGE_HALF+(s->offset&63),seen[MW_STREAM_LEND/MW_STREAM_CHUNK+1][32];
        MwStreamHash item[MW_STREAM_LEND/MW_STREAM_CHUNK+1];
        const U first=(U)c0*chunk;
        U bytes=(U)count*chunk;
        if(bytes>s->bytes-first)bytes=s->bytes-first;
#if defined(MW_LOCAL_CHAT) && defined(MW_PHASE3)
        U start=mw_chat_ticks();
#endif
        int rc=fetch(r->controller,s->offset+first,base,bytes);
        if(rc){fail(r,rc);return NULL;}
#if defined(MW_LOCAL_CHAT) && defined(MW_PHASE3)
        U end=mw_chat_ticks();
        if(end<=start||end-start>UINT64_MAX-r->turn_read_ticks)r->turn_read_ticks=UINT64_MAX;
        else r->turn_read_ticks+=end-start;
#endif
        for(uint32_t k=0;k<count;k++){
            const U at=(U)k*chunk;
            item[k]=(MwStreamHash){base+at,bytes-at<chunk?bytes-at:chunk,seen[k]};
        }
        int bad=hash_all(r,item,count);
        for(uint32_t k=0;k<count&&!bad;k++)bad=!same(seen[k],chunk_sha(r,i,c0+k));
        if(bad){fail(r,MW_STREAM_INTEGRITY);return NULL;}
        if(bytes>UINT64_MAX-r->read_bytes||bytes>UINT64_MAX-r->staged_bytes){fail(r,MW_STREAM_OVERFLOW);return NULL;}
        r->read_bytes+=bytes;r->staged_bytes+=bytes;
        r->staged[h][0]=(uint32_t)i+1;r->staged[h][1]=c0;r->staged[h][2]=count;
    }
    r->staged_last=h;
    return cfg->stage+h*MW_STREAM_STAGE_HALF+(s->offset&63)+(within-(U)r->staged[h][1]*chunk);
}
#endif
static const B *locate(MwStreamRead *r,U off,U n){
    if(!r||r->first_error)return NULL;
    if(!r->ready||r->in_scope){fail(r,MW_STREAM_STATE);return NULL;}
    const MwStreamConfig *cfg=&r->config;const MwTextModel *m=cfg->model;
    if(!n||n>UINT64_MAX-off){fail(r,MW_STREAM_RANGE);return NULL;}
    /* Last fixed span starting at or before off. */
    U lo=0,hi=cfg->span_count;
    while(lo<hi){U mid=(lo+hi)/2;if(cfg->spans[mid].offset<=off)lo=mid+1;else hi=mid;}
    if(lo){
        const MwStreamSpan *s=cfg->spans+lo-1;U within=off-s->offset;
        if(within<s->bytes){
            if(n>s->bytes-within){fail(r,MW_STREAM_RANGE);return NULL;}
#ifdef MW_EFI_STREAM
            return r->chunk_at[lo-1]?staged(r,lo-1,within,n):(const B*)(uintptr_t)r->at[lo-1]+within;
#else
            return cfg->window+r->at[lo-1]+within;
#endif
        }
    }
#if defined(MW_EFI_STREAM) && defined(MW_FLASH_NEXT)
    if(off>=cfg->table.offset&&off-cfg->table.offset<cfg->table.bytes){
        if(n>cfg->table.bytes-(off-cfg->table.offset)){fail(r,MW_STREAM_RANGE);return NULL;}
        return staged(r,cfg->span_count,off-cfg->table.offset,n);
    }
#endif
    for(uint32_t layer=0;layer<m->layers;layer++){
        U at=0;
        for(unsigned k=0;k<3;k++){
            const MwRole *e=role(m->layer+layer,k);
            if(off<e->offset||off-e->offset>=e->bytes*m->experts)continue;
            uint32_t expert=(uint32_t)((off-e->offset)/e->bytes);
            U within=(off-e->offset)%e->bytes;
            if(n>e->bytes-within){fail(r,MW_STREAM_RANGE);return NULL;}
            uint32_t key=layer*m->experts+expert;
            const B *base;
            if(r->slot_of[key]){
                base=slot_base(cfg,(U)(r->slot_of[key]-1));
                if(!k&&!within)r->hits++; /* once per use: the start of gate */
            }else if(!(base=miss(r,layer,expert)))return NULL;
            r->stamp[r->slot_of[key]-1]=++r->tick;
            /* Repeat the slot layout of miss() up to this role. */
            U logical=0;
            for(unsigned j=0;j<=k;j++){
                const MwRole *p=role(m->layer+layer,j);
                logical=expert_place(&at,p->offset+(U)expert*p->bytes,p->bytes);
            }
            return base+logical+within;
        }
    }
    fail(r,MW_STREAM_RANGE);
    return NULL;
}
static int count(MwStreamRead *r,U n){
    if(r->calls==UINT64_MAX||n>UINT64_MAX-r->bytes){fail(r,MW_STREAM_OVERFLOW);return 1;}
    r->calls++;r->bytes+=n;
    return 0;
}
const void *MW_ABI mw_stream_span(void *context,U off,U n){
    MwStreamRead *r=context;
    const B *p=locate(r,off,n);
    if(!p||count(r,n))return NULL;
    r->borrowed++;r->borrowed_bytes+=n;
    return p;
}
int MW_ABI mw_stream_read(void *context,U off,void *dst,U n){
    MwStreamRead *r=context;
    if(!r||r->first_error)return 1;
    U d=(U)(uintptr_t)dst,w=(U)(uintptr_t)r->workspace;
    /* Complete destination admission before any storage effect. */
    if(r->ready&&!r->in_scope&&(!dst||!n||n>r->workspace_bytes||d<w||d-w>r->workspace_bytes-n)){
        fail(r,MW_STREAM_RANGE);return 1;
    }
    const B *p=locate(r,off,n);
    if(!p||count(r,n))return 1;
    mw_bulk_copy(dst,p,n);
    return 0;
}
