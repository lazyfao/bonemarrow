/* SPDX-License-Identifier: Apache-2.0
 * Original bounded exact-profile splitter/special matcher/byte decoder.
 * The separate per-piece merge leaf retains its original MIT notice.
 */
#include "tokenizer.h"
#ifdef MW_FLASH_NEXT
#include "next_chat.h"
#endif
typedef uint64_t U;typedef uint32_t I;typedef uint8_t B;
_Static_assert(sizeof(void*)==8 && sizeof(U)==8 && sizeof(MwTokenMerge)==16 && sizeof(MwTokenRange)==16,"AMD64 prepared codec ABI");
static U aligned(U x){return (x+63)&~UINT64_C(63);}
static int same(const B *a,const B *b,U n){for(U i=0;i<n;i++)if(a[i]!=b[i])return 0;return 1;}
int MW_TOK_ABI mw_tokenizer_open(const void *blob,U bytes,MwTokenizer *out){
    if(!blob||!out||((uintptr_t)blob&7)||bytes<64||bytes>(1u<<26))return MW_TOK_REFUSED;
    const B *b=blob;const U *s=blob;
    if(s[0]!=64||s[1]!=aligned(s[0]+256*4)||s[2]!=aligned(s[1]+(MW_TOK_VOCAB+1ull)*4)||
       s[2]>bytes||!s[6]||s[6]>10000||s[7]!=bytes)return MW_TOK_DATA;
    const I *offset=(const I*)(b+s[1]);U pool=offset[MW_TOK_VOCAB];
    if(pool>(1u<<24)||s[3]!=aligned(s[2]+pool)||s[4]!=aligned(s[3]+MW_TOK_SLOTS*16ull)||
       s[5]!=aligned(s[4]+MW_TOK_VOCAB)||aligned(s[5]+s[6]*16)!=bytes)return MW_TOK_DATA;
    MwTokenizer t={(const I*)(b+s[0]),offset,b+s[2],b+s[4],(const MwTokenMerge*)(b+s[3]),(const MwTokenRange*)(b+s[5]),pool,bytes,(I)s[6]};
    if(offset[0])return MW_TOK_DATA;
    for(I i=0;i<MW_TOK_VOCAB;i++){
        if(offset[i]>offset[i+1]||offset[i+1]>pool)return MW_TOK_DATA;
        I n=offset[i+1]-offset[i],type=t.types[i];
        if(i<MW_TOK_BASE){if(type!=1||!n||n>128)return MW_TOK_DATA;}
        else if(i<MW_TOK_ELIGIBLE){if((type!=3&&type!=4)||!n||n>64||t.pool[offset[i]]!='<')return MW_TOK_DATA;}
        else if(type!=5||n)return MW_TOK_DATA;
    }
    for(I i=0;i<256;i++){
        I id=t.byte_to_token[i];if(id>=MW_TOK_BASE||offset[id+1]-offset[id]!=1||t.pool[offset[id]]!=(B)i)return MW_TOK_DATA;
    }
    for(I i=0;i<MW_TOK_SLOTS;i++){
        const MwTokenMerge *m=t.merges+i;if(m->rank==UINT32_MAX)continue;
        if(m->rank>=MW_TOK_MERGES||m->merged>=MW_TOK_BASE||(m->key>>32)>=MW_TOK_BASE||(I)m->key>=MW_TOK_BASE)return MW_TOK_DATA;
    }
    for(I i=0;i<t.range_count;i++){
        const MwTokenRange *r=t.ranges+i;
        if(r->first>r->last||r->last>0x10ffff||r->reserved||!r->flags||(r->flags&~0xff0fu)||
           (i&&r->first<=t.ranges[i-1].last))return MW_TOK_DATA;
    }
    *out=t;return 0;
}
static I flags(const MwTokenizer *t,I cp){
    I lo=0,hi=t->range_count;
    while(lo<hi){I m=lo+(hi-lo)/2;const MwTokenRange *r=t->ranges+m;
        if(cp<r->first)hi=m;else if(cp>r->last)lo=m+1;else return r->flags;
    }return 0;
}
/* Complete scalar validation, including surrogate and >U+10FFFF rejection. */
static int scalar(const B *p,U left,I *cp,I *n){
    if(!left)return MW_TOK_UTF8;
    B a=p[0];if(a<128){*cp=a;*n=1;return 0;}
    I width,value,minimum;
    if(a>=0xc2&&a<=0xdf){width=2;value=a&31;minimum=0x80;}
    else if(a>=0xe0&&a<=0xef){width=3;value=a&15;minimum=0x800;}
    else if(a>=0xf0&&a<=0xf4){width=4;value=a&7;minimum=0x10000;}
    else return MW_TOK_UTF8;
    if(left<width)return MW_TOK_UTF8;
    for(I i=1;i<width;i++){if((p[i]&0xc0)!=0x80)return MW_TOK_UTF8;value=(value<<6)|(p[i]&63);}
    if(value<minimum||value>0x10ffff||(value>=0xd800&&value<=0xdfff))return MW_TOK_UTF8;
    *cp=value;*n=width;return 0;
}
static I at(const MwTokenizer *t,const B *p,U left,I *cp,I *n){
    /* Called only after whole-span scalar validation. */
    if(scalar(p,left,cp,n))return 0;
    return flags(t,*cp);
}
static int punctuation(I f){return !(f&15);}
static U piece_end(const MwTokenizer *t,const B *p,U bytes){
    I cp=0,n=0;I f=at(t,p,bytes,&cp,&n);
    if(cp=='\''&&bytes>(U)n){
        static const char *const suffix[]={"s","t","re","ve","m","ll","d"};
        static const char fold[]="srtvemld";
        for(I j=0;j<7;j++){
            U q=n;I k=0;
            while(suffix[j][k]&&q<bytes){I c=0,z=0,g=at(t,p+q,bytes-q,&c,&z),bit=0;
                while(bit<8&&fold[bit]!=suffix[j][k])bit++;
                if(bit==8||!(g&(1u<<(bit+8))))break;
                q+=z;k++;
            }
            if(!suffix[j][k])return q;
        }
    }
    U letters=0;
    if(cp!='\r'&&cp!='\n'&&!(f&(1|4))&&bytes>(U)n){
        I c=0,z=0,g=at(t,p+n,bytes-n,&c,&z);if(g&(1|2))letters=n;
    }
    I c=0,z=0,g=at(t,p+letters,bytes-letters,&c,&z);
    if(g&(1|2)){
        U q=letters;
        do{q+=z;if(q==bytes)break;g=at(t,p+q,bytes-q,&c,&z);}while(g&(1|2));
        return q;
    }
    if(f&4)return n; /* one Unicode number, not groups of three digits */
    U punct=cp==' '?n:0;
    if(punct<bytes){g=at(t,p+punct,bytes-punct,&c,&z);
        if(punctuation(g)){
            U q=punct;
            do{q+=z;if(q==bytes)break;g=at(t,p+q,bytes-q,&c,&z);}while(punctuation(g));
            while(q<bytes&&(p[q]=='\r'||p[q]=='\n'))q++;
            return q;
        }
    }
    if(f&8){
        U q=0,last_newline=0,previous=0;
        do{previous=q;q+=n;if(cp=='\r'||cp=='\n')last_newline=q;
            if(q==bytes)break;
            f=at(t,p+q,bytes-q,&cp,&n);
        }while(f&8);
        if(last_newline)return last_newline; /* \s*[CRLF]+ */
        if(q==bytes)return q;               /* trailing whitespace */
        if(previous)return previous;        /* \s+(?!\S) backtracks one */
        return q;                           /* final \s+ alternative */
    }
    return 0; /* every valid scalar belongs to one ordered alternative */
}
static I special(const MwTokenizer *t,const B *p,U n,unsigned parse,I *width){
    if(!n||p[0]!='<')return UINT32_MAX;
    for(I id=MW_TOK_BASE;id<MW_TOK_ELIGIBLE;id++){
        if(t->types[id]==3&&!parse)continue;
        I z=t->offsets[id+1]-t->offsets[id];
        if(z<=n&&same(p,t->pool+t->offsets[id],z)){*width=z;return id;}
    }return UINT32_MAX;
}
int MW_TOK_ABI mw_tokenizer_encode(const MwTokenizer *t,const void *text,U bytes,unsigned parse,MwTokenWork *w){
    if(!w)return MW_TOK_REFUSED;
    w->count=0;
    if(!t||(!text&&bytes)||bytes>MW_TOK_INPUT_MAX||parse>1||!w->capacity||w->capacity>MW_TOK_CONTEXT)return MW_TOK_REFUSED;
    const B *p=text;U q=0;I cp=0,n=0;
    while(q<bytes){if(scalar(p+q,bytes-q,&cp,&n))return MW_TOK_UTF8;q+=n;}
    q=0;I count=0;
    while(q<bytes){
        I width=0,id=special(t,p+q,bytes-q,parse,&width);
        if(id!=UINT32_MAX){if(count==w->capacity)return MW_TOK_LIMIT;w->ids[count++]=id;q+=width;continue;}
        U end=q;
        do{if(scalar(p+end,bytes-end,&cp,&n))return MW_TOK_UTF8;end+=n;
            if(end==bytes)break;
            id=special(t,p+end,bytes-end,parse,&width);
        }while(id==UINT32_MAX);
        U span=q;
        while(span<end){
            U z=piece_end(t,p+span,end-span);if(!z||z>end-span)return MW_TOK_DATA;
            int64_t got=mw_bpe_piece(t->byte_to_token,t->merges,p+span,z,w->scratch,MW_TOK_INPUT_MAX);
            if(got<0)return MW_TOK_DATA;
            if((U)got>w->capacity-count)return MW_TOK_LIMIT;
            for(I i=0;i<(I)got;i++)w->ids[count++]=w->scratch[i];
            span+=z;
        }q=end;
    }
    w->count=count;return 0;
}
int MW_TOK_ABI mw_tokenizer_piece(const MwTokenizer *t,I id,unsigned display_special,const B **piece,I *bytes){
    if(!t||id>=MW_TOK_VOCAB||display_special>1||!piece||!bytes)return MW_TOK_REFUSED;
    I n=t->offsets[id+1]-t->offsets[id];
    if(t->types[id]==5||(t->types[id]==3&&!display_special))n=0;
    *piece=t->pool+t->offsets[id];*bytes=n;return 0;
}

#ifdef MW_FLASH_NEXT
int MW_TOK_ABI mw_next_chat_encode(const MwTokenizer *t,const B *line,
                                  unsigned bytes,unsigned has_history,MwTokenWork *w){
    static const char boundary[]="<|im_end|>\n";
    static const char start[]="<|im_start|>user\n";
    static const char end[]="<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    B frame[256+sizeof boundary+sizeof start+sizeof end];
    if(!w)return MW_TOK_REFUSED;
    w->count=0;
    if(!t||!line||!bytes||bytes>256||has_history>1)return MW_TOK_REFUSED;

    /* Match the template's trim on the user text and validate every scalar. */
    unsigned first=bytes,last=0;
    for(unsigned at=0;at<bytes;){
        I cp,n;
        if(scalar(line+at,bytes-at,&cp,&n))return MW_TOK_UTF8;
        if(!(flags(t,cp)&8)&&!(cp>=0x1c&&cp<=0x1f)){
            if(first==bytes)first=at;
            last=at+n;
        }
        at+=n;
    }
    if(!last)return MW_TOK_REFUSED;

    unsigned k=0;
    if(has_history)for(unsigned i=0;i<sizeof boundary-1;i++)frame[k++]=boundary[i];
    for(unsigned i=0;i<sizeof start-1;i++)frame[k++]=start[i];
    for(unsigned i=first;i<last;i++)frame[k++]=line[i];
    for(unsigned i=0;i<sizeof end-1;i++)frame[k++]=end[i];
    int rc=mw_tokenizer_encode(t,frame,k,1,w);
    if(rc)return rc;

    /* Only this function may supply template markers. */
    static const I tags[]={MW_NEXT_IM_END,MW_NEXT_IM_START,MW_NEXT_IM_END,
                           MW_NEXT_IM_START,MW_NEXT_THINK,MW_NEXT_THINK_END};
    unsigned next=1-has_history;
    for(unsigned i=0;i<w->count;i++){
        if(w->ids[i]<MW_TOK_BASE)continue;
        if(next==sizeof tags/sizeof *tags||w->ids[i]!=tags[next]){
            w->count=0;
            return MW_TOK_REFUSED;
        }
        next++;
    }
    if(next==sizeof tags/sizeof *tags)return MW_TOK_OK;
    w->count=0;
    return MW_TOK_REFUSED;
}
#endif
