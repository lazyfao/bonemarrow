/* SPDX-License-Identifier: Apache-2.0
 * Include the owner to exercise individual pure operations without a second ABI. */
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "text_owner.c"
#include "text_model.h"

static void near_value(float got, double expected)
{
    if (!(fabs(got - expected) <= 2e-5 * (1 + fabs(expected)))) {
        fprintf(stderr,"got %.9g, expected %.9g\n",got,expected);
        abort();
    }
}

static double logistic(double x) { return 1 / (1 + exp(-x)); }

static void blocks(void)
{
    /* Visit every bit in both halves of the IQ4_NL codebook in each block. */
    const int level[16]={-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
    uint8_t row[90]={0};
    float out[160];
    for (int i=0;i<5;i++) {
        row[18*i+1]=i&1 ? 0xb8 : 0x3c;
        for (int j=0;j<16;j++) row[18*i+2+j]=j | ((15-j)<<4);
    }
    assert(!mw_ple_decode(row,out));
    for (int i=0;i<160;i++)
        assert(out[i]==level[i%32<16 ? i%16 : 15-i%16]*((i/32)%2 ? -0.5f : 1));
    row[73]=0x7c;
    assert(mw_ple_decode(row,out)==-2);
    /* 640 columns. Spread nontrivial high bits and nibbles across block boundaries. */
    uint8_t data[3*480+1]={0};
    float x[640],y[3]={7,8,9},scratch[32];
    struct mw_gguf_matrix a={7,640,3,1440,data+1};
    for (int i=0;i<640;i++) x[i]=(i%17)-8;
    double expected=0;
    for (int b=0;b<20;b++) {
        uint8_t *p=data+481+b*24;
        p[1]=0x38; p[3]=0xbc;
        for (int j=0;j<32;j++) {
            unsigned q=(j*11+7*b)%32;
            p[4+j/8]|=(q>>4)<<(j%8);
            p[8+j%16]|=(q&15)<<(j<16 ? 0 : 4);
            expected+=(q*0.5-1)*x[32*b+j];
        }
    }
    assert(!mw_gguf_matvec_range(&a,x,y,scratch,32,1,1));
    assert(y[0]==7 && y[1]==expected && y[2]==9);
    assert(mw_gguf_matvec_range(&a,x,y,scratch,31,1,1)==-1);
    for (int i=0;i<=2;i+=2) {
        data[481+19*24+i+1]=0x7c;
        assert(mw_gguf_matvec_range(&a,x,y,scratch,32,1,1)==-2);
        data[481+19*24+i+1]=0;
    }
    float score[512]={0},prob[512],gate[10]; uint32_t ids[10];
    score[511]=2;
    assert(!mw_moe_select(score,prob,ids,gate,512,10,1));
    for (int j=0;j<10;j++) {
        assert(ids[j]==(j ? (unsigned)j-1 : 511));
        near_value(gate[j],(j ? 1 : exp(2))/(9+exp(2)));
    }
    assert(mw_moe_select(score,prob,ids,gate,513,10,1)==-1);
}

static unsigned inside, reads, fail_read, groups;
static uint32_t row_index[16];
static const MwTextModel *model=&mw_text_model;

static int scope(void *ctx,MwPure pure,void *arg)
{
    (void)ctx; assert(!inside);
    inside=1;
    int rc=pure(arg);
    inside=0;
    return rc;
}

static int fetch(void *ctx,uint64_t off,void *dst,uint64_t n)
{
    (void)ctx;
    assert(!inside && n && off+n<=model->file_bytes);
    memset(dst,0,n);
    const MwLayerRoles *l=model->layer;
    uint8_t *p=dst;
    if (off>=model->ple_embd.offset) {
        uint64_t distance=off-model->ple_embd.offset;
        assert(n==90 && !(distance%90) && distance<model->ple_embd.bytes);
        row_index[reads++%16]=distance/90;
        if (fail_read==reads) return 1;
        p[1]=0x3c; p[2]=8; /* IQ4_NL code 8 -> +1 */
    } else if (off>=model->embd.offset && off<model->embd.offset+model->embd.bytes) {
        assert(n==2720);
        p[1]=0x3c; p[2]=1;
    } else if (off==model->output.norm.offset || off==l->ffn.norm.offset ||
               off==model->ple_key_norm.offset || off==model->ple_query_norm.offset ||
               off==model->ple_conv_norm.offset) {
        for (unsigned i=0;i<WIDTH;i++) ((float *)dst)[i]=1;
    } else if (off==model->ple_key.offset) {
        p[1]=0x3c; p[2]=1; /* first stream only */
    } else if (off==model->ple_value.offset) {
        p[2721]=0x3c; p[2722]=1; /* write the second coordinate */
    } else if (off==model->ple_conv.offset) {
        ((float *)dst)[7]=0.125f;
    } else if (off==l->ffn.down.offset || off==l->ffn.up.offset) {
        p[1]=0x28; p[2]=1; /* first coordinate times 1/32 */
    } else if (off==l->ffn.inject.offset) {
        ((float *)dst)[0]=-0.125f;
    } else if (off==l->gate_exps.offset || off==l->up_exps.offset) {
        assert(l->gate_exps.type==12);
        p[1]=0x28; p[4]=1; p[16]=1;
    } else if (off==l->down_exps.offset) {
        assert(l->down_exps.type==7);
        p[1]=0x3c; p[8]=1;
    }
    return 0;
}

/* Keep at most two tiles alive. Run the same matrix entry as the row workers. */
static uint8_t tile[2][MW_TEXT_PACKED_MAX];
static unsigned current;
static const void *borrow(void *ctx,uint64_t off,uint64_t n)
{
    assert(n<=sizeof tile[0] && off<model->ple_embd.offset);
    uint8_t *p=tile[current++%2];
    assert(!fetch(ctx,off,p,n));
    if (off==model->head.offset) { p[1]=0x3c; p[2]=2; }
    return p;
}
static int rows(void *ctx,const struct mw_gguf_matrix *a,const float *x,float *y,float *scratch)
{
    (void)ctx; assert(!inside);
    return mw_gguf_matvec(a,x,y,scratch,256);
}
static int group(void *ctx,const struct mw_gguf_matrix *a,const struct mw_gguf_matrix *b,
                 const float *x,float *y,float *z,float *scratch)
{
    assert(a->data!=b->data);
    groups++;
    return rows(ctx,a,x,y,scratch) || rows(ctx,b,x,z,scratch) || mw_silu_mul(y,z,a->rows);
}

static void components(MwText *t)
{
    /* Independent scalar gates and dilated conv, including all three phases. */
    float cases[]={0,1e-10f,-1e-7f,4,-4};
    for (unsigned i=0;i<5;i++) {
        double s=cases[i], root=sqrt(fmax(1e-6,fabs(s)));
        near_value(mw_ple_gate(s),logistic(s==0 ? 0 : s<0 ? -root : root));
        near_value(mw_hc_injection(s),2*logistic(s/4));
    }
    double mix=0;
    for (int i=0;i<4;i++) {
        t->normed[i*HIDDEN]=i+1;
        t->weights[i*HIDDEN]=i-2;
        t->inject[i]=i-2;
        mix+=(i+1)*logistic(i-2)/4;
    }
    assert(!op_mix(t));
    near_value(t->nx[0],mix);
    t->mo[0]=3;
    assert(!op_residual(t));
    for (int i=0;i<4;i++) near_value(t->streams[i*HIDDEN],6*logistic((i-2)/4.0));
    for (int j=0;j<4;j++) t->craw[j]=(j+1)/16.0f;
    for (int pos=0;pos<14;pos++) {
        t->pos=pos; t->normed[0]=pos+1; t->weights[0]=2; t->streams[0]=0;
        double z=0;
        for (int j=0;j<4 && pos>=j*3;j++) z+=(4-j)*(pos+1-j*3)/16.0;
        assert(!op_ple_conv(t));
        near_value(t->streams[0],2+z*logistic(z));
    }
    /* Only Q/K head 1 is active. Value head 17 must use it in GGUF order.
     * A zero z gate gives half of the normalized state, unlike SiLU. */
    for (int j=0;j<WIDTH;j++) t->craw[4*j+3]=1;
    for (int j=0;j<128;j++) t->sn[j]=1;
    t->qkv[128]=t->qkv[2048+128]=1;
    for (int j=0;j<48;j++) t->qkv[4096+j*128]=1;
    assert(!op_linear(t));
    double v=logistic(1), qk=v*v/(v*v+1e-6), y=qk*v*0.5/sqrt(128);
    for (int j=0;j<48;j++)
        near_value(t->y[j*128],j%16==1 ? y*0.5/sqrt(y*y/128+1e-6) : 0);
    assert(!mw_text_clear(t));
    /* Equal scores at the QSA boundary. Include the oldest value, the
     * incomplete four-token tail and the current value in each KV group. */
    uint16_t *values=t->kv+2*2048*256;
    values[0]=0x4000;
    values[(2048+2045)*256]=0x4400;
    t->v[0]=6; t->v[256]=8;
    for (unsigned pos=2046;pos<2048;pos++) {
        t->pos=pos;
        assert(!op_full(t));
        double count=pos-2045;
        for (int h=0;h<24;h++)
            near_value(t->ao[h*256],(h<12 ? 2+6*count : 4+8*count)/(2*(pos+1)));
    }
    assert(!mw_text_clear(t));
}

int main(void)
{
    assert(mw_numeric_supported());
    blocks();
    MwText t;
    uint64_t n=mw_text_bytes(model,2048,MW_TEXT_PACKED_MAX);
    assert(n && model->file_bytes==111334662144ULL && model->ple_embd.offset==82534523072ULL);
    assert(!mw_text_bytes(model,2049,MW_TEXT_PACKED_MAX));
    MwTextModel bad=*model;
    bad.modulus[1]=0;
    assert(!mw_text_bytes(&bad,2048,MW_TEXT_PACKED_MAX));
    bad=*model; bad.ple_embd.offset++;
    bad.file_bytes=model->ple_embd.offset+model->ple_embd.bytes;
    assert(!mw_text_bytes(&bad,2048,MW_TEXT_PACKED_MAX));
    void *work=aligned_alloc(64,(n+63)&~63ULL);
    assert(work && !mw_text_init(&t,model,2048,work,n,MW_TEXT_PACKED_MAX,fetch,NULL,scope,NULL));
    assert(t.state_bytes==168370240 && t.rec==work);
    components(&t);
    t.borrow=borrow; t.rows=rows; t.group=group;
    /* Both n-grams see the preceding tokens through the current EOS. */
    uint32_t tok[]={13,42,248044,53,61};
    for (unsigned i=0;i<5;i++) {
        t.pos=i;
        assert(!ple(&t,tok[i]));
        uint64_t a=(uint64_t)tok[i]*23703573157769ULL;
        a^=(uint64_t)(i ? tok[i-1] : 248044)*20109073645365ULL;
        uint64_t b=a^((uint64_t)(i>=2 && i!=3 ? tok[i-2] : 248044)*8052911324071ULL);
        assert(row_index[0]==a%20000003 && row_index[15]==300001275+b%20000171);
    }
    assert(reads==80 && !mw_text_clear(&t));
    assert(!t.history[0] && !t.history[1] && !t.ple_state[0]);
    const float *scores=NULL; const uint32_t *routes=NULL;
    fail_read=reads+7;
    assert(mw_text_step(&t,1,&scores,&routes)==MW_TEXT_READ);
    assert(t.failed && !t.pos && !scores && !routes && reads==fail_read);
    assert(mw_text_advance(&t,1,&routes)==MW_TEXT_REFUSED && !mw_text_clear(&t));
    groups=reads=fail_read=0;
    assert(!mw_text_step(&t,123,&scores,&routes));
    assert(t.pos==1 && reads==16 && groups==48*11);
    for (unsigned i=0;i<480;i++) assert(routes[i]==i%10);
    /* Layer 0 has one active FFN among the ten tied experts. Layer 1
     * injects PLE ahead of attention. All other block outputs are zero. */
    double norm=1/sqrt(1.0/HIDDEN+1e-6), low=norm/128;
    double mixed=norm*(logistic(low*logistic(low)/32)+1.5)/4;
    double a=mixed/32, ffn=a*a*logistic(a)/10, sum=0;
    for (int c=0;c<4;c++) {
        double x=1+ffn*(c ? 1 : 2*logistic(-norm/32));
        double q=x/sqrt(x*x/HIDDEN+1e-6);
        double g=c ? 0.5 : logistic(sqrt(q*norm/sqrt(HIDDEN)));
        double conv=g/sqrt(g*g/HIDDEN+1e-6)/8;
        double y=g+(c ? 0 : conv*logistic(conv));
        near_value(t.streams[c*HIDDEN],x);
        near_value(t.streams[c*HIDDEN+1],y);
        sum+=x/sqrt((x*x+y*y)/HIDDEN+1e-6);
    }
    near_value(scores[0],sum/4);
    for (unsigned i=1;i<model->vocab;i++) assert(!scores[i]);
    float saved[WIDTH];
    memcpy(saved,t.streams,sizeof saved);
    assert(!mw_text_clear(&t));
    t.borrow=NULL; t.rows=NULL; t.group=NULL;
    assert(!mw_text_advance(&t,123,&routes));
    assert(reads==32 && !memcmp(saved,t.streams,sizeof saved));
    for (unsigned i=0;i<480;i++) assert(routes[i]==i%10);
    printf("Flash Next synthetic forward passed, workspace %llu, state %llu, groups %u\n",
           (unsigned long long)n,(unsigned long long)t.state_bytes,groups);
    free(work);
    return 0;
}
