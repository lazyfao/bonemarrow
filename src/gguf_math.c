/* Original Metalwork code, Apache-2.0. GGUF interleaved blocks, not ASMBIN
 * split rows. Reuse qualified numerical/nonlinear entries; no libm/allocator.
 */
#include "gguf_math.h"
#include "numeric.h"
#include <math.h>
#include <string.h>
extern int mw_softmax(float *, size_t);
extern int mw_sigmoid_mul(float *, const float *, size_t);
/* Private numeric-object link seam, not another public raw-pointer API.
 * This caller has validated format, row/block extent and scratch capacity. */
extern int mw_quant_row_dot(uint32_t, const void *, const float *, size_t,
                            float *, double *);
#ifdef MW_FLASH_NEXT
#include <immintrin.h>
/* Q5_1: two half scalars, one high bit per weight, then low nibbles
 * paired across the two halves. Preserve the other formats' dot order. */
__attribute__((target("avx2,f16c")))
static int q51_row(const unsigned char *p,const float *x,size_t n,float *scratch,double *sum) {
    const __m256i shift = _mm256_setr_epi32(0,1,2,3,4,5,6,7);
    for (size_t b=0;b<n;b+=32,p+=24) {
        float d=_cvtsh_ss(p[0] | (p[1]<<8)), m=_cvtsh_ss(p[2] | (p[3]<<8));
        if (!isfinite(d) || !isfinite(m)) return -2;
        for (unsigned i=0;i<4;i++) {
            __m128i bytes=_mm_loadl_epi64((const __m128i *)(p+8+8*(i&1)));
            __m256i q=_mm256_cvtepu8_epi32(bytes);
            if (i>=2) q=_mm256_srli_epi32(q,4);
            __m256i h=_mm256_srlv_epi32(_mm256_set1_epi32(p[4+i]<<4),shift);
            q=_mm256_or_si256(_mm256_and_si256(q,_mm256_set1_epi32(15)),
                              _mm256_and_si256(h,_mm256_set1_epi32(16)));
            __m256 y=_mm256_mul_ps(_mm256_cvtepi32_ps(q),_mm256_set1_ps(d));
            _mm256_storeu_ps(scratch+8*i,_mm256_add_ps(y,_mm256_set1_ps(m)));
        }
        *sum+=mw_dot_avx2(scratch,x+b,32);
    }
    return 0;
}
#endif
int mw_gguf_matvec_range(const struct mw_gguf_matrix *m, const float *x,
                         float *out, float *scratch, size_t cap,
                         size_t first, size_t count) {
    size_t bn, stride;
    if (mw_gguf_range_layout(m,x,out,scratch,cap,first,count,&bn,&stride)) return -1;
    const unsigned char *data=m->data;
    for (size_t row=first; row<first+count; ++row) {
        double sum=0;
        if (!m->type) {
            sum=mw_dot_avx2((const float *)(data+row*stride),x,m->columns);
#ifdef MW_FLASH_NEXT
        } else if (m->type==7) {
            if (q51_row(data+row*stride,x,m->columns,scratch,&sum)) return -2;
#endif
        } else {
            int e=mw_quant_row_dot((uint32_t)m->type,data+row*stride,x,
                                   m->columns/bn,scratch,&sum);
            if (e) return e;
        }
        out[row]=(float)sum;
        if (!isfinite(out[row])) return -2;
    }
    return 0;
}
int mw_gguf_matvec(const struct mw_gguf_matrix *m, const float *x, float *out,
                   float *scratch, size_t cap) {
    if (!m) return -1;
    return mw_gguf_matvec_range(m,x,out,scratch,cap,0,m->rows);
}
int mw_moe_select(const float *scores, float *p, uint32_t *ids, float *g,
                  size_t n, size_t k, float scale) {
    if (!scores || !p || !ids || !g || !n || n>MW_MOE_MAX || !k || k>n || k>64 ||
        !isfinite(scale) || scale<=0) return -1;
    for (size_t i=0;i<n;++i) if (!isfinite(scores[i])) return -2;
    memcpy(p,scores,n*sizeof(float));
    if (mw_softmax(p,n)) return -2;
    unsigned char chosen[MW_MOE_MAX]={0};
    double sum=0;
    for (size_t j=0;j<k;++j) {
        size_t best=n;
        for (size_t i=0;i<n;++i)
            if (!chosen[i] && (best==n || p[i]>p[best])) best=i;
        if (best==n || !isfinite(p[best]) || p[best]<0) return -2;
        ids[j]=(uint32_t)best; chosen[best]=1; sum+=p[best];
    }
    if (!(sum>0) || !isfinite(sum)) return -2;
    for (size_t j=0;j<k;++j) {
        g[j]=(float)((double)p[ids[j]]/sum*scale);
        if (!isfinite(g[j])) return -2;
    }
    return 0;
}
int mw_moe_accumulate(float *sum, const float *x, size_t n, float gate) {
    if (!sum || !x || !n || n>16384 || !isfinite(gate)) return -1;
    for (size_t i=0;i<n;++i) {
        sum[i]+=x[i]*gate;
        if (!isfinite(sum[i])) return -2;
    }
    return 0;
}
int mw_moe_finish(const float *r, const float *m, const float *s,
                  float *out, size_t n, float logit) {
    if (!r || !m || !s || !out || !n || n>16384 || !isfinite(logit)) return -1;
    float gates[8], ones[8];
    for (size_t i=0;i<8;++i) {gates[i]=logit;ones[i]=1;}
    if (mw_sigmoid_mul(ones,gates,8)) return -2;
    for (size_t i=0;i<n;++i) {
        out[i]=r[i]+(m[i]+s[i]*ones[0]);
        if (!isfinite(out[i])) return -2;
    }
    return 0;
}
