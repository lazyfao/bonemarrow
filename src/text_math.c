/* SPDX-License-Identifier: Apache-2.0 */
#include "text_math.h"
#include "dense_math.h"
#include "numeric.h"
#include <immintrin.h>
#include <math.h>
extern double exp_f64(double x);
extern double log_f64(double x);

/* The imported scalar exp constructs exponent bits and is not range-safe.
 * Callers here supply finite arguments <=20: nonpositive for sigmoid/decay,
 * and up to20 for softplus. Below -700 the eventual F32 sigmoid/decay is
 * zero; even FLT_MAX times the softplus tail rounds to zero.
 */
static double exp_model_argument(double x) {
    return exp_f64(x < -700.0 ? -700.0 : x);
}
static float sigmoid(float x) {
    double e=exp_model_argument(x>=0 ? -(double)x : (double)x);
    return (float)(x>=0 ? 1.0/(1.0+e) : e/(1.0+e));
}
#ifdef MW_FLASH_NEXT
int mw_ple_decode(const uint8_t row[90], float out[160]) {
    static const int8_t levels[16]={-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
    for (unsigned b=0;b<5;b++,row+=18,out+=32) {
        float d=_cvtsh_ss(row[0] | (row[1]<<8));
        if (!isfinite(d)) return -2;
        for (unsigned i=0;i<16;i++) {
            out[i]=d*levels[row[2+i]&15];
            out[16+i]=d*levels[row[2+i]>>4];
        }
    }
    return 0;
}
float mw_ple_gate(float s) {
    if (!isfinite(s)) return s;
    if (!s) return 0.5f;
    float mag=s<0 ? -s : s;
    float root=_mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(mag<1e-6f ? 1e-6f : mag)));
    return sigmoid(s<0 ? -root : root);
}
float mw_hc_injection(float logit) {
    return 2.0f*sigmoid(logit*0.25f);
}
#endif
static float softplus(float t) {
    if (t>20.0f) return t;
    double e=exp_model_argument((double)t);
    /* log(1+e) would cancel a tiny e before a large negative_a amplifies it.
     * The four-term log1p series here has error <2e-21 at e=1e-4. */
    double s=e<1e-4 ? e*(1.0-e/2.0+e*e/3.0-e*e*e/4.0) : log_f64(1.0+e);
    return (float)s;
}
int mw_gdn_parameters(float *alpha, float *b, const float *negative_a,
                      const float *dt, size_t heads) {
    if (!alpha || !b || !negative_a || !dt || !heads || heads>64) return -1;
    float decay[64], beta[64];
    for (size_t h=0;h<heads;h++) {
        if (!isfinite(alpha[h]) || !isfinite(b[h]) || !isfinite(dt[h]) ||
            !isfinite(negative_a[h]) || negative_a[h]>0) return -1;
        float t=alpha[h]+dt[h];
        if (!isfinite(t)) return -2;
        float s=softplus(t), g=negative_a[h]*s;
        if (!isfinite(s) || !isfinite(g)) return -2;
        decay[h]=(float)exp_model_argument((double)g); beta[h]=sigmoid(b[h]);
        if (!isfinite(decay[h]) || !isfinite(beta[h])) return -2;
    }
    for (size_t h=0;h<heads;h++) { alpha[h]=decay[h]; b[h]=beta[h]; }
    return 0;
}
int mw_gdn_normalize(float *qk, size_t heads, float eps) {
    float re=eps/128.0f;
    if (!qk || !heads || heads>64 || !isfinite(eps) || eps<=0 || re<=0) return -1;
    float ones[128];
    for (size_t i=0;i<128;i++) ones[i]=1.0f;
    const float inv=0.08838834764831844055f;
    for (size_t h=0;h<2*heads;h++) {
        float *x=qk+h*128;
        int rc=mw_rmsnorm(x,x,ones,128,re);
        if (rc) return rc;
        for (size_t i=0;i<128;i++) {
            x[i]=x[i]*inv;
            if (h<heads) x[i]=x[i]*inv;
        }
    }
    return 0;
}
int mw_cache_half(const float *src, uint16_t *dst, size_t n) {
    if (!src || !dst || !n || n>16384) return -1;
    for (size_t i=0;i<n;i++) if (!isfinite(src[i]) || fabsf(src[i])>65504.0f) return -1;
    for (size_t i=0;i<n;i++) dst[i]=(uint16_t)_cvtss_sh(src[i],0);
    return 0;
}
int mw_gqa_attention(const MwAttention *a) {
    if (!a || !a->q || !a->k || !a->v || !a->out || !a->scratch ||
        !a->nq || a->nq>32 || !a->nkv || a->nkv>a->nq || a->nq%a->nkv ||
        !a->dim || a->dim>256 || a->dim%8 || !a->positions ||
        a->positions>a->capacity || a->capacity>MW_CONTEXT_MAX ||
        a->scratch_floats<a->positions+a->dim || !isfinite(a->scale) || a->scale<=0)
        return -1;
    float *scores=a->scratch, *decoded=scores+a->positions;
    for (size_t h=0;h<a->nq;h++) {
        size_t kh=h/(a->nq/a->nkv);
        const uint16_t *keys=a->k+kh*a->capacity*a->dim;
        const uint16_t *values=a->v+kh*a->capacity*a->dim;
        for (size_t p=0;p<a->positions;p++) {
            for (size_t j=0;j<a->dim;j++) decoded[j]=_cvtsh_ss(keys[p*a->dim+j]);
            scores[p]=mw_dot_avx2(a->q+h*a->dim,decoded,a->dim)*a->scale;
            if (!isfinite(scores[p])) return -2;
        }
        if (mw_softmax(scores,a->positions)) return -2;
        for (size_t j=0;j<a->dim;j++) {
            double sum=0;
            for (size_t p=0;p<a->positions;p++) sum+=(double)scores[p]*_cvtsh_ss(values[p*a->dim+j]);
            if (!isfinite(sum)) return -2;
            a->out[h*a->dim+j]=(float)sum;
            if (!isfinite(a->out[h*a->dim+j])) return -2;
        }
    }
    return 0;
}
