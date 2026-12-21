/* SPDX-License-Identifier: Apache-2.0
 * Hosted checking entries, SysV AMD64. First require mw_numeric_supported().
 * Accessible, correctly sized DISJOINT buffers, finite data/intermediates,
 * masked FP exceptions/RNE/FTZ=DAZ=0 are caller duties. No allocations,
 * persistent scratch, implicit state reset or firmware/thread setup.
 * Shape/scalar refusals return -1; arithmetic refusal -2 can leave workspace
 * or preceding output heads changed. A token driver must not publish them.
 */
#ifndef MW_TEXT_MATH_H
#define MW_TEXT_MATH_H
#include <stddef.h>
#include <stdint.h>
#define MW_CONTEXT_MAX 2048u
/* qk=[Q heads*128 | K heads*128], positive physical heads<=64.
 * Normalize each physical vector ONCE with eps inside the L2 denominator.
 * Q has a further 1/sqrt(128) scale. eps/128 must be representable >0. */
int mw_gdn_normalize(float *qk, size_t physical_heads, float eps);
/* alpha and b are distinct in/out arrays of heads<=64. Returns decay in
 * alpha and sigmoid(beta) in b. Stored negative_a is ALREADY -exp(A_log).
 * Named FP32 boundaries: t=alpha+dt; softplus(t); g=negative_a*softplus;
 * decay=exp(g). Do not exponentiate negative_a a second time. */
int mw_gdn_parameters(float *alpha, float *b, const float *negative_a,
                      const float *dt, size_t heads);
/* RNE F32->F16 cache storage. Finite |x|<=65504, positive n<=16384.
 * Invalid data/shape refuses before writing. */
int mw_cache_half(const float *src, uint16_t *dst, size_t n);
typedef struct {
    uint64_t nq, nkv, dim, positions, capacity;
    const float *q;             /* [nq,dim] */
    const uint16_t *k, *v;      /* [nkv,capacity,dim], current entry rounded */
    float *out;                /* [nq,dim] */
    float *scratch;             /* positions scores, then dim decoded K */
    uint64_t scratch_floats;
    float scale;
} MwAttention;
/* nq<=32, nq divisible by nkv, dim positive multiple8<=256,
 * 1<=positions<=capacity<=MW_CONTEXT_MAX. Q head h uses KV h/(nq/nkv).
 * Scores round to F32; weighted values accumulate in F64 then round to F32.
 * This profile is explicit, not universal ggml bit equality. */
int mw_gqa_attention(const MwAttention *a);
#ifdef MW_FLASH_NEXT
/* One 160-element table row. Five IQ4_NL blocks, no alignment or padding. */
int mw_ple_decode(const uint8_t row[90], float out[160]);
float mw_ple_gate(float scaled_dot);
float mw_hc_injection(float logit);
#endif
#endif
