/* SPDX-License-Identifier: Apache-2.0
 * Metalwork's checked SysV AMD64 adapter to selected MIT llm.asm kernels.
 * Caller MUST first obtain mw_numeric_supported()!=0 (numeric.h). No fallback.
 * Only these six dense entries are exposed. Return 0 or -1 (shape/scalar/null
 * refusal before writes). Valid accessible buffers and documented aliasing are
 * caller duties; this is not a memory-safety or nonfinite-data scanner.
 * Unaligned buffers supported. FP32 data must be finite, with finite reduction
 * and output intermediates; FP64 inv_freq must be in [0,1]. MXCSR: nearest-even,
 * FTZ=DAZ=0 and masked FP exceptions. No allocations, mutable global scratch,
 * thread or firmware setup. RMS squares and softmax sums accumulate in FP64;
 * scale/output remain FP32, not universal correctly-rounded libm.
 */
#ifndef MW_DENSE_MATH_H
#define MW_DENSE_MATH_H
#include <stddef.h>
#include <stdint.h>
/* All buffers disjoint, except out==x is allowed. Positive n multiple of32.
 * eps is finite>0; out[i]=x[i]*w[i]/sqrt(sum(x*x)/n+eps). */
int mw_rmsnorm(float *out, const float *x, const float *w, size_t n, float eps);
/* n>=1. In-place stable softmax, no -inf masking. Imported exp deliberately
 * flushes arguments below -87.33654 to zero (not full libm subnormal fidelity). */
int mw_softmax(float *inout, size_t n);
/* Distinct arrays; n positive multiple8. gate=approx_SiLU(gate)*up.
 * exp(-abs(gate)) is flushed below -87.33654, also on this entry. For example
 * gate=-88,up=2^126 yields signed zero rather than the libm value ~-45.326.
 * Caller must accept that approximation; large multipliers amplify it. */
int mw_silu_mul(float *gate, const float *up, size_t n);
/* head_dim positive multiple16; out contains head_dim/2 doubles.
 * finite theta>=1. inv_freq[i]=theta^(-2*i/head_dim). */
int mw_rope_init(double *out, size_t head_dim, float theta);
/* Disjoint arrays, half_dim>=1; position<=10000000. out lengths half_dim. */
int mw_rope_cs(float *cos_out, float *sin_out, const double *inv_freq,
               size_t half_dim, uint64_t position);
/* vec=[heads,head_dim], cos/sin=[head_dim/2], disjoint from vec and each other.
 * heads>=1, head_dim positive multiple16, checked product. NeoX split-half. */
int mw_rope_apply(float *vec, const float *cos, const float *sin,
                  size_t heads, size_t head_dim);
#endif
