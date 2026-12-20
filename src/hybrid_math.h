/* SPDX-License-Identifier: Apache-2.0 */
#ifndef METALWORK_HYBRID_MATH_H
#define METALWORK_HYBRID_MATH_H
#include <stdint.h>
/* SysV AMD64, not Microsoft/EFI ABI. First check mw_numeric_supported().
 * All arrays accessible to their declared length, mutually disjoint; x/dst and
 * S are explicitly in-place. Finite intermediates, masked exceptions/RNE and
 * FTZ=DAZ=0 are caller preconditions. Not a raw-pointer memory-safety boundary.
 * Return0 success/-1 rejected pointer/count/scalar BEFORE any write. */
int mw_conv4_step(float *x, float *state, const float *tap_major_weights, uint64_t n);
/* ONE128-wide head; S is key-major128x128; q,k are already normalized/scaled.
 * out and scratch each128 floats. Finite dec,beta in[0,1]. No reset/position,
 * head sharing, allocation or global state is hidden in this function. */
int mw_deltanet_head(float *S, const float *q, const float *k, const float *v,
                     float *out, float *scratch, float dec, float beta);
/* Approximate sigmoid: exp(-abs(gate)) is flushed below -87.33654, even with
 * FTZ=DAZ=0. Negative gates beyond that cutoff produce zero; large dst may
 * amplify the difference from libm. Success is not a universal error bound. */
int mw_sigmoid_mul(float *dst, const float *gate, uint64_t n);
#endif
