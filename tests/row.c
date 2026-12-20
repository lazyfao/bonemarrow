/* SPDX-License-Identifier: Apache-2.0 */
#include <stdint.h>
#include <stddef.h>
extern int mw_quant_row_dot(uint32_t, const void *, const float *, size_t, float *, double *);
int row(uint32_t q, const void *bytes, const float *x, size_t n, float *scratch, double *sum) {
    return mw_quant_row_dot(q, bytes, x, n, scratch, sum);
}
