/* Original Metalwork first-proof ABI; SysV AMD64, little endian, serialized.
 * Call mw_numeric_supported() before ALL entries below; no ISA fallback.
 * No global scratch or allocations. Valid accessible, disjoint buffers are
 * caller preconditions, not something a native pointer API can authenticate.
 */
#ifndef MW_NUMERIC_H
#define MW_NUMERIC_H
#include <stddef.h>
#include <stdint.h>
int mw_numeric_supported(void);
/* Exact ONE source block, not a tensor/row importer. Types: 8=Q8_0 (34B/32
 * floats), 12=Q4_K (144B/256), 13=Q5_K (176B/256), 14=Q6_K (210B/256).
 * dst capacity >= block length; no alignment requirement. Return 0, -1 for
 * invalid pointer/shape/type, -2 for nonfinite binary16 scale. No writes on
 * refusal. Half scales may be signed or subnormal. Source/dst cannot overlap.
 */
int mw_decode_block(uint32_t type, const void *src, size_t source_bytes,
                    float *dst, size_t float_capacity);
/* Finite FP32 activations/weights; n accessible elements, unaligned allowed.
 * n=0 permits NULL pointers. IEEE round-to-nearest, FTZ/DAZ off are the tested
 * environment. Explicit multiply/add, not FMA. Scalar and vector reduction
 * orders differ: compare an absolute forward-error bound using sum |a_i b_i|,
 * not bit equality or only relative error to the (possibly cancelled) result.
 * No promise for arbitrary overflow, nonfinite input or caller MXCSR changes.
 */
float mw_dot_scalar(const float *a, const float *b, size_t n);
float mw_dot_avx2(const float *a, const float *b, size_t n);
#endif
