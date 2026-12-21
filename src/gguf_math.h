/* Original Apache-2.0 Metalwork GGUF FFN proof ABI: SysV AMD64, little endian.
 * Call mw_numeric_supported first. Valid accessible, disjoint buffers, finite
 * FP32 inputs/intermediates and tested masked round-to-nearest MXCSR with
 * FTZ/DAZ off are caller preconditions, not pointer-memory authentication.
 * No allocation/global scratch. Routing supports up to MW_MOE_MAX experts, k<=64.
 * Shape refusals precede writes; an arithmetic/decode refusal may leave
 * partially written scratch/output, which the consumer must not publish.
 */
#ifndef MW_GGUF_MATH_H
#define MW_GGUF_MATH_H
#include <stdint.h>
#include <stddef.h>
#ifdef MW_FLASH_NEXT
#define MW_MOE_MAX 512u
#else
#define MW_MOE_MAX 256u
#endif
struct mw_gguf_matrix {
    uint64_t type, columns, rows, bytes;
    const void *data;
};
/* Single integer-only shape check for the arithmetic entry and the optional
 * pre-dispatch admission. Does not load any operand. Outputs are private
 * layout temporaries, meaningful only on success. */
static inline int mw_gguf_range_layout(const struct mw_gguf_matrix *m,
        const float *x,float *out,float *scratch,size_t cap,size_t first,
        size_t count,size_t *bn,size_t *stride) {
    size_t block, bb;
    if (!m || !x || !out || !scratch || !m->data || !m->columns ||
        !m->rows || m->columns>16384) return -1;
    switch (m->type) {
    case 0: block=1; bb=4; break;
#ifdef MW_FLASH_NEXT
    case 7: block=32; bb=24; break;
#endif
    case 8: block=32; bb=34; break;
    case 12: block=256; bb=144; break;
    case 13: block=256; bb=176; break;
    case 14: block=256; bb=210; break;
    default: return -1;
    }
    if (m->columns%block || cap<block) return -1;
    size_t row_bytes=m->columns/block*bb;
    if (m->rows>SIZE_MAX/row_bytes || m->bytes!=m->rows*row_bytes ||
        first>m->rows || count>m->rows-first) return -1;
    *bn=block; *stride=row_bytes;
    return 0;
}
int mw_gguf_matvec(const struct mw_gguf_matrix *, const float *x, float *out,
                   float *scratch, size_t capacity);
/* Validate the WHOLE descriptor, then write only [first,first+count) of the
 * full output vector. count==0 performs admission without arithmetic/writes.
 * Concurrent ranges require immutable matrix/x, disjoint output ranges and
 * PRIVATE scratch/FP state. All ranges must drain before input/output reuse.
 * On arithmetic refusal neither partial output nor scratch is publishable. */
int mw_gguf_matvec_range(const struct mw_gguf_matrix *, const float *x,
                         float *out, float *scratch, size_t capacity,
                         size_t first, size_t count);
/* probs/ids/gates have n/n/k/k elements. Stable lower-ID cutoff ties;
 * gates = selected softmax probabilities / selected sum * positive scale.
 */
int mw_moe_select(const float *scores, float *probs, uint32_t *ids,
                  float *gates, size_t n, size_t k, float scale);
int mw_moe_accumulate(float *sum, const float *expert, size_t n, float gate);
int mw_moe_finish(const float *residual, const float *routed,
                  const float *shared, float *out, size_t n, float shared_logit);
#endif
