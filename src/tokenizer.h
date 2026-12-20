/* SPDX-License-Identifier: Apache-2.0
 * Exact prepared Qwen3.5 byte-BPE profile; no allocation, normalization,
 * model state, firmware or I/O. Accessible nonoverlapping caller spans.
 */
#ifndef MW_TOKENIZER_H
#define MW_TOKENIZER_H
#include <stdint.h>
#include <stddef.h>
#define MW_TOK_ABI __attribute__((sysv_abi))
#define MW_TOK_VOCAB 248320u
#define MW_TOK_BASE 248044u
#define MW_TOK_ELIGIBLE 248077u
#define MW_TOK_MERGES 247587u
#define MW_TOK_SLOTS 524288u
#define MW_TOK_INPUT_MAX 32768u
#define MW_TOK_CONTEXT 2048u
/* A private prepared-metadata header, not a model/weight format. The first
 * four section offsets retain the upstream tokenizer blob layout. */
typedef struct { uint32_t first,last,flags,reserved; } MwTokenRange;
typedef struct { uint64_t key;uint32_t merged,rank; } MwTokenMerge;
typedef struct {
    const uint32_t *byte_to_token,*offsets;
    const uint8_t *pool,*types;
    const MwTokenMerge *merges;
    const MwTokenRange *ranges;
    uint64_t pool_bytes,blob_bytes;
    uint32_t range_count;
} MwTokenizer;
typedef struct {
    uint32_t scratch[MW_TOK_INPUT_MAX],ids[MW_TOK_CONTEXT];
    uint32_t count,capacity;
} MwTokenWork;
enum { MW_TOK_OK=0,MW_TOK_REFUSED=-1,MW_TOK_DATA=-2,MW_TOK_UTF8=-3,MW_TOK_LIMIT=-4 };
/* Admission checks the linked metadata's own exact extents/shape once. Caller
 * separately binds complete prepared-data/image identity to the model. */
int MW_TOK_ABI mw_tokenizer_open(const void *blob,uint64_t bytes,MwTokenizer *out);
/* Validate the WHOLE UTF8 span before merging. No automatic BOS/EOS/template.
 * parse_special0 recognizes USER_DEFINED only;1 recognizes CONTROL too.
 * On any failure work.count=0; scratch/ids may be modified but no prefix is
 * published. capacity1..MW_TOK_CONTEXT. Complete prompt admission precedes model steps. */
int MW_TOK_ABI mw_tokenizer_encode(const MwTokenizer *,const void *text,uint64_t bytes,
                                  unsigned parse_special,MwTokenWork *work);
/* Raw bytes may contain NUL or incomplete UTF8. They are not C strings.
 * CONTROL is empty when special0, USER_DEFINED is literal in either mode;
 * UNUSED is empty. Outputs published only on success. */
int MW_TOK_ABI mw_tokenizer_piece(const MwTokenizer *,uint32_t id,unsigned special,
                                 const uint8_t **piece,uint32_t *bytes);
/* Narrow adapted MIT assembly leaf: one pre-tokenized byte piece. scratch
 * has one u32 per byte; return actual merged count, or a negative refusal.
 * No output truncation, syscall, g_ctx or implicit pre-tokenizer. */
int64_t MW_TOK_ABI mw_bpe_piece(const uint32_t *byte_map,const MwTokenMerge *table,
                               const uint8_t *text,uint64_t bytes,uint32_t *scratch,uint64_t slots);
#endif
