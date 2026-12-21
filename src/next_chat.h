/* SPDX-License-Identifier: Apache-2.0 */
#ifndef MW_NEXT_CHAT_H
#define MW_NEXT_CHAT_H
#include "tokenizer.h"

#ifdef MW_FLASH_NEXT
enum {
    MW_NEXT_END_OF_TEXT = 248044,
    MW_NEXT_IM_START = 248045,
    MW_NEXT_IM_END = 248046,
    MW_NEXT_THINK = 248068,
    MW_NEXT_THINK_END = 248069
};
static const uint32_t mw_next_stops[] = {MW_NEXT_IM_END, MW_NEXT_END_OF_TEXT};
enum { MW_NEXT_STOP_COUNT = sizeof mw_next_stops / sizeof *mw_next_stops };

/* Text-only template with enable_thinking=false and preserve_thinking=true.
 * has_history means a previous assistant frame is still open in model state.
 * Existing reply IDs remain in place. A new turn starts by closing that frame. */
int MW_TOK_ABI mw_next_chat_encode(const MwTokenizer *, const uint8_t *line,
                                  unsigned bytes, unsigned has_history, MwTokenWork *);
#endif
#endif
