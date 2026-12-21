/* SPDX-License-Identifier: Apache-2.0 */
#include "next_chat.h"
#include "text_cycle_probe.h"

static MwTokenizer codec;
#define EXPORT __attribute__((visibility("default")))

EXPORT int open_codec(const void *blob,uint64_t size){
    return mw_tokenizer_open(blob,size,&codec);
}
EXPORT int encode(const uint8_t *text,uint64_t size,unsigned flag,MwTokenWork *work){
    return mw_tokenizer_encode(&codec,text,size,flag,work);
}
EXPORT int chat(const uint8_t *text,unsigned size,unsigned history,MwTokenWork *work){
    return mw_next_chat_encode(&codec,text,size,history,work);
}
EXPORT int piece(uint32_t id,unsigned special,const uint8_t **data,uint32_t *size){
    return mw_tokenizer_piece(&codec,id,special,data,size);
}
EXPORT int choose(const float *scores,uint32_t result[2]){
    MwCycleChoice choice;
    int rc=mw_cycle_choose(scores,MW_TOK_VOCAB,MW_TOK_ELIGIBLE,
                           mw_next_stops,MW_NEXT_STOP_COUNT,&choice);
    if(!rc){
        result[0]=choice.token;
        result[1]=choice.eog;
    }
    return rc;
}
