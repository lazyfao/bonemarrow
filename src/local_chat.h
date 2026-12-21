/* SPDX-License-Identifier: Apache-2.0 */
#ifndef MW_LOCAL_CHAT_H
#define MW_LOCAL_CHAT_H
#include <stdint.h>

#ifdef MW_FLASH_NEXT
#define MW_REPLY_MAX 128u
#else
#define MW_REPLY_MAX 512u
#endif
#ifdef MW_STREAM122
#define MW_CHAT_SLOTS 6400
#else
#define MW_CHAT_SLOTS 2048
#endif
#define MW_CHAT_LIMIT MW_REPLY_MAX /* per answer only */
/* A token contributes <=128 bytes, each tab expands to at most four cells.
 * A frame costs multiple positions, enough for role rows and placeholders.
 * Keep the scrollback outside the size-limited EFI image. */
typedef struct {
    uint8_t bytes[2048*512],roles[2048*132];
    unsigned offsets[2048*132+1];
} MwChatLog;
#ifdef MW_CHAT_TEST_CLOCK
uint64_t mw_chat_ticks(void);
#else
static inline uint64_t mw_chat_ticks(void){
    uint32_t lo,hi;
    __asm__ volatile("lfence; rdtsc; lfence":"=a"(lo),"=d"(hi)::"memory");
    return (uint64_t)hi<<32|lo;
}
#endif
void mw_chat_start(MwChatLog *,unsigned ram_mib,uint64_t tsc_hz);
#ifdef MW_EFI_STREAM
void mw_chat_capacity(uint64_t available_mib,unsigned slots);
void mw_chat_reader(unsigned mode,const uint64_t *sample_ticks);
void mw_chat_failure(const uint16_t *stage,uint64_t status);
void mw_chat_cpus(unsigned observed,unsigned enabled,int async_team);
#endif
void mw_chat_stats(unsigned slots,uint64_t hits,uint64_t misses,
                   uint64_t turn_weight_bytes,uint64_t turn_read_ticks);
void mw_chat_cancel(void);
void mw_chat_bound(unsigned limit);
int mw_screen_stop(void);
void mw_screen_wait(void);
enum { INTERRUPTED=2 };

enum { MW_WIDTH=1024, MW_HEIGHT=768 };
/* Q35 stdvga and i8042. Only prepare may call firmware. */
int mw_screen_prepare(void *boot_services);
int mw_screen_start(void);
void mw_screen_copy(const uint32_t *pixels, unsigned first, unsigned end);
enum { LEFT=128, RIGHT, HOME, END, DELETE_KEY, PGUP, PGDN, HELP, WORD, BAD_KEY };
int mw_screen_key(void);
void mw_screen_drain(void);
#if defined(MW_LOCAL_CHECK) || defined(MW_LOCAL_FIXTURE)
void mw_screen_event(const char *name, unsigned pos, unsigned left);
#else
#define mw_screen_event(name,pos,left) ((void)0)
#endif
void mw_chat_event(const char *name);

/* One BSP-owned editor. Stream data has no route to command dispatch. */
void mw_chat_boot(const char *stage, unsigned percent);
int mw_chat_read(uint8_t line[256], uint32_t *n, unsigned pos, unsigned left);
enum { CLEARED, INVALID, FULL, LIMIT };
void mw_chat_notice(unsigned reason);
void mw_chat_accept(unsigned count);
void mw_chat_prompt(unsigned pos);
void mw_chat_piece(const uint8_t *data, unsigned n, unsigned pos, unsigned left);
void mw_chat_end(unsigned stopped, unsigned pos, unsigned left);
void mw_chat_error(unsigned code);
#endif
