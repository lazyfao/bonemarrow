/* SPDX-License-Identifier: Apache-2.0
 * Post-EBS Q35 xAPIC only. Each CPU uses its own IDT and one-shot timer.
 * The timer is the only intended interrupt. TPR masks ordinary device IRQs.
 * Leave faults fail-closed. Never enter from a vector scope or with IF set.
 */
#ifndef MW_LOCAL_IDLE_H
#define MW_LOCAL_IDLE_H
#include <stdint.h>
typedef struct __attribute__((may_alias)) {
    uint16_t low,cs;
    uint8_t ist,flags;
    uint16_t mid;
    uint32_t high,reserved;
} MwGate;
_Static_assert(sizeof(MwGate)==16,"x64 IDT");
__attribute__((naked)) static void idle_return(void){__asm__("iretq");}
__attribute__((naked)) static void idle_fault(void){__asm__("cli; 1: hlt; jmp 1b");}
static inline void mw_idle_setup(MwGate gates[256],uintptr_t base){
    uint16_t cs;
    __asm__ volatile("mov %%cs,%0":"=r"(cs));
    for(unsigned i=0;i<256;i++){
        uintptr_t h=(uintptr_t)((i==0xf1||i==0xff)?idle_return:idle_fault);
        gates[i]=(MwGate){h,cs,0,0x8e,h>>16,h>>32,0};
    }
    struct __attribute__((packed)) {uint16_t size;uintptr_t base;} idtr={4095,(uintptr_t)gates};
    __asm__ volatile("lidt %0"::"m"(idtr):"memory");
    volatile uint32_t *a=(volatile uint32_t*)base;
    a[0x80/4]=0xe0;
    for(unsigned off=0x320;off<=0x370;off+=16)
        a[off/4]|=1u<<16; /* mask local sources, including ExtINT */
    a[0xf0/4]=0x1ff;              /* software enable, spurious vector 255 */
    a[0x380/4]=0;
    a[0x3e0/4]=3;                /* divide by 16 */
    a[0x320/4]=0xf1;
}
static inline void mw_idle_wait(uintptr_t base){
    volatile uint32_t *a=(volatile uint32_t*)base;
    a[0x380/4]=500000; /* about 8 ms with the Q35 1 GHz APIC clock */
    __asm__ volatile("sti; hlt; cli":::"memory");
    a[0x380/4]=0;
    if(a[0x170/4]&(1u<<17))a[0xb0/4]=0; /* ISR bit for 0xf1, never spurious */
}
#endif
