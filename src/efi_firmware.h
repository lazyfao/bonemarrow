/* SPDX-License-Identifier: Apache-2.0
 * x64 UEFI 2.x table and protocol layouts used by the returning profile.
 * Only standard interfaces: boot services, text console, Graphics Output and
 * Block I/O. No chipset, PCI or controller access. Firmware keeps ownership.
 */
#ifndef MW_EFI_FIRMWARE_H
#define MW_EFI_FIRMWARE_H
#include "efi_disk_reader.h"
typedef uint64_t U;
typedef struct Console Console;
struct Console {
    U (MW_EFI *reset)(Console*,uint8_t);
    U (MW_EFI *text)(Console*,const uint16_t*);
    U pad[4];
    U (MW_EFI *clear)(Console*);
};
typedef struct { uint16_t scan,ch; } MwEfiKey;
typedef struct Keyboard Keyboard;
struct Keyboard {
    U (MW_EFI *reset)(Keyboard*,uint8_t);
    U (MW_EFI *read)(Keyboard*,MwEfiKey*);
    void *wait;
};
typedef struct { uint32_t version,w,h,format,mask[4],stride; } MwGopInfo;
typedef struct { uint32_t count,index; MwGopInfo *info; U size,base,bytes; } MwGopMode;
typedef struct Gop Gop;
struct Gop {
    U (MW_EFI *query)(Gop*,uint32_t,U*,MwGopInfo**);
    U (MW_EFI *set)(Gop*,uint32_t);
    /* buffer, operation (0 fill, 2 buffer to video), source x y, destination x y, width, height, delta */
    U (MW_EFI *blt)(Gop*,const uint32_t*,uint32_t,U,U,U,U,U,U,U);
    MwGopMode *mode;
};
typedef struct {
    U pad[5];
    U (MW_EFI *pages)(uint32_t,uint32_t,U,U*);
    U (MW_EFI *free_pages)(U,U);
    U (MW_EFI *map)(U*,void*,U*,U*,uint32_t*);
    U pool;
    U (MW_EFI *release)(void*);
    U (MW_EFI *create)(uint32_t,U,void*,void*,void**);
    U timer;
    U (MW_EFI *wait)(U,void**,U*);
    U signal;
    U (MW_EFI *close)(void*);
    U (MW_EFI *check)(void*);
    U gap1[3];
    U (MW_EFI *handle)(void*,const MwEfiGuid*,void**);
    U gap2[11];
    U (MW_EFI *stall)(U);
    U (MW_EFI *watch)(U,U,U,const uint16_t*);
    U gap3[6];
    U (MW_EFI *locate)(uint32_t,const MwEfiGuid*,void*,U*,void***);
    U (MW_EFI *protocol)(const MwEfiGuid*,void*,void**);
} Services;
typedef struct { U pad[6]; Keyboard *in; U out_handle; Console *out; U gap[3]; Services *boot; } System;
_Static_assert(offsetof(System,in)==48 && offsetof(System,out)==64 && offsetof(System,boot)==96 &&
               offsetof(Console,text)==8 && offsetof(Console,clear)==48 && offsetof(Keyboard,read)==8 &&
               offsetof(Services,pages)==40 && offsetof(Services,free_pages)==48 &&
               offsetof(Services,map)==56 && offsetof(Services,create)==80 && offsetof(Services,wait)==96 &&
               offsetof(Services,close)==112 && offsetof(Services,check)==120 && offsetof(Services,release)==72 && offsetof(Services,handle)==152 &&
               offsetof(Services,stall)==248 && offsetof(Services,watch)==256 &&
               offsetof(Services,locate)==312 && offsetof(Services,protocol)==320 &&
               offsetof(Gop,mode)==24 && offsetof(MwGopMode,base)==24 && sizeof(MwGopInfo)==36,"x64 UEFI");
#define MW_EFI_NOT_READY MW_EFI_ERROR(6)
/* Five minutes, the firmware's own default. Re-armed at progress points and
 * while the editor waits. Never disabled: a hang returns control. */
#define MW_WATCHDOG_SECONDS 300u
#endif
