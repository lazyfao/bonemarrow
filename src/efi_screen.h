/* SPDX-License-Identifier: Apache-2.0
 * The console's display and keyboard through firmware that stays in charge:
 * Graphics Output Blt and Simple Text Input. No framebuffer address, PCI
 * device, interrupt or keyboard controller is touched.
 */
#ifndef MW_EFI_SCREEN_H
#define MW_EFI_SCREEN_H
#include "efi_firmware.h"
/* The editor types /quit for itself after this long without a key. */
#ifndef MW_IDLE_SECONDS
#define MW_IDLE_SECONDS 900u
#endif
/* Uses the console's current mode when it is at least 1024x768, otherwise
 * selects one that is. The picture is centred. 0, or -1 with nothing changed. */
int mw_efi_screen_open(System *);
/* Restore the firmware's mode and clear its text console. Safe to repeat. */
void mw_efi_screen_close(void);
/* The session ended because nobody typed. */
int mw_efi_screen_expired(void);
U mw_efi_screen_error(void);
#endif
