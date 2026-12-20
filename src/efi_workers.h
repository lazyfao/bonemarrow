/* SPDX-License-Identifier: Apache-2.0 */
#ifndef MW_EFI_WORKERS_H
#define MW_EFI_WORKERS_H
#include "efi_firmware.h"
#include "stream_read.h"

int mw_cpu_ready(void);
int mw_scoped(MwPure,void *);
/* One BSP-owned team. Open before sizing cache. Begin/end surround one
 * reply, including cancellation and errors. Close before returning to EFI. */
U mw_workers_open(Services *);
const uint16_t *mw_workers_stage(void);
U mw_workers_begin(void);
U mw_workers_end(void);
U mw_workers_close(void);
int mw_workers_async(void);
U mw_workers_error(void);
unsigned mw_workers_enabled(void);
unsigned mw_workers_observed(void);
int MW_ABI mw_workers_rows(void *,const struct mw_gguf_matrix *,const float *,float *,float *);
int MW_ABI mw_workers_group(void *,const struct mw_gguf_matrix *,const struct mw_gguf_matrix *,
                            const float *,float *,float *,float *);
int MW_ABI mw_workers_hash(void *,const MwStreamHash *,U);
#endif
