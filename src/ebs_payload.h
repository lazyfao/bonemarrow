/* SPDX-License-Identifier: Apache-2.0
 * Disposable post-ExitBootServices proof, SysV AMD64. No firmware table or
 * protocol pointer crosses this interface. All pointed-to storage is retained
 * EfiLoaderData (or this image); no page is reclaimed by this proof.
 */
#ifndef MW_EBS_PAYLOAD_H
#define MW_EBS_PAYLOAD_H
#include "gguf_math.h"
#define MW_EBS_ABI __attribute__((sysv_abi))
#define MW_EBS_NORETURN __attribute__((noreturn))
typedef struct {
    struct mw_gguf_matrix matrix;
    float *x,*before,*after,*scratch;
    uint64_t map_bytes,map_key,descriptor_size,descriptor_version;
    uint64_t map_calls,exit_calls;
} MwEbsPayload;
_Static_assert(sizeof(void*)==8 && sizeof(size_t)==8 && sizeof(uintptr_t)==8,
               "AMD64 owned payload");
/* One already-qualified native operation inside the existing vector-state
 * owner. CPU feature preflight is the caller's obligation before either use.
 * This entry neither allocates nor reads from a device or firmware service. */
int MW_EBS_ABI mw_ebs_compute(MwEbsPayload *,float *out);
void MW_EBS_ABI mw_ebs_enter(MwEbsPayload *) MW_EBS_NORETURN;
void MW_EBS_ABI mw_ebs_fail(uint64_t code) MW_EBS_NORETURN;
/* Shared bounded direct-output owner for the second concrete disposable
 * post-EBS consumer. No firmware service is used. report accepts at most six
 * fields and a short literal prefix (the actual consumers stay within192B). */
void MW_EBS_ABI mw_ebs_start_output(void);
int MW_EBS_ABI mw_ebs_write(const void*,uint64_t);
/* Supported disposable COM1 profile. receive:0 idle,1 byte,-1 port/line error.
 * Idle input is not a pending storage command; output retains its finite bound. */
int MW_EBS_ABI mw_ebs_serial_check(void);
int MW_EBS_ABI mw_ebs_serial_receive(uint8_t*);
/* Diagnostic channel of the disposable QEMU profile, not human terminal I/O. */
int MW_EBS_ABI mw_ebs_debug_write(const void*,uint64_t);
int MW_EBS_ABI mw_ebs_report(const char*,const uint64_t*,unsigned);
void MW_EBS_ABI mw_ebs_stop(unsigned,uint64_t) MW_EBS_NORETURN;
#endif
