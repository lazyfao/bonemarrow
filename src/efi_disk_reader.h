/* SPDX-License-Identifier: Apache-2.0
 * Returning pre-EBS read-only byte view. Wire facts: EDK2 stable202508
 * MdePkg/Include/Protocol/{DiskIo,BlockIo}.h. No driver/reset/write ownership. */
#ifndef MW_EFI_DISK_READER_H
#define MW_EFI_DISK_READER_H
#include <stdint.h>
#include <stddef.h>
#define MW_EFI __attribute__((ms_abi))
#define MW_EFI_ERROR(n) (UINT64_C(0x8000000000000000) | (n))
typedef uint64_t MwEfiStatus;
typedef struct { uint32_t a; uint16_t b,c; uint8_t d[8]; } MwEfiGuid;
typedef struct {
    uint32_t media_id;
    uint8_t removable,present,partition,read_only,write_caching;
    uint32_t block_size,io_align;
    uint64_t last_block;
} MwEfiMedia;
typedef struct { uint64_t revision; MwEfiMedia *media; void *reset,*read,*write,*flush; } MwEfiBlock;
typedef MwEfiStatus (MW_EFI *MwEfiReadDisk)(void *,uint32_t,uint64_t,size_t,void *);
typedef struct { uint64_t revision; MwEfiReadDisk read; void *write; } MwEfiDisk;
typedef struct {
    MwEfiDisk *disk; MwEfiBlock *block;
    uint64_t logical_bytes,physical_bytes,last_block,calls;
    uint32_t media_id,block_size;
} MwEfiReader;
_Static_assert(sizeof(void*)==8 && sizeof(size_t)==8 && sizeof(uintptr_t)==8,"AMD64 EFI data model");
_Static_assert(sizeof(MwEfiGuid)==16 && offsetof(MwEfiMedia,block_size)==12 &&
               offsetof(MwEfiMedia,last_block)==24 && offsetof(MwEfiBlock,media)==8 &&
               offsetof(MwEfiDisk,read)==8,"pinned EFI protocol layout");
/* Borrow a unique whole, present, read-only GGUF medium. Frees only the handle
 * array returned by LocateHandleBuffer. Every failure zeroes a nonnull reader,
 * including an invalid rebind. An eligible medium's failed magic read is not
 * hidden by a later match. Media identity is checked around each transfer. Physical
 * capacity is observed, NOT rounded up or silently used as logical file size. */
MwEfiStatus mw_efi_disk_bind(MwEfiReader *,void *boot_services,uint64_t logical_bytes);
/* Exact byte request via DiskIo (which owns block/alignment adaptation). No
 * truncation, retry or write. Caller invokes it only outside compute scopes.
 * Admission checks the
 * declared logical file; a source-tail shortage remains an actual provider
 * failure to observe. Caller supplies accessible, disjoint writable dst[n]. */
MwEfiStatus mw_efi_disk_read(MwEfiReader *,uint64_t offset,void *dst,uint64_t bytes);
#endif
