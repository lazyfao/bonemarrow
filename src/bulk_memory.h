/* SPDX-License-Identifier: Apache-2.0
 * Integer-only x64 memory operations. No SIMD/FP state, allocator or libc.
 * The caller supplies valid accessible, disjoint copy ranges and DF=0, as in
 * the existing SysV/EFIAPI profile. Counts are bytes; zero counts touch none.
 * REP correctness does not require ERMS; performance is not promised.
 * A separate userspace RAM-only diagnostic is not an engine-speed result.
 */
#ifndef MW_BULK_MEMORY_H
#define MW_BULK_MEMORY_H
#include <stddef.h>
#include <stdint.h>
#if !defined(__x86_64__)
#error "BoneMarrow bulk memory requires the declared x64 profile"
#endif
_Static_assert(sizeof(size_t) == 8, "x64 byte count required");

static inline void mw_bulk_copy(void *dst, const void *src, size_t bytes)
{
    __asm__ volatile("rep movsb" : "+D"(dst), "+S"(src), "+c"(bytes) : : "memory");
}
static inline void mw_bulk_fill(void *dst, uint8_t value, size_t bytes)
{
    __asm__ volatile("rep stosb" : "+D"(dst), "+c"(bytes) : "a"(value) : "memory");
}
static inline void mw_bulk_zero(void *dst, size_t bytes)
{
    mw_bulk_fill(dst, 0, bytes);
}
#endif
