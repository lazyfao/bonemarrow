; SPDX-License-Identifier: Apache-2.0
; Original Metalwork adapter, 2026. See vendor/llm-asm/LICENSE for MIT kernels.
; SysV AMD64 only. Caller first checks mw_numeric_supported(); valid accessible
; buffers, finite data and round-to-nearest/FTZ=DAZ=0 are caller preconditions.
; Validation happens before writes; no allocations or global mutable scratch.
bits 64
default rel
%ifidn __?OUTPUT_FORMAT?__,elf64
%define MW_PLT wrt ..plt
%else
%define MW_PLT
%endif
section .text
global mw_rmsnorm, mw_softmax, mw_silu_mul, mw_rope_init, mw_rope_cs, mw_rope_apply
extern rmsnorm_avx2, softmax_avx2, silu_mul_avx2
extern init_rope_freqs, compute_rope_cs, rope_apply_avx2

%macro POSITIVE_COUNT 2
    test %1, %1
    jz invalid
    mov rax, 0x1fffffffffffffff ; ensures n*8 and n*4 do not wrap
    cmp %1, rax
    ja invalid
    test %1, %2
    jnz invalid
%endmacro
%macro PTR 1
    test %1, %1
    jz invalid
%endmacro
%macro CALL_OK 1
    sub rsp, 8 ; incoming SysV rsp%16=8, aligned at call
    call %1 MW_PLT
    add rsp, 8
    vzeroupper
    xor eax, eax
    ret
%endmacro

; int mw_rmsnorm(out, x, weights, n, eps): n positive multiple32, eps finite>0.
mw_rmsnorm:
    PTR rdi
    PTR rsi
    PTR rdx
    POSITIVE_COUNT rcx, 31
    movd eax, xmm0
    test eax, 0x80000000
    jnz invalid
    test eax, eax
    jz invalid
    cmp eax, 0x7f800000
    jae invalid
    CALL_OK rmsnorm_avx2

; int mw_softmax(inout,n): n>=1; finite FP32 logits. No masked -infinity here.
mw_softmax:
    PTR rdi
    POSITIVE_COUNT rsi, 0
    CALL_OK softmax_avx2

; int mw_silu_mul(gate_inout,up,n): positive multiple8. Distinct input arrays.
mw_silu_mul:
    PTR rdi
    PTR rsi
    POSITIVE_COUNT rdx, 7
    CALL_OK silu_mul_avx2

; int mw_rope_init(freq_f64,head_dim,theta_f32): dim multiple16, theta>=1 finite.
mw_rope_init:
    PTR rdi
    POSITIVE_COUNT rsi, 15
    movd eax, xmm0
    cmp eax, 0x3f800000
    jb invalid
    cmp eax, 0x7f800000
    jae invalid
    CALL_OK init_rope_freqs

; int mw_rope_cs(cos,sin,freq_f64,half_dim,pos): independent disjoint buffers.
; <=1e7 position keeps unit frequencies within the imported sincos range.
mw_rope_cs:
    PTR rdi
    PTR rsi
    PTR rdx
    POSITIVE_COUNT rcx, 0
    cmp r8, 10000000
    ja invalid
    CALL_OK compute_rope_cs

; int mw_rope_apply(vec,cos,sin,heads,head_dim): split-half NeoX rotation.
mw_rope_apply:
    PTR rdi
    PTR rsi
    PTR rdx
    POSITIVE_COUNT rcx, 0
    POSITIVE_COUNT r8, 15
    mov r10, rdx ; preserve sin pointer across unsigned product check
    mov rax, rcx
    mul r8
    test rdx, rdx
    jnz invalid
    shr rax, 61
    jnz invalid
    mov rdx, r10
    CALL_OK rope_apply_avx2

invalid:
    mov eax, -1
    ret
%ifidn __?OUTPUT_FORMAT?__,elf64
section .note.GNU-stack noalloc noexec nowrite progbits
%endif
