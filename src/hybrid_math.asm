; SPDX-License-Identifier: Apache-2.0
; Original Metalwork SysV checking adapter. MIT kernels retain their notices.
; Caller: usable AVX2/FMA, accessible/disjoint buffers of the declared sizes,
; finite inputs/intermediates, masked exceptions/RNE, FTZ=DAZ=0.
bits 64
default rel
%ifidn __?OUTPUT_FORMAT?__,elf64
%define MW_PLT wrt ..plt
%else
%define MW_PLT
%endif
section .text
global mw_conv4_step, mw_deltanet_head, mw_sigmoid_mul
extern conv4_step_avx2, deltanet_head_avx2, sigmoid_mul_avx2
%macro PTR 1
    test %1,%1
    jz invalid
%endmacro
%macro CALL_OK 1
    sub rsp,8
    call %1 MW_PLT
    add rsp,8
    vzeroupper
    xor eax,eax
    ret
%endmacro
; x[n] in/out, state[3*n], tap-major w[4*n], positive n%8=0.
mw_conv4_step:
    PTR rdi
    PTR rsi
    PTR rdx
    test rcx,rcx
    jz invalid
    test rcx,7
    jnz invalid
    mov rax,0x0fffffffffffffff ; all16*n bytes non-wrapping
    cmp rcx,rax
    ja invalid
    CALL_OK conv4_step_avx2
; Fixed ONE head: S[128*128], q,k,v,out,scratch[128]; dec,beta in[0,1].
; q and k are caller-normalized; this adapter does not silently normalize them.
mw_deltanet_head:
    PTR rdi
    PTR rsi
    PTR rdx
    PTR rcx
    PTR r8
    PTR r9
    vxorps xmm2,xmm2,xmm2
    vucomiss xmm0,xmm2
    jp invalid
    jb invalid
    vucomiss xmm0,[rel one]
    ja invalid
    vucomiss xmm1,xmm2
    jp invalid
    jb invalid
    vucomiss xmm1,[rel one]
    ja invalid
    CALL_OK deltanet_head_avx2
; dst[n] in/out, independent gate[n], n positive multiple8.
mw_sigmoid_mul:
    PTR rdi
    PTR rsi
    test rdx,rdx
    jz invalid
    test rdx,7
    jnz invalid
    mov rax,0x1fffffffffffffff
    cmp rdx,rax
    ja invalid
    CALL_OK sigmoid_mul_avx2
invalid:
    mov eax,-1
    ret
%ifidn __?OUTPUT_FORMAT?__,elf64
section .rodata
%else
section .rdata
%endif
align 4
one:dd 1.0
%ifidn __?OUTPUT_FORMAT?__,elf64
section .note.GNU-stack noalloc noexec nowrite progbits
%endif
