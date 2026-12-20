; Original Metalwork numerical proof, 2026-12-06. Format facts: docs/FIRST_PROOF.md.
; SysV AMD64, caller checks mw_numeric_supported before AVX/F16C entry points.
; No global scratch, allocations, I/O, or model architecture. Little-endian blocks.
bits 64
default rel
section .text
global mw_numeric_supported, mw_decode_block, mw_dot_scalar, mw_dot_avx2
%ifidn __?OUTPUT_FORMAT?__,elf64
global mw_quant_row_dot:function hidden
%else
global mw_quant_row_dot
%endif

; One scale-validation definition for the public block entry and private row.
; The caller has already selected a supported format and its exact block size.
; Clobbers EAX only. Keep nonfinite-scale precedence ahead of capacity refusal.
%macro FINITE_BLOCK_SCALES 3
    cmp %2, 14
    je %%q6
    cmp %2, 8
    je %%first
    movzx eax, word [%1+2]
    and eax, 0x7c00
    cmp eax, 0x7c00
    je %3
%%first:
    movzx eax, word [%1]
    jmp %%check
%%q6:
    movzx eax, word [%1+208]
%%check:
    and eax, 0x7c00
    cmp eax, 0x7c00
    je %3
%endmacro

; bool mw_numeric_supported(): AVX2, FMA, F16C and OS XMM/YMM state.
mw_numeric_supported:
    push rbx
    xor eax, eax
    cpuid
    cmp eax, 7
    jb .no
    mov eax, 1
    cpuid
    and ecx, (1<<27)|(1<<28)|(1<<29)|(1<<12)
    cmp ecx, (1<<27)|(1<<28)|(1<<29)|(1<<12)
    jne .no
    xor ecx, ecx
    xgetbv
    and eax, 6
    cmp eax, 6
    jne .no
    mov eax, 7
    xor ecx, ecx
    cpuid
    bt ebx, 5
    setc al
    movzx eax, al
    pop rbx
    ret
.no:
    xor eax, eax
    pop rbx
    ret

; int mw_decode_block(type, src, bytes, dst, float_capacity).
; type ggml IDs 8/Q8_0,12/Q4_K,13/Q5_K,14/Q6_K. Exact ONE block.
; 0 success; -1 invalid shape/pointer/type; -2 nonfinite half scale.
; Validation precedes all writes. src/dst must be valid, disjoint accessible ranges.
; Raw pointers cannot be authenticated here; public host wrapper owns buffers.
mw_decode_block:
    test rsi, rsi
    jz .invalid
    test rcx, rcx
    jz .invalid
    mov r9d, 256
    cmp edi, 8
    je .size_q8
    cmp edi, 12
    je .size_q4
    cmp edi, 13
    je .size_q5
    cmp edi, 14
    jne .invalid
    cmp rdx, 210
    jne .invalid
    jmp .scales
.size_q8:
    mov r9d, 32
    cmp rdx, 34
    jne .invalid
    jmp .scales
.size_q4:
    cmp rdx, 144
    jne .invalid
    jmp .scales
.size_q5:
    cmp rdx, 176
    jne .invalid
.scales:
    FINITE_BLOCK_SCALES rsi, edi, .nonfinite
    cmp r8, r9
    jb .invalid
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12, rsi
    mov r13, rcx
    mov r14d, edi
    mov r15d, r9d
    call .decode
    vzeroupper
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    xor eax, eax
    ret
.invalid:
    mov eax, -1
    ret
.nonfinite:
    mov eax, -2
    ret

; Shared private decoder: validated R12=block, R13=scratch, R14D=format,
; R15D=coordinates. No public save/restore or vzeroupper per row block.
; R12..R15, RBP and XMM8..XMM15 are preserved; scratch/register work is
; otherwise exactly the public decoder. There are no calls or global scratch.
.decode:
    xor ebx, ebx
    cmp r14d, 14
    je .half_q6
    movzx eax, word [r12]
    jmp .half_d
.half_q6:
    movzx eax, word [r12+208]
.half_d:
    vmovd xmm0, eax
    vcvtph2ps xmm0, xmm0
    cmp r14d, 13
    ja .loop
    cmp r14d, 12
    jb .loop
    movzx eax, word [r12+2]
    vmovd xmm1, eax
    vcvtph2ps xmm1, xmm1
.loop:
    cmp r14d, 8
    je .q8
    cmp r14d, 14
    je .q6
    ; K4/K5: decode each six-bit scale/minimum pair once per 32 coordinates.
    ; Every lane retains the scalar F32 multiply, multiply, subtract order.
    vbroadcastss ymm0, xmm0
    vbroadcastss ymm1, xmm1
    mov eax, 15
    vmovd xmm7, eax
    vpbroadcastd ymm7, xmm7
.k45_group:
    cmp ebx, 4
    jae .k45_upper_scales
    movzx edx, byte [r12+rbx+4]
    and edx, 63
    movzx ecx, byte [r12+rbx+8]
    and ecx, 63
    jmp .k45_scales
.k45_upper_scales:
    movzx edx, byte [r12+rbx+8]
    and edx, 15
    movzx eax, byte [r12+rbx]
    shr eax, 6
    shl eax, 4
    or edx, eax
    movzx ecx, byte [r12+rbx+8]
    shr ecx, 4
    movzx eax, byte [r12+rbx+4]
    shr eax, 6
    shl eax, 4
    or ecx, eax
.k45_scales:
    vcvtsi2ss xmm3, xmm3, edx
    vmulss xmm3, xmm3, xmm0
    vbroadcastss ymm3, xmm3
    vcvtsi2ss xmm4, xmm4, ecx
    vmulss xmm4, xmm4, xmm1
    vbroadcastss ymm4, xmm4
    vmovd xmm6, ebx             ; uniform Q5 high-bit plane, zero-extended
    mov eax, ebx
    shr eax, 1
    shl eax, 5
    add eax, 16
    cmp r14d, 13
    jne .k45_source
    add eax, 32
.k45_source:
    lea rsi, [r12+rax]
    mov eax, ebx
    shl eax, 7
    lea rdi, [r13+rax]
    xor r9d, r9d
.k45_eight:
    ; Eight-byte input extents: last Q4 load ends at144, last Q5 at176.
    vpmovzxbd ymm2, [rsi+r9]
    test ebx, 1
    jz .k45_low_nibble
    vpsrld ymm2, ymm2, 4
.k45_low_nibble:
    vpand ymm2, ymm2, ymm7
    cmp r14d, 13
    jne .k45_product
    ; qh[coordinate%32], bit group. The last load is [src+40,src+48).
    vpmovzxbd ymm5, [r12+r9+16]
    vpsrld ymm5, ymm5, xmm6
    vpslld ymm5, ymm5, 31
    vpsrld ymm5, ymm5, 27
    vpor ymm2, ymm2, ymm5
.k45_product:
    vcvtdq2ps ymm2, ymm2
    vmulps ymm2, ymm2, ymm3
    vsubps ymm2, ymm2, ymm4
    vmovups [rdi+r9*4], ymm2
    add r9d, 8
    cmp r9d, 32
    jb .k45_eight
    inc ebx
    cmp ebx, 8
    jb .k45_group
    jmp .decoded
.q6:
    ; 128-weight chunks: four groups of 32. ql has two low/high nibbles,
    ; qh packs the four two-bit high parts; signed scales cover groups of 16.
%ifdef MW_Q6_AVX2
    ; Process eight lanes in all four planes. Share qh and both ql loads.
    ; R8=ql, R9=qh, R10=scales, RDI=output; EBX is the lane in a plane.
    mov r8, r12
    lea r9, [r12+128]
    lea r10, [r12+192]
    mov rdi, r13
    mov eax, 32
    vmovd xmm7, eax
    vpbroadcastd ymm7, xmm7
.q6_eight:
    mov ecx, ebx
    shr ecx, 4
    vpmovzxbd ymm1, [r8+rbx]
    vpmovzxbd ymm2, [r8+rbx+32]
    vpmovzxbd ymm3, [r9+rbx]
%assign plane 0
%rep 4
    movsx eax, byte [r10+rcx+2*plane]
    vcvtsi2ss xmm4, xmm4, eax
    vmulss xmm4, xmm4, xmm0
    vbroadcastss ymm4, xmm4
%assign lo_reg 1+(plane & 1)
%if plane < 2
    vpslld ymm5, ymm%[lo_reg], 28
    vpsrld ymm5, ymm5, 28
%else
    vpsrld ymm5, ymm%[lo_reg], 4
%endif
    vpslld ymm6, ymm3, 30-2*plane
    vpsrld ymm6, ymm6, 30       ; discard lower planes before moving to bits 4:5
    vpslld ymm6, ymm6, 4
    vpor ymm5, ymm5, ymm6
    vpsubd ymm5, ymm5, ymm7
    vcvtdq2ps ymm5, ymm5
    vmulps ymm5, ymm5, ymm4
    vmovups [rdi+rbx*4+128*plane], ymm5
%assign plane plane+1
%endrep
%undef lo_reg
%undef plane
    add ebx, 8
    cmp ebx, 32
    jb .q6_eight
    add r8, 64
    add r9, 32
    add r10, 8
    add rdi, 512
    xor ebx, ebx
    lea rax, [r12+128]
    cmp r8, rax
    jb .q6_eight
    jmp .decoded
%else
    mov r8d, ebx
    shr r8d, 7
    mov r9d, r8d
    shl r8d, 6
    shl r9d, 5
    mov r10d, ebx
    and r10d, 31
    mov ecx, ebx
    shr ecx, 5
    and ecx, 3
    mov edx, ecx
    and edx, 1
    shl edx, 5
    add r8d, edx
    add r8d, r10d
    movzx eax, byte [r12+r8]
    test ecx, 2
    jz .q6low
    shr eax, 4
.q6low:
    and eax, 15
    add r9d, r10d
    movzx edx, byte [r12+r9+128]
    shl ecx, 1
    shr edx, cl
    and edx, 3
    shl edx, 4
    or eax, edx
    sub eax, 32
    mov r8d, ebx
    shr r8d, 4
    movsx edx, byte [r12+r8+192]
    vcvtsi2ss xmm2, xmm2, eax
    vcvtsi2ss xmm3, xmm3, edx
    vmulss xmm3, xmm3, xmm0
    vmulss xmm2, xmm2, xmm3
    jmp .store
%endif
.q8:
    ; Same exact signed-byte * finite-half F32 products, four groups of eight.
    ; The last eight-byte load is [src+26,src+34), not a padded vector read.
    vbroadcastss ymm0, xmm0
.q8_loop:
    vpmovsxbd ymm2, [r12+rbx+2]
    vcvtdq2ps ymm2, ymm2
    vmulps ymm2, ymm2, ymm0
    vmovups [r13+rbx*4], ymm2
    add ebx, 8
    cmp ebx, 32
    jb .q8_loop
    jmp .decoded
.store:
    vmovss [r13+rbx*4], xmm2
    inc ebx
    cmp ebx, r15d
    jb .loop
.decoded:
    ret

; Private link seam used only by the shape-validated GGUF caller:
; int mw_quant_row_dot(type, blocks, x, block_count, scratch, double *sum).
; scratch has >= the format's block coordinates. Accessible disjoint ranges,
; ISA and FP profile are the same caller preconditions as the public entries.
; Decode/error order, scratch on a later refusal and each F32 dot followed by
; an ordered F64 addition are preserved. *sum is published only on success.
mw_quant_row_dot:
    test rsi, rsi
    jz .invalid
    test rdx, rdx
    jz .invalid
    test r8, r8
    jz .invalid
    test r9, r9
    jz .invalid
    test rcx, rcx
    jz .invalid
    mov r10d, 256
    mov r11d, 64               ; validated GGUF columns <=16384
    mov eax, 210
    cmp edi, 14
    je .layout
    mov eax, 176
    cmp edi, 13
    je .layout
    mov eax, 144
    cmp edi, 12
    je .layout
    cmp edi, 8
    jne .invalid
    mov eax, 34
    mov r10d, 32
    mov r11d, 512
.layout:
    cmp rcx, r11
    ja .invalid
%ifdef MW_Q8_FUSED
    cmp edi, 8
    je mw_quant_row_dot.q8_fused
%endif
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp, 24               ; SysV alignment; remaining, stride, sum pointer
    mov [rsp], rcx
    mov [rsp+8], rax
    mov [rsp+16], r9
    mov r12, rsi
    mov rbp, rdx
    mov r13, r8
    mov r14d, edi
    mov r15d, r10d
    vxorpd xmm8, xmm8, xmm8    ; private workers preserve this F64 accumulator
.loop:
    FINITE_BLOCK_SCALES r12, r14d, .nonfinite
    call mw_decode_block.decode
    mov rdi, r13
    mov rsi, rbp
    mov rdx, r15
    call mw_dot_avx2.private
    vcvtss2sd xmm9, xmm9, xmm0
    vaddsd xmm8, xmm8, xmm9
    add r12, [rsp+8]
    lea rbp, [rbp+r15*4]
    dec qword [rsp]
    jnz .loop
    mov rax, [rsp+16]
    vmovsd [rax], xmm8
    xor eax, eax
    jmp .return
.nonfinite:
    mov eax, -2
.return:
    vzeroupper
    add rsp, 24
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.invalid:
    mov eax, -1
    ret

%ifdef MW_Q8_FUSED
; MW-015. Keep a decoded block in four registers. Preserve observable scratch:
; last good block on success or late scale refusal, untouched on first error.
; Same eight F32 lanes (four additions starting at +0), horizontal tree and
; ordered double sum as mw_dot_avx2.private followed by the row loop above.
%macro Q8_ROW 1
    vxorpd xmm8, xmm8, xmm8
    xor r10d, r10d
%%block:
    movzx eax, word [rsi]
    mov r11d, eax
    and r11d, 0x7c00
    cmp r11d, 0x7c00
    je %%bad
    vmovd xmm0, eax
    vcvtph2ps xmm0, xmm0
    vbroadcastss ymm0, xmm0
    vxorps ymm1, ymm1, ymm1
%assign i 0
%rep 4
%assign w 4+i
    vpmovsxbd ymm%[w], [rsi+2+i*8]
    vcvtdq2ps ymm%[w], ymm%[w]
    vmulps ymm%[w], ymm%[w], ymm0
    vmulps ymm3, ymm%[w], [rdx+r10+i*32]
    vaddps ymm1, ymm1, ymm3
%assign i i+1
%endrep
%assign i 1
%rep %1
%assign acc 7+i
    vextractf128 xmm3, ymm%[i], 1
    vaddps xmm%[i], xmm%[i], xmm3
    vhaddps xmm%[i], xmm%[i], xmm%[i]
    vhaddps xmm%[i], xmm%[i], xmm%[i]
    vcvtss2sd xmm3, xmm3, xmm%[i]
    vaddsd xmm%[acc], xmm%[acc], xmm3
%assign i i+1
%endrep
%undef i
%undef acc
%undef w
    add rsi, 34
    add r10, 128
    dec rcx
    jnz %%block
    vmovsd [r9], xmm8
    xor eax, eax
    jmp %%save
%%bad:
    mov eax, -2
    test r10, r10
    jz %%done
%%save:
    vmovups [r8], ymm4
    vmovups [r8+32], ymm5
    vmovups [r8+64], ymm6
    vmovups [r8+96], ymm7
%%done:
    vzeroupper
    ret
%endmacro
.q8_fused:
    Q8_ROW 1
%endif

; float mw_dot_scalar(a,b,n): no overread including n=0, unaligned arrays okay.
mw_dot_scalar:
    vxorps xmm0, xmm0, xmm0
    xor eax, eax
.loop:
    cmp rax, rdx
    jae .done
    vmovss xmm1, [rdi+rax*4]
    vmulss xmm1, xmm1, [rsi+rax*4]
    vaddss xmm0, xmm0, xmm1
    inc rax
    jmp .loop
.done:
    ret

; Eight lanes plus scalar tail, explicit multiply/add (no FMA rounding change).
mw_dot_avx2:
    mov r8d, 1
    jmp .work
; The row caller already owns the public boundary. Shared arithmetic/reduction
; is identical; R8D selects only the final vzeroupper, not a numerical path.
.private:
    xor r8d, r8d
.work:
    vxorps ymm0, ymm0, ymm0
    mov rcx, rdx
    and rcx, -8
    xor eax, eax
.loop:
    cmp rax, rcx
    jae .reduce
    vmovups ymm1, [rdi+rax*4]
    vmulps ymm1, ymm1, [rsi+rax*4]
    vaddps ymm0, ymm0, ymm1
    add rax, 8
    jmp .loop
.reduce:
    vextractf128 xmm1, ymm0, 1
    vaddps xmm0, xmm0, xmm1
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
.tail:
    cmp rax, rdx
    jae .done
    vmovss xmm1, [rdi+rax*4]
    vmulss xmm1, xmm1, [rsi+rax*4]
    vaddss xmm0, xmm0, xmm1
    inc rax
    jmp .tail
.done:
    test r8d, r8d
    jz .return
    vzeroupper
.return:
    ret
%ifidn __?OUTPUT_FORMAT?__,elf64
section .note.GNU-stack noalloc noexec nowrite progbits
%endif
