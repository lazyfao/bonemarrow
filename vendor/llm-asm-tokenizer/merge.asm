; MIT License — derived from llm.asm/shared/tokenizer.asm@22f92983,
; original byte-map/lowest-rank/leftmost-merge/shift mechanism lines134-224.
; Copyright (c) 2026 Alexey Fateev (alesha-pro). See LICENSE in this folder.
; Adapted by Ouroboros: explicit SysV pointer/length/scratch arguments, no g_ctx,
; no mmap/munmap/chat/stdout/pre-tokenizer or byte truncation; bounded probing.
bits 64
default rel
global mw_bpe_piece
section .text
mw_bpe_piece:
    test rcx,rcx
    jz .zero
    test rdi,rdi
    jz .refused
    test rsi,rsi
    jz .refused
    test rdx,rdx
    jz .refused
    test r8,r8
    jz .refused
    cmp rcx,32768
    ja .refused
    cmp r9,rcx
    jb .refused
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi                    ; byte map
    mov r13,rsi                    ; admitted 524288-entry merge table
    mov r14,rdx                    ; input bytes
    mov rbp,rcx                    ; current token count
    mov r15,r8                     ; one u32 scratch slot per input byte
    xor eax,eax
.map:
    cmp rax,rbp
    jae .merge
    movzx ecx,byte [r14+rax]
    mov ecx,[r12+rcx*4]
    mov [r15+rax*4],ecx
    inc rax
    jmp .map
.merge:
    cmp rbp,2
    jb .done
    mov ebx,0xffffffff             ; best rank
    mov r9,-1                      ; best index
    xor r10d,r10d                  ; merged result (not rank+256)
    lea r11,[rbp-1]
    xor ecx,ecx
.scan:
    cmp rcx,r11
    jae .apply
    mov eax,[r15+rcx*4]
    shl rax,32
    mov edx,[r15+rcx*4+4]
    or rax,rdx
    mov rdx,rax
    mov r8,0x9e3779b97f4a7c15
    imul rdx,r8
    shr rdx,45
    xor edi,edi
.probe:
    cmp edi,524288
    jae .bad
    inc edi
    mov rsi,rdx
    shl rsi,4
    mov r8d,[r13+rsi+12]
    cmp r8d,0xffffffff
    je .next
    cmp [r13+rsi],rax
    je .found
    inc rdx
    and rdx,0x7ffff
    jmp .probe
.found:
    cmp r8d,ebx
    jae .next                      ; equal rank keeps the leftmost candidate
    mov ebx,r8d
    mov r9,rcx
    mov r10d,[r13+rsi+8]
.next:
    inc rcx
    jmp .scan
.apply:
    cmp r9,0
    jl .done
    mov [r15+r9*4],r10d
    lea rcx,[r9+1]
    lea rdx,[rbp-1]
.shift:
    cmp rcx,rdx
    jae .shifted
    mov eax,[r15+rcx*4+4]
    mov [r15+rcx*4],eax
    inc rcx
    jmp .shift
.shifted:
    dec rbp
    jmp .merge
.done:
    mov rax,rbp
    jmp .return
.bad:
    mov rax,-2
.return:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.refused:
    mov rax,-1
    ret
.zero:
    xor eax,eax
    ret
%ifidn __OUTPUT_FORMAT__,elf64
section .note.GNU-stack noalloc noexec nowrite progbits
%endif
