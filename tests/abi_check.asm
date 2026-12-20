; SysV test-only wrapper: calls an arbitrary numerical entry with six raw args,
; then checks every callee-saved GP register. Product return is checked elsewhere.
bits 64
section .text
global mw_check_abi, mw_test_mxcsr
mw_test_mxcsr:
    stmxcsr [rsp-4]
    mov eax, [rsp-4]
    ret
mw_check_abi:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp, 8
    mov r11, rdi
    mov r10, rsi
    mov rdi, [r10]
    mov rsi, [r10+8]
    mov rdx, [r10+16]
    mov rcx, [r10+24]
    mov r8, [r10+32]
    mov r9, [r10+40]
    mov ebx, 0x13456789
    mov ebp, 0x2456789a
    mov r12d, 0x356789ab
    mov r13d, 0x46789abc
    mov r14d, 0x5789abcd
    mov r15d, 0x689abcde
    call r11
    xor eax, eax
    cmp rbx, 0x13456789
    jne .bad
    cmp rbp, 0x2456789a
    jne .bad
    cmp r12, 0x356789ab
    jne .bad
    cmp r13, 0x46789abc
    jne .bad
    cmp r14, 0x5789abcd
    jne .bad
    cmp r15, 0x689abcde
    jne .bad
    jmp .done
.bad:
    mov eax, 1
.done:
    add rsp, 8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
section .note.GNU-stack noalloc noexec nowrite progbits
