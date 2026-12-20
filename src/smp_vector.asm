; SPDX-License-Identifier: Apache-2.0
; SysV (fn, arg, private64-byte-aligned-state). All callers enter with IF=0.
; NO global FX/XCR scratch. Detected CPU restoration failure never returns to
; an owner or emits ordinary I/O: retain memory and halt for external disposal.
bits 64
default rel
section .text
global mw_smp_vector,mw_smp_halt,mw_smp_park
mw_smp_vector:
 push rbp
 push rbx
 push r12
 push r13
 push r14
 push r15
 sub rsp,8
 mov r12,rdi
 mov r13,rsi
 mov r14,rdx
 mov qword [r14+1080],0
 pushfq
 pop rax
 mov [r14+1056],rax
 test eax,512|1024
 jnz .bad
 cli
 fxsave64 [r14]
 mov r15,cr4
 mov [r14+1024],r15
 mov rax,r15
 or rax,1<<18
 mov cr4,rax
 xor ecx,ecx
 xgetbv
 shl rdx,32
 or rax,rdx
 mov rbx,rax
 mov [r14+1040],rax
 or rax,7
 mov rdx,rax
 shr rdx,32
 xor ecx,ecx
 xsetbv
 mov dword [r14+1088],0x1f80
 ldmxcsr [r14+1088]
 mov rdi,r13
 call r12
 mov [r14+1072],rax
 vzeroupper
 mov rax,rbx
 mov rdx,rax
 shr rdx,32
 xor ecx,ecx
 xsetbv
 xor ecx,ecx
 xgetbv
 shl rdx,32
 or rax,rdx
 mov [r14+1048],rax
 cmp rax,rbx
 jne .bad
 mov cr4,r15
 mov rax,cr4
 mov [r14+1032],rax
 cmp rax,r15
 jne .bad
 fxrstor64 [r14]
 fxsave64 [r14+512]
 mov eax,[r14+24]
 cmp eax,[r14+512+24]
 jne .bad
 mov ecx,32 ; all16 XMM register low halves, no SIMD in the checker
.check:
 mov rax,[r14+160+rcx*8-8]
 cmp rax,[r14+512+160+rcx*8-8]
 jne .bad
 loop .check
 pushfq
 pop rax
 mov [r14+1064],rax
 test eax,512|1024
 jnz .bad
 mov rax,[r14+1072]
 add rsp,8
 pop r15
 pop r14
 pop r13
 pop r12
 pop rbx
 pop rbp
 ret
.bad:
 mov qword [r14+1080],1
mw_smp_halt:
 cli
.halt:
 hlt
 jmp .halt
mw_smp_park:
 cli
 mov dword [rdi],5
 mfence
.park:
 hlt
 jmp .park
