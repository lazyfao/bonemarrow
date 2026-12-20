; Original Metalwork, Apache-2.0. One synchronous no-firmware-call scope.
; SysV: long mw_vector_call(long (*compute)(void)). CPU features checked by caller.
; Firmware MSABI protects low128 XMM6..15, not volatile upper YMM halves.
; Save/restore firmware SSE/MXCSR, CR4, XCR0 and IF; no interrupt handler runs
; while the core owns YMM. This is NOT an SMP, SMM or physical-host guarantee.
bits 64
default rel
section .text
global mw_vector_call
mw_vector_call:
 push rbp
 mov rbp,rsp
 push rbx
 push r12
 push r13
 push r14
 push r15
 sub rsp,8
 mov r12,rdi
 pushfq
 pop r13
 cli
%ifdef MW_EFI_STREAM
 ; Physical profile: mw_vector_call(MwPure, arg), private aligned stack frame.
 sub rsp,512
 fxsave64 [rsp]
 mov rdi,rsi
%else
 fxsave64 [saved_fx]
%endif
 mov r14,cr4
 mov rax,r14
 or rax,1<<18
 mov cr4,rax
 xor ecx,ecx
 xgetbv
 shl rdx,32
 or rax,rdx
 mov r15,rax
%ifndef MW_EFI_STREAM
 mov [mw_scope_xcr_before],rax
%endif
 or rax,7
 mov rdx,rax
 shr rdx,32
 xor ecx,ecx
 xsetbv
 ldmxcsr [working_mxcsr]
 call r12
 mov rbx,rax
 vzeroupper
 mov rax,r15
 mov rdx,rax
 shr rdx,32
 xor ecx,ecx
 xsetbv
 xor ecx,ecx
 xgetbv
 shl rdx,32
 or rax,rdx
%ifdef MW_EFI_STREAM
 cmp rax,r15
 je .restored
 mov rbx,-4 ; MW_TEXT_SCOPE
.restored:
%else
 mov [mw_scope_xcr_after],rax
%endif
 mov cr4,r14
%ifdef MW_EFI_STREAM
 fxrstor64 [rsp]
 add rsp,512
%else
 fxrstor64 [saved_fx]
%endif
 test r13,1<<9
 jz .masked
 sti
.masked:
 mov rax,rbx
 add rsp,8
 pop r15
 pop r14
 pop r13
 pop r12
 pop rbx
 pop rbp
 ret
section .rdata
working_mxcsr: dd 0x1f80
%ifndef MW_EFI_STREAM
section .bss align=64
global mw_scope_xcr_before,mw_scope_xcr_after
mw_scope_xcr_before: resq 1
mw_scope_xcr_after: resq 1
alignb 64
saved_fx: resb 512
%endif
