; SPDX-License-Identifier: Apache-2.0
; Original one-shot low-page SIPI entry. Flat binary, copied as LoaderCode.
; Header at8: magic8, cr3/cr4/efer/patlo/pathi/context/stack/entry (8*dword),
; initialCR0/initialCR4/failure/stage (4*dword). No firmware pointer/callback.
bits 16
org 0
jmp short real_start
times 8-($-$$) db 0
dq 0x315041574d ; MWAP1, checked by preparer
times 8 dd 0
initial_cr0: dd 0
initial_cr4: dd 0
failure: dd 0
stage: dd 0
idtr: dw 4095
 dq 0
 times 80-($-$$) db 0
 dq 0 ; full 64-bit entry for a firmware image above 4 GiB
real_start:
 cli
 cld
 mov eax,cr0
 mov [cs:initial_cr0-$$],eax
 mov eax,cr4
 mov [cs:initial_cr4-$$],eax
 xor ebx,ebx
 mov bx,cs
 shl ebx,4
 mov ax,cs
 mov ds,ax
 mov es,ax
 lea eax,[ebx+gdt-$$]
 mov [gdtr-$$+2],eax
 lea eax,[ebx+protected-$$]
 mov [jump32-$$],eax
 lgdt [gdtr-$$]
 mov eax,cr0
 or eax,1
 mov cr0,eax
 jmp dword far [jump32-$$]
bits 32
protected:
 mov ax,16
 mov ds,ax
 mov es,ax
 mov ss,ax
 mov esp,[ebx+40]
 mov dword [ebx+stage-$$],1
 mov eax,[ebx+initial_cr0-$$]
 test eax,0x60000000 ; never silently clear inherited cache-disable bits
 jnz .cache_bad
 mov ecx,0x277
 rdmsr
 cmp eax,[ebx+28]
 jne .pat_bad
 cmp edx,[ebx+32]
 jne .pat_bad
 mov eax,[ebx+20]
 mov cr4,eax
 mov eax,[ebx+16]
 mov cr3,eax
 mov ecx,0xc0000080
 rdmsr
 or eax,[ebx+24] ; establish LME/NXE only after our tables/GDT are ready
 wrmsr
 mov eax,cr0
 and eax,~12 ; EM/TS clear; no assumption about INIT's retained FP state
 or eax,0x80010023 ; PG/WP/NE/MP/PE
 mov cr0,eax
 lea eax,[ebx+long_entry-$$]
 mov [ebx+jump64-$$],eax
 jmp far [ebx+jump64-$$]
.cache_bad:
 mov dword [ebx+failure-$$],1
 jmp .halt
.pat_bad:
 mov dword [ebx+failure-$$],2
.halt:
 cli
 hlt
 jmp .halt
bits 64
long_entry:
 mov ebx,ebx
 mov edi,[rbx+36]
 mov esp,[rbx+40]
 mov rax,[rbx+80]
 mov dword [rbx+stage-$$],2
 lidt [rbx+idtr-$$]
 call rax
.halt:
 cli
 hlt
 jmp .halt
align 8
gdt: dq 0,0x00cf9a000000ffff,0x00cf92000000ffff,0x00af9a000000ffff
gdtr: dw 31
 dd 0
jump32: dd 0
 dw 8
jump64: dd 0
 dw 24
