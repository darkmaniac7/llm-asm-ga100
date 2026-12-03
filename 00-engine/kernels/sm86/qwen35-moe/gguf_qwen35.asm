; GGUF v3, little endian. Strings point into a read-only file mapping.
; Index records retain every tensor extent and the physical packed row stride.
%define MAX_TENSORS 4096
%define MAX_META 1024
struc tensor
    .name: resq 1                   ; pointer to length-prefixed name
    .k: resd 1
    .n: resd 1
    .experts: resd 1
    .type: resd 1
    .row: resq 1
    .offset: resq 1
    .bytes: resq 1
    .imma: resq 1                   ; optional row-planar Q8 copy (relative offset + 1)
    .gguf_off: resq 1               ; pristine byte offset in mmap GGUF data section
    .full_row: resq 1               ; pristine full row stride in bytes
    .full_n: resd 1                 ; pristine full rows (N)
    .full_k: resd 1                 ; pristine full cols (K)
    .shard_kind: resd 1             ; 0=repl,1=qkv/conv,2=dn_v_row,3=dn_v_1d,4=so_col,5=row_slice,6=kv_slice,7=wo_col
    .pad: resd 1
endstruc
section .bss
tensor_index: resb MAX_TENSORS * tensor_size
metadata: resq MAX_META * 2         ; key, pointer to type tag
tensor_count: resq 1
meta_count: resq 1
file_base: resq 1
file_end: resq 1
data_base: resq 1
data_bytes: resq 1
section .rodata
meta_width: db 1,1,2,2,4,4,4,1,0,0,8,8,8
align 4
; Each pair describes elements and bytes per GGML block.
packing: dw 1,4, 1,2, 32,18, 32,20, 0,0, 0,0, 32,22, 32,24, 32,34, 32,36
         dw 256,84, 256,110, 256,144, 256,176, 256,210
key_alignment: db 'general.alignment',0
key_arch: db 'general.architecture',0
arch_dense: db 'qwen35',0
arch_moe: db 'qwen35moe',0
bad_gguf: db 'Invalid or unsupported GGUF header, tensor layout or architecture',10,0
section .text
; RSI is the cursor. Check the whole read before advancing.
%macro NEED 1
    mov rdx, [file_end]
    sub rdx, rsi
    cmp rdx, %1
    jb fail_gguf
%endmacro
gg_string:
    NEED 8
    lodsq
    NEED rax
    add rsi, rax
    ret
gg_open:
    call sys_openat_ro
    test rax,rax
    js fail_gguf
    mov r12,rax
    sub rsp,144
    mov edi,r12d
    mov rsi,rsp
    call sys_fstat
    test rax,rax
    js fail_gguf
    mov r13,[rsp+48]
    add rsp,144
    cmp r13,24
    jb fail_gguf
    mov rdi,r13
    mov rsi,r12
    call sys_mmap_file
    test rax,rax
    js fail_gguf
    mov [file_base],rax
    add r13,rax
    mov [file_end],r13
    mov rdi,r12
    call sys_close
    mov rsi,[file_base]
    lodsd
    cmp eax,0x46554747
    jne fail_gguf
    lodsd
    cmp eax,3
    jne fail_gguf
    lodsq
    cmp rax,MAX_TENSORS
    ja fail_gguf
    test eax,eax
    jz fail_gguf
    mov [tensor_count],rax
    lodsq
    cmp rax,MAX_META
    ja fail_gguf
    mov [meta_count],rax
    mov r14,rax
    lea r15,[metadata]
.meta:
    test r14,r14
    jz .tensors
    mov [r15],rsi
    call gg_string
    mov [r15+8],rsi
    NEED 4
    lodsd
    mov ecx,1
    cmp eax,9
    jne .values
    NEED 12
    lodsd
    mov rcx,[rsi]
    add rsi,8
.values:
    cmp eax,12
    ja fail_gguf
    cmp eax,8
    je .strings
    lea rdi,[meta_width]
    movzx eax,byte [rdi+rax]
    test eax,eax
    jz fail_gguf
    mul rcx
    test rdx,rdx
    jnz fail_gguf
    NEED rax
    add rsi,rax
    jmp .next
.strings:
    test rcx,rcx
    jz .next
    call gg_string
    dec rcx
    jmp .strings
.next:
    add r15,16
    dec r14
    jmp .meta
.tensors:
    lea r15,[tensor_index]
    mov r14,[tensor_count]
.tensor:
    mov [r15+tensor.name],rsi
    call gg_string
    NEED 4
    lodsd
    lea ecx,[rax-1]
    cmp ecx,2
    ja fail_gguf
    mov ecx,eax
    mov dword [r15+tensor.n],1
    mov dword [r15+tensor.experts],1
    xor edi,edi
.dim:
    NEED 8
    lodsq
    test rax,rax
    jz fail_gguf
    cmp rax,0x7fffffff
    ja fail_gguf
    mov [r15+tensor.k+rdi*4],eax
    inc edi
    loop .dim
    NEED 12
    lodsd
    cmp eax,14
    ja fail_gguf
    mov [r15+tensor.type],eax
    lea rdi,[packing]
    lea rdi,[rdi+rax*4]
    movzx ecx,word [rdi]
    test ecx,ecx
    jz fail_gguf
    mov eax,[r15+tensor.k]
    xor edx,edx
    div ecx
    test edx,edx
    jnz fail_gguf
    movzx ecx,word [rdi+2]
    imul rax,rcx
    mov [r15+tensor.row],rax
    mov ecx,[r15+tensor.n]
    mul rcx
    test rdx,rdx
    jnz fail_gguf
    mov ecx,[r15+tensor.experts]
    mul rcx
    test rdx,rdx
    jnz fail_gguf
    mov [r15+tensor.bytes],rax
    lodsq
    mov [r15+tensor.offset],rax
    mov [r15+tensor.gguf_off],rax
    mov eax,[r15+tensor.k]
    mov [r15+tensor.full_k],eax
    mov eax,[r15+tensor.n]
    mov [r15+tensor.full_n],eax
    mov rax,[r15+tensor.row]
    mov [r15+tensor.full_row],rax
    mov dword [r15+tensor.shard_kind],0
    add r15,tensor_size
    dec r14
    jnz .tensor
    mov r13,rsi
    lea rdi,[key_alignment]
    call gg_meta
    mov ecx,32
    test rax,rax
    jz .align
    cmp dword [rax],4
    jne fail_gguf
    mov ecx,[rax+4]
    test ecx,ecx
    jz fail_gguf
    lea edx,[rcx-1]
    test edx,ecx
    jnz fail_gguf
.align:
    sub r13,[file_base]
    lea r13,[r13+rcx-1]
    neg rcx
    and r13,rcx
    add r13,[file_base]
    mov [data_base],r13
    mov rax,[file_end]
    sub rax,r13
    jc fail_gguf
    mov [data_bytes],rax
    lea r15,[tensor_index]
    mov r14,[tensor_count]
.span:
    mov rcx,rax
    sub rcx,[r15+tensor.offset]
    jc fail_gguf
    cmp rcx,[r15+tensor.bytes]
    jb fail_gguf
    add r15,tensor_size
    dec r14
    jnz .span
    lea rdi,[key_arch]
    call gg_meta
    test rax,rax
    jz fail_gguf
    cmp dword [rax],8
    jne fail_gguf
    lea rsi,[rax+4]
    lea rdi,[arch_dense]
    call gg_equal
    je .ok
    lea rdi,[arch_moe]
    call gg_equal
    jne fail_gguf
.ok:
    ret
; Compare C string RDI and length-prefixed mapped string RSI. Preserve inputs.
gg_equal:
    xor ecx,ecx
.loop:
    cmp rcx,[rsi]
    je .end
    mov al,[rdi+rcx]
    test al,al
    jz .short
    cmp al,[rsi+rcx+8]
    jne .ret
    inc rcx
    jmp .loop
.end:
    cmp byte [rdi+rcx],0
.ret:
    ret
.short:
    cmp rcx,[rsi]
    ret
gg_meta:
    lea r8,[metadata]
    mov r9,[meta_count]
    mov r10d,16
    jmp gg_lookup
gg_tensor:
    lea r8,[tensor_index]
    mov r9,[tensor_count]
    mov r10d,tensor_size
gg_lookup:
    test r9,r9
    jz .absent
    mov rsi,[r8]
    call gg_equal
    je .found
    add r8,r10
    dec r9
    jmp gg_lookup
.absent:
    xor eax,eax
    ret
.found:
    mov rax,r8
    cmp r10d,16
    cmove rax,[r8+8]
    ret
fail_gguf:
    lea rdi,[bad_gguf]
    jmp fatal
