section .rodata
bad_gpu: db 'GPU selection, initialization or VRAM allocation failed',10,0
section .bss
alignb 64
; --- Contiguous per-rank GPU context block (swapped by select_rank in TP mode) ---
rank_ctx_begin:
ctrl: resq 1
qmd_pool: resq 1
dec_pool: resq 1
sequence: resq 1
pending: resq 1
dec_long: resb 1
dec_ready: resb 1
dec_linked: resb 1
dec_inv_all: resb 1
alignb 8
dec_fwd_cnt: resq 1
dec_tot_cnt: resq 1
program: resq 1
stage: resq 1
weights: resq 1
ar_seq_va: resq 1
imma_base: resq 1
state_ptrs: resq 64*2
; 28 activation/MoE pointers (rebased together in graph_alloc_rank)
sx: resq 1
sx_norm: resq 1
sqkv: resq 1
sz: resq 1
sa: resq 1
sb: resq 1
sconv: resq 1
sq: resq 1
sk: resq 1
sv: resq 1
sout: resq 1
snorm: resq 1
sgate: resq 1
sup: resq 1
sdn: resq 1
sroute: resq 1
ssroute: resq 1
sids: resq 1
sprob: resq 1
srouted: resq 1
s_exp_cnt: resq 1
s_exp_off: resq 1
s_sorted_tok: resq 1
s_sorted_slot: resq 1
s_sorted_prob: resq 1
s_moe_out: resq 1
sids_tp: resq 1
sprob_tp: resq 1
imma_q: resq 1
imma_sc: resq 1
logits: resq 1
state_va: resq 1
token_ids_va: resq 1
rope_va: resq 1
head_in: resq 1
alignb 8
rank_ctx_end:
RANK_CTX_BYTES equ (rank_ctx_end - rank_ctx_begin)
%if RANK_CTX_BYTES > 2048
%error "rank_ctx exceeds 2048 bytes"
%endif

alignb 64
rank_ctx_store: resb MAX_TP * 2048

alignb 64
qmd_host: resb 4096*1024
args: resq 32
grid_y: resd 1
grid_z: resd 1
k_block_x: resd 1
k_regs: resd 1
k_shmem: resd 1
k_smem_cfg: resd 1
k_prefetch: resd 1
target_pool: resq 1

section .text
; Switch active per-rank host state + NVRM rank context. Preserves ALL registers.
select_rank:
    cmp dword [tp_count],1
    jbe .noop
    cmp edi,[cur_rank]
    je .noop
    push rax
    push rcx
    push rsi
    push rdi
    mov eax,[cur_rank]
    shl rax,11
    lea rdi,[rank_ctx_store+rax]
    lea rsi,[rank_ctx_begin]
    mov ecx,(RANK_CTX_BYTES >> 3)
    rep movsq
    mov eax,[rsp]
    mov [cur_rank],eax
    shl rax,11
    lea rsi,[rank_ctx_store+rax]
    lea rdi,[rank_ctx_begin]
    mov ecx,(RANK_CTX_BYTES >> 3)
    rep movsq
    mov edi,[cur_rank]
    call gpu_set_rank
    pop rdi
    pop rsi
    pop rcx
    pop rax
.noop:
    ret

; Stream arbitrary-sized host slice into current rank VRAM through 16 MiB [stage].
; RDI = dst_gpu_va, RSI = src_host_ptr, RDX = nbytes.
dma_upload_chunk:
    push rbx
    push r12
    push r13
    push r14
    mov r12,rdi
    mov r13,rsi
    mov r14,rdx
.lp:
    test r14,r14
    jz .done
    mov ebx,16<<20
    cmp r14,rbx
    cmovb rbx,r14
    mov rdi,[stage]
    mov rsi,r13
    mov rdx,rbx
    call stream_to_gpu
    mov rdi,r12
    mov rsi,[stage]
    mov rdx,rbx
    call gpu_dma_copy
    add r12,rbx
    add r13,rbx
    sub r14,rbx
    jmp .lp
.done:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; Upload one sharded/replicated tensor into current rank VRAM (RDI = tensor*).
upload_one_tensor:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,40

    mov rbx,rdi                     ; tensor*
    mov r12,[rbx+tensor.gguf_off]
    add r12,[data_base]             ; src_base (pristine read-only GGUF mmap)
    mov r13,[rbx+tensor.offset]
    add r13,[weights]               ; dst_va
    mov eax,[rbx+tensor.shard_kind]
    cmp eax,0
    je .k_repl
    cmp eax,1
    je .k_qkv
    cmp eax,2
    je .k_dn_v_row
    cmp eax,3
    je .k_dn_v_1d
    cmp eax,4
    je .k_col_dn
    cmp eax,5
    je .k_row_slice
    cmp eax,6
    je .k_kv_slice
    cmp eax,7
    je .k_col_wo
    jmp .done

.k_repl:
    mov rdi,r13
    mov rsi,r12
    mov rdx,[rbx+tensor.bytes]
    call dma_upload_chunk
    jmp .done

.k_row_slice:
    ; Contiguous row slice [rank * t.bytes .. (rank+1) * t.bytes)
    mov rdx,[rbx+tensor.bytes]
    mov eax,[cur_rank]
    imul rax,rdx
    lea rsi,[r12+rax]
    mov rdi,r13
    call dma_upload_chunk
    jmp .done

.k_kv_slice:
    ; KV-head slice: kv_start = (rank * full_nkv) / tp_count
    mov eax,[cur_rank]
    imul rax,[full_nkv]
    mov ecx,[tp_count]
    xor edx,edx
    div rcx
    imul rax,[hdim]
    imul rax,[rbx+tensor.row]
    lea rsi,[r12+rax]
    mov rdi,r13
    mov rdx,[rbx+tensor.bytes]
    call dma_upload_chunk
    jmp .done

.k_qkv:
    ; DeltaNet QKV / CONV: [Q_r | K_r | V_{g=0..G-1, r}]
    mov r14,[rbx+tensor.full_row]   ; row_bytes
    mov r15,[keywidth]
    imul r15,r14                    ; q_len = keywidth * row_bytes
    mov eax,[cur_rank]
    imul rax,r15                    ; rank_q_off = rank * q_len
    mov [rsp+0],rax
    mov rbp,[full_keywidth]
    imul rbp,r14                    ; full_k_bytes = full_keywidth * row_bytes

    ; 1. Q slice
    mov rdi,r13
    lea rsi,[r12+rax]
    mov rdx,r15
    call dma_upload_chunk
    add r13,r15

    ; 2. K slice
    mov rax,[rsp+0]
    lea rsi,[r12+rbp]
    add rsi,rax
    mov rdi,r13
    mov rdx,r15
    call dma_upload_chunk
    add r13,r15

    ; 3. V slices across dn_groups (v_heads g*full_hkey + rank*hkey .. +hkey)
    lea r12,[r12+rbp*2]             ; V base in GGUF
    xor ecx,ecx                     ; g = 0..dn_groups-1
    mov [rsp+8],rcx
.qkv_v_lp:
    mov rcx,[rsp+8]
    cmp rcx,[dn_groups]
    jae .done
    mov rax,rcx
    imul rax,rbp
    add rax,[rsp+0]
    lea rsi,[r12+rax]
    mov rdi,r13
    mov rdx,r15
    call dma_upload_chunk
    add r13,r15
    inc qword [rsp+8]
    jmp .qkv_v_lp

.k_dn_v_row:
    ; DeltaNet V-group row slice (Z, ALPHA, BETA): G groups of (full_n/G) rows
    mov eax,[rbx+tensor.full_n]
    xor edx,edx
    div qword [dn_groups]
    imul rax,[rbx+tensor.row]
    mov rbp,rax                     ; grp_stride_bytes
    mov eax,[rbx+tensor.n]
    xor edx,edx
    div qword [dn_groups]
    imul rax,[rbx+tensor.row]
    mov r15,rax                     ; chunk_bytes
    mov eax,[cur_rank]
    imul rax,r15
    mov [rsp+0],rax                 ; rank_off_in_grp
    xor ecx,ecx
    mov [rsp+8],rcx
.dnv_lp:
    mov rcx,[rsp+8]
    cmp rcx,[dn_groups]
    jae .done
    mov rax,rcx
    imul rax,rbp
    add rax,[rsp+0]
    lea rsi,[r12+rax]
    mov rdi,r13
    mov rdx,r15
    call dma_upload_chunk
    add r13,r15
    inc qword [rsp+8]
    jmp .dnv_lp

.k_dn_v_1d:
    ; DeltaNet V-group 1D F32 slice (ACOEF, DT): G groups of (full_k/G)*4 bytes
    mov eax,[rbx+tensor.full_k]
    xor edx,edx
    div qword [dn_groups]
    shl rax,2
    mov rbp,rax                     ; grp_stride_bytes
    mov eax,[rbx+tensor.k]
    xor edx,edx
    div qword [dn_groups]
    shl rax,2
    mov r15,rax                     ; chunk_bytes
    mov eax,[cur_rank]
    imul rax,r15
    mov [rsp+0],rax
    xor ecx,ecx
    mov [rsp+8],rcx
.dn1d_lp:
    mov rcx,[rsp+8]
    cmp rcx,[dn_groups]
    jae .done
    mov rax,rcx
    imul rax,rbp
    add rax,[rsp+0]
    lea rsi,[r12+rax]
    mov rdi,r13
    mov rdx,r15
    call dma_upload_chunk
    add r13,r15
    inc qword [rsp+8]
    jmp .dn1d_lp

.k_col_dn:
    mov rax,[dn_groups]
    jmp .k_col_common
.k_col_wo:
    mov eax,1
.k_col_common:
    ; Column-sliced row repack (SO with G=dn_groups, WO with G=1).
    ; Packs rows into qmd_host (4 MiB host RAM buffer) and flushes via stage + DMA.
    ; [rsp+0]=G, [rsp+8]=grp_full, [rsp+16]=sub_bytes, [rsp+24]=rank_sub_off, [rsp+32]=pack_used
    mov [rsp+0],rax                 ; G
    mov rcx,rax
    mov rax,[rbx+tensor.full_row]
    xor edx,edx
    div rcx
    mov [rsp+8],rax                 ; grp_full = full_row / G
    mov rax,[rbx+tensor.row]
    xor edx,edx
    div rcx
    mov [rsp+16],rax                ; sub_bytes = local_row / G
    mov edx,[cur_rank]
    imul rax,rdx
    mov [rsp+24],rax                ; rank_sub_off = rank * sub_bytes
    mov qword [rsp+32],0            ; pack_used = 0

    xor r14d,r14d                   ; m = 0..t.n-1
    mov r15d,[rbx+tensor.n]
.col_row_lp:
    cmp r14d,r15d
    jae .col_flush_end
    ; Flush qmd_host if adding one row would exceed 4 MiB
    mov rax,[rsp+32]
    add rax,[rbx+tensor.row]
    cmp rax,(4<<20)
    jbe .col_pack_row
    mov rdx,[rsp+32]
    mov rdi,[stage]
    lea rsi,[qmd_host]
    call stream_to_gpu
    mov rdi,r13
    mov rsi,[stage]
    mov rdx,[rsp+32]
    call gpu_dma_copy
    add r13,[rsp+32]
    mov qword [rsp+32],0
.col_pack_row:
    ; Row source base = r12 + m * full_row
    mov rax,r14
    imul rax,[rbx+tensor.full_row]
    lea rbp,[r12+rax]
    mov rdi,[rsp+32]
    lea rdi,[qmd_host+rdi]
    xor r8d,r8d                     ; g = 0..G-1
.col_g_lp:
    cmp r8,[rsp+0]
    jae .col_g_done
    mov rax,r8
    imul rax,[rsp+8]
    add rax,[rsp+24]
    lea rsi,[rbp+rax]
    mov rcx,[rsp+16]
    rep movsb
    inc r8
    jmp .col_g_lp
.col_g_done:
    mov rax,[rbx+tensor.row]
    add [rsp+32],rax
    inc r14d
    jmp .col_row_lp

.col_flush_end:
    mov rdx,[rsp+32]
    test rdx,rdx
    jz .done
    mov rdi,[stage]
    lea rsi,[qmd_host]
    call stream_to_gpu
    mov rdi,r13
    mov rsi,[stage]
    mov rdx,[rsp+32]
    call gpu_dma_copy

.done:
    add rsp,40
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; Upload all tensors into current rank VRAM
upload_rank_weights:
    push r12
    push r13
    mov rdi,[sharded_weight_bytes]
    xor esi,esi
    call alloc_checked
    mov [weights],rax
    xor r12d,r12d
    lea r13,[tensor_index]
.t_lp:
    cmp r12,[tensor_count]
    jae .t_tied
    mov rdi,r13
    call upload_one_tensor
    add r13,tensor_size
    inc r12
    jmp .t_lp
.t_tied:
    cmp byte [lm_head_tied],0
    je .t_done
    lea rdi,[lm_head_copy]
    call upload_one_tensor
.t_done:
    pop r13
    pop r12
    ret

; Allocate per-rank common device buffers (ctrl, pools, program, stage, ar_seq_va).
init_rank_buffers:
    mov edi,1048576
    mov esi,1|2|8
    call alloc_checked
    mov [ctrl],rax
    mov edi,4<<20
    mov esi,2|8|16                  ; BAR-mapped VRAM for dynamic/prefill QMDs
    call alloc_checked
    mov [qmd_pool],rax
    mov edi,2<<20
    mov esi,2|8|16                  ; BAR-mapped VRAM for persistent decode QMD graph
    call alloc_checked
    mov [dec_pool],rax
    mov edi,sass_end
    sub edi,sass_begin
    add edi,4096
    mov esi,2|16
    call alloc_checked
    mov [program],rax
    mov rdi,rax
    mov esi,sass_begin
    mov ecx,sass_end
    sub ecx,esi
    rep movsb
    sfence
    mov edi,16<<20
    mov esi,2|16                    ; 16 MiB BAR window, then VRAM-to-VRAM DMA
    call alloc_checked
    mov [stage],rax
    mov qword [imma_base],0
    mov qword [ar_seq_va],0
    mov byte [dec_ready],0
    mov byte [dec_linked],0
    ret

; gpu_init already ranks NVRM CARD_INFO entries by PCI domain/bus/device/function.
device_init:
    cmp dword [tp_count],1
    ja .init_tp

    call gpu_init
    test rax,rax
    js fail_gpu
    call init_rank_buffers
    mov rdi,[data_bytes]
    xor esi,esi
    call alloc_checked
    mov [weights],rax
    mov rdi,rax
    mov rsi,[data_base]
    mov rdx,[data_bytes]
    call dma_upload_chunk
    jmp .init_defaults

.init_tp:
    push rbx
    lea rdi,[gpu_indices]
    mov esi,[tp_count]
    call gpu_init_multi
    test rax,rax
    js fail_gpu
    cmp byte [want_p2p],0
    je .tp_ranks
    call gpu_enable_p2p
.tp_ranks:
    xor ebx,ebx
.tp_lp:
    cmp ebx,[tp_count]
    jae .tp_done
    mov edi,ebx
    call select_rank
    call init_rank_buffers
    ; 4 KiB pure VRAM for per-rank monotonic AllReduce seq counter, zeroed via stage + DMA
    mov edi,4096
    xor esi,esi
    call alloc_checked
    mov [ar_seq_va],rax
    mov rdi,[stage]
    xor eax,eax
    mov ecx,64
    rep stosq
    sfence
    mov rdi,[ar_seq_va]
    mov rsi,[stage]
    mov edx,512
    call gpu_dma_copy
    call upload_rank_weights
    inc ebx
    jmp .tp_lp
.tp_done:
    xor edi,edi
    call select_rank
    pop rbx

.init_defaults:
    mov dword [grid_y],1
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],64
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    ret

; Copy to a CPU-visible GPU mapping. Non-temporal stores coalesce the
; write-combined PCIe transactions for both weights and QMDs.
stream_to_gpu:
    mov rcx,rdx
    shr rcx,6
    jz .tail
.stream:
    movdqu xmm0,[rsi]
    movdqu xmm1,[rsi+16]
    movdqu xmm2,[rsi+32]
    movdqu xmm3,[rsi+48]
    movntdq [rdi],xmm0
    movntdq [rdi+16],xmm1
    movntdq [rdi+32],xmm2
    movntdq [rdi+48],xmm3
    add rsi,64
    add rdi,64
    dec rcx
    jnz .stream
.tail:
    mov rcx,rdx
    and ecx,63
    rep movsb
    sfence
    ret
alloc_checked:
    call gpu_alloc
    test rax,rax
    jz fail_gpu
    ret
fail_gpu:
    lea rdi,[bad_gpu]
    jmp fatal

; Legacy 32-thread launch wrapper (used by fallback kernels).
launch:
    mov dword [k_block_x],32
    mov dword [k_regs],64
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
; Configurable launch: EDI = linked SASS symbol, ESI = grid_x.
; Caller fills args, grid_y, grid_z, k_block_x, k_regs, k_shmem, k_smem_cfg, k_prefetch.
; Targets [qmd_pool] unless building persistent decode graph ([target_pool]).
launch_ex:
%ifdef PROFILE_QMD
    mov rax,[pending]
    cmp eax,4096
    jae bad_shape
    mov edx,edi
    or edx,[profile_group]
    mov [profile_ids+rax*4],edx
%endif
    push rbx
    push rsi
    sub edi,sass_begin
    mov rsi,[program]
    add rsi,rdi
    mov ebx,[pending]
    cmp ebx,4096
    jae bad_shape
    shl ebx,10
    add rbx,qmd_host
    mov rdi,rbx
    mov edx,[k_prefetch]
    lea rcx,[rbx+0x100]
    mov r8d,[k_regs]
    mov r9d,[k_shmem]
    call gpu_fill_qmd_base
    ; Override smem_cfg if != 9 (e.g., 17 = 64KB SMEM for HMMA prefill)
    mov eax,[k_smem_cfg]
    cmp eax,9
    je .cfg_ok
    mov ecx,[rbx+17*4]
    and ecx,~(0x3f<<18)
    mov edx,eax
    shl edx,18
    or ecx,edx
    mov [rbx+17*4],ecx
    mov ecx,[rbx+20*4]
    and ecx,~(0x3f<<17)
    shl eax,17
    or ecx,eax
    mov [rbx+20*4],ecx
.cfg_ok:
    mov rax,rbx
    sub rax,qmd_host
    add rax,[target_pool]
    cmp qword [pending],0
    je .root
    mov rdx,rax
    shr rdx,8
    mov [rbx-1024+QMD_DEP0_PTR_OFF],edx
    or dword [rbx-1024+QMD_DEP0_CTRL_OFF],QMD_DEP0_LINK
.root:
    add rax,256
    mov [rbx+32*4],eax
    shr rax,32
    or eax,(0x30<<19)
    mov rdx,[target_pool]
    cmp rdx,[dec_pool]
    je .cbuf_noinv
    or eax,(1<<18)
.cbuf_noinv:
    mov [rbx+33*4],eax
    pop rax
    mov [rbx+48],eax
    mov eax,[grid_y]
    mov [rbx+52],eax
    mov eax,[grid_z]
    mov [rbx+56],eax
    mov ax,[k_block_x]
    mov [rbx+74],ax
    lea rdi,[rbx+0x260]
    lea rsi,[args]
    mov ecx,32
    rep movsq
    inc qword [pending]
    pop rbx
    ret

; Write 8-dword compute pushbuffer at [ctrl]+0x1000 for root QMD RDI and cache-inv ESI.
write_pushbuf_cur:
    mov r8,[ctrl]
    add r8,0x1000
    mov dword [r8],NVM_HDR(1,NVC7C0_INV_SHADER_CACHES_NO_WFI,1)
    mov [r8+4],esi
    mov dword [r8+8],NVM_HDR(1,NVC7C0_INVALIDATE_SKED_CACHES,1)
    mov dword [r8+12],0
    mov dword [r8+16],NVM_HDR(1,NVC7C0_SEND_PCAS_A,1)
    mov rax,rdi
    shr rax,8
    mov [r8+20],eax
    mov dword [r8+24],NVM_HDR(1,NVC7C0_SEND_SIGNALING_PCAS2_B,1)
    mov dword [r8+28],NVC7C0_PCAS_PREFETCH_SCHEDULE
    sfence
    ret

; Submit pushbuffer pointing to RDI = root QMD VRAM VA and wait for [sequence] on active rank.
submit_and_wait:
    mov esi,NVC7C0_INV_ALL_CACHES_VAL
    call write_pushbuf_cur
    mov rdi,[ctrl]
    add rdi,0x1000
    mov esi,8
    call gpu_submit_compute
    mov rdi,[ctrl]
    add rdi,0x2000
    mov rsi,[sequence]
    jmp gpu_wait_u64

; Stage current rank's pending dynamic QMD graph from qmd_host -> qmd_pool + write pushbuf
; WITHOUT ringing the doorbell yet (used for simultaneous multi-GPU kick!).
stage_rank_graph:
    push rbx
    mov rbx,[pending]
    test rbx,rbx
    jz .done
%ifdef PROFILE_QMD
    call profile_prepare
%endif
    dec rbx
    shl rbx,10
    add rbx,qmd_host
    mov dword [rbx+44],QMD_DW11_SYSMEMBAR
%ifdef GPU_TARGET_GA100
    or dword [rbx+16],QMD_REL0_ENABLE_DW4
    inc qword [sequence]
    mov rax,[ctrl]
    add rax,0x2000
    mov [rbx+92],eax
    shr rax,32
    or eax,QMD_REL0_ONE_WORD
    mov [rbx+96],eax
    mov eax,[sequence]
    mov [rbx+100],eax
%else
    inc qword [sequence]
    mov rax,[ctrl]
    add rax,0x2000
    mov [rbx+96],eax
    shr rax,32
    or eax,QMD_REL0_FLAGS_64B
    mov [rbx+100],eax
    mov rax,[sequence]
    mov [rbx+104],rax
%endif
    mov rdx,[pending]
    shl rdx,10
    mov rdi,[qmd_pool]
    mov esi,qmd_host
    call stream_to_gpu
    mov qword [pending],0
    mov rdi,[qmd_pool]
    mov esi,NVC7C0_INV_ALL_CACHES_VAL
    call write_pushbuf_cur
.done:
    pop rbx
    ret

; Kick all TP GPUs back-to-back (simultaneous execution), then wait for every rank!
kick_and_wait_all_ranks:
    push rbx
    xor ebx,ebx
.kick_lp:
    cmp ebx,[tp_count]
    jae .wait_start
    mov edi,ebx
    call select_rank
    mov rdi,[ctrl]
    add rdi,0x1000
    mov esi,8
    call gpu_submit_compute
    inc ebx
    jmp .kick_lp
.wait_start:
    xor ebx,ebx
.wait_lp:
    cmp ebx,[tp_count]
    jae .done
    mov edi,ebx
    call select_rank
    mov rdi,[ctrl]
    add rdi,0x2000
    mov rsi,[sequence]
    call gpu_wait_u64
    inc ebx
    jmp .wait_lp
.done:
    xor edi,edi
    call select_rank
    pop rbx
    ret

; Submit a complete linked dynamic device graph on the active rank only.
flush_rank_graph:
flush_graph:
    cmp qword [pending],0
    je .done
    call stage_rank_graph
    mov rdi,[ctrl]
    add rdi,0x1000
    mov esi,8
    call gpu_submit_compute
    mov rdi,[ctrl]
    add rdi,0x2000
    mov rsi,[sequence]
    call gpu_wait_u64
%ifdef PROFILE_QMD
    call profile_dump
%endif
.done:
    ret

; Finalize & upload the pre-baked persistent decode QMD graph once into active rank's dec_pool.
bake_decode_pool:
    push rbx
    mov rax,[pending]
    mov [dec_tot_cnt],rax
    mov rbx,[dec_tot_cnt]
    dec rbx
    shl rbx,10
    add rbx,qmd_host
    mov dword [rbx+44],QMD_DW11_SYSMEMBAR
%ifdef GPU_TARGET_GA100
    or dword [rbx+16],QMD_REL0_ENABLE_DW4
    mov rax,[ctrl]
    add rax,0x2000
    mov [rbx+92],eax
    shr rax,32
    or eax,QMD_REL0_ONE_WORD
    mov [rbx+96],eax
    mov dword [rbx+100],0
%else
    mov rax,[ctrl]
    add rax,0x2000
    mov [rbx+96],eax
    shr rax,32
    or eax,QMD_REL0_FLAGS_64B
    mov [rbx+100],eax
    mov qword [rbx+104],0
%endif
    mov rdx,[dec_tot_cnt]
    shl rdx,10
    mov rdi,[dec_pool]
    mov esi,qmd_host
    call stream_to_gpu
    mov qword [pending],0
    mov byte [dec_ready],1
    mov byte [dec_linked],1
    mov byte [dec_inv_all],1
    pop rbx
    ret

; Patch active rank's persistent decode pool tail QMD + write pushbuffer (EDI = run_head).
prep_decode_rank:
    push rbx
    inc qword [sequence]
    mov rbx,[dec_fwd_cnt]
    dec rbx
    shl rbx,10
    add rbx,[dec_pool]
    test edi,edi
    jz .fwd_only
    cmp byte [dec_linked],1
    je .patch_tot_seq
%ifdef GPU_TARGET_GA100
    mov dword [rbx+44],QMD_DW11_FLAGS
    mov eax,[rbx+QMD_DEP0_CTRL_OFF]
    and eax,~QMD_REL0_ENABLE_DW4
    or eax,QMD_DEP0_LINK
    mov [rbx+QMD_DEP0_CTRL_OFF],eax
    mov byte [dec_linked],1
.patch_tot_seq:
    mov rbx,[dec_tot_cnt]
    dec rbx
    shl rbx,10
    add rbx,[dec_pool]
    mov eax,[sequence]
    mov [rbx+100],eax
    jmp .write_pb
.fwd_only:
    cmp byte [dec_linked],0
    je .patch_fwd_seq
    mov eax,[rbx+QMD_DEP0_CTRL_OFF]
    and eax,~QMD_DEP0_LINK
    or eax,QMD_REL0_ENABLE_DW4
    mov [rbx+QMD_DEP0_CTRL_OFF],eax
    mov dword [rbx+44],QMD_DW11_SYSMEMBAR
    mov rax,[ctrl]
    add rax,0x2000
    mov [rbx+92],eax
    shr rax,32
    or eax,QMD_REL0_ONE_WORD
    mov [rbx+96],eax
    mov byte [dec_linked],0
.patch_fwd_seq:
    mov eax,[sequence]
    mov [rbx+100],eax
%else
    mov dword [rbx+100],0
    mov dword [rbx+44],QMD_DW11_FLAGS
    mov eax,[rbx+QMD_DEP0_CTRL_OFF]
    or eax,QMD_DEP0_LINK
    mov [rbx+QMD_DEP0_CTRL_OFF],eax
    mov byte [dec_linked],1
.patch_tot_seq:
    mov rbx,[dec_tot_cnt]
    dec rbx
    shl rbx,10
    add rbx,[dec_pool]
    mov rax,[sequence]
    mov [rbx+104],rax
    jmp .write_pb
.fwd_only:
    cmp byte [dec_linked],0
    je .patch_fwd_seq
    mov eax,[rbx+QMD_DEP0_CTRL_OFF]
    and eax,~QMD_DEP0_LINK
    mov [rbx+QMD_DEP0_CTRL_OFF],eax
    mov dword [rbx+44],QMD_DW11_SYSMEMBAR
    mov rax,[ctrl]
    add rax,0x2000
    mov [rbx+96],eax
    shr rax,32
    or eax,QMD_REL0_FLAGS_64B
    mov [rbx+100],eax
    mov byte [dec_linked],0
.patch_fwd_seq:
    mov rax,[sequence]
    mov [rbx+104],rax
%endif
.write_pb:
    mov esi,NVC7C0_INV_GLOBAL_DATA_VAL
    cmp byte [dec_inv_all],0
    je .inv_ok
    mov byte [dec_inv_all],0
    mov esi,NVC7C0_INV_ALL_CACHES_VAL
.inv_ok:
    mov rdi,[dec_pool]
    call write_pushbuf_cur
    pop rbx
    ret

; Execute pre-baked persistent decode graph across ALL TP GPUs in ONE BAR0 doorbell ring/rank!
; EDI = run_head (1 = full forward+head+argmax, 0 = forward only).
run_decode_pool:
    push rbx
    push r12
    mov r12d,edi
    cmp qword [position],1024
    setae al
    cmp al,[dec_long]
    je .geometry_ready
    call build_decode_graph
.geometry_ready:
    cmp dword [tp_count],1
    ja .run_tp
    mov edi,r12d
    call prep_decode_rank
    mov rdi,[ctrl]
    add rdi,0x1000
    mov esi,8
    call gpu_submit_compute
    mov rdi,[ctrl]
    add rdi,0x2000
    mov rsi,[sequence]
    call gpu_wait_u64
    pop r12
    pop rbx
    ret
.run_tp:
    xor ebx,ebx
.prep_lp:
    cmp ebx,[tp_count]
    jae .kick
    mov edi,ebx
    call select_rank
    mov edi,r12d
    call prep_decode_rank
    inc ebx
    jmp .prep_lp
.kick:
    call kick_and_wait_all_ranks
    pop r12
    pop rbx
    ret

%ifdef PROFILE_QMD
section .bss
profile_group: resd 1
profile_ids: resd 4096
profile_count: resq 1
section .text
profile_prepare:
%ifdef PROFILE_SINGLE
    cmp dword [profile_ids],k_profile_marker
    jne .skip
%else
    cmp qword [batch],1
    jbe .skip
%endif
    mov [profile_count],rbx
    mov edi,k_profile_marker
    mov esi,1
    call launch
    mov rdx,[ctrl]
    add rdx,0x10000
    mov rdi,qmd_host
    xor ecx,ecx
.stamp:
%ifdef GPU_TARGET_GA100
    or dword [rdi+16],QMD_REL0_ENABLE_DW4
    or dword [rdi+44],0x00004000
    mov rax,rdx
    mov [rdi+92],eax
    shr rax,32
    and eax,0xff
    mov [rdi+96],eax
    mov eax,[profile_ids+rcx*4]
    mov [rdi+100],eax
%else
    mov rax,rdx
    mov [rdi+96],eax
    shr rax,32
    or eax,0x00880000
    mov [rdi+100],eax
    mov eax,[profile_ids+rcx*4]
    mov [rdi+104],eax
%endif
    add rdx,16
    add rdi,1024
    inc ecx
    cmp rcx,rbx
    jb .stamp
    inc rbx
.skip:
    ret
profile_dump:
    mov rdx,[profile_count]
    test rdx,rdx
    jz .done
    shl rdx,4
    mov edi,2
    mov rsi,[ctrl]
    add rsi,0x10000
    call sys_write_all
    mov qword [profile_count],0
.done:
    ret
%endif
