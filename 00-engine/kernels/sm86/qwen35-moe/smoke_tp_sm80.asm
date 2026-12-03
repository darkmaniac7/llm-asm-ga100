; smoke_tp_sm80.asm - Standalone GA100 (SM80) Multi-GPU AllReduce smoke test.
; Exercises gpu_init_multi, optional --p2p (NV50_P2P + UVM_ENABLE_PEER_ACCESS
; with coherent sysmem fallback), simultaneous multi-rank QMDV02_04 launch,
; per-rank monotonic STG/LDG.STRONG.SYS barrier (zero PCIe AtomicOps), and
; bit-exact FP32 AllReduce verification across all TP ranks.
;
; Usage: build/smoke_tp_sm80 --gpus 0,1[,2,3,...] [--p2p]

bits 64
default rel

%include "nvrm_consts.inc"
%include "sass_sm86.inc"

extern g_gpu, g_gpu_tp, g_ar_cpu, g_ar_va, g_ar_p2p_active
extern gpu_init_multi, gpu_set_rank, gpu_enable_p2p
extern gpu_alloc, gpu_fill_qmd_base, gpu_submit_compute, gpu_dma_copy
extern sys_write_str, sys_print_u64, sys_print_hex64, str_eq

%define SMOKE_ELEMS     2048
%define SMOKE_BYTES     (SMOKE_ELEMS * 4)

section .rodata
arg_gpus:       db "--gpus", 0
arg_p2p:        db "--p2p", 0
msg_usage:      db "Usage: smoke_tp_sm80 --gpus A,B,... [--p2p]", 10, 0
msg_init_fail:  db "SMOKE_TP FAIL: gpu_init_multi step=", 0
msg_err_hex:    db " rm_err=", 0
msg_tmout:      db "SMOKE_TP FAIL: timeout on rank=", 0
msg_sem:        db " sem=", 0
msg_mismatch:   db "SMOKE_TP FAIL: rank=", 0
msg_idx:        db " idx=", 0
msg_got:        db " got=", 0
msg_exp:        db " exp=", 0
msg_pass:       db "SMOKE_TP PASS tp=", 0
msg_mode_sys:   db " mode=sysmem", 10, 0
msg_mode_p2p:   db " mode=p2p", 10, 0
msg_nl:         db 10, 0
f32_quarter:    dd 0.25
f32_one:        dd 1.0

section .bss
alignb 8
gpu_indices:    resd MAX_TP
tp_count:       resd 1
want_p2p:       resd 1
ctrl_va:        resq MAX_TP
prog_va:        resq MAX_TP
out_va:         resq MAX_TP

section .text
global _start
_start:
    mov     r15, [rsp]                  ; argc
    lea     r14, [rsp + 8]              ; argv
    dec     r15
    add     r14, 8
    mov     dword [tp_count], 0
    mov     dword [want_p2p], 0

.arg_lp:
    test    r15, r15
    jz      .args_done
    mov     r13, [r14]
    add     r14, 8
    dec     r15

    mov     rdi, r13
    lea     rsi, [arg_gpus]
    call    str_eq
    test    eax, eax
    jnz     .parse_gpus

    mov     rdi, r13
    lea     rsi, [arg_p2p]
    call    str_eq
    test    eax, eax
    jnz     .set_p2p

    jmp     .usage

.set_p2p:
    mov     dword [want_p2p], 1
    jmp     .arg_lp

.parse_gpus:
    test    r15, r15
    jz      .usage
    mov     rsi, [r14]
    add     r14, 8
    dec     r15
    xor     ecx, ecx                    ; parsed count
.gpu_tok:
    cmp     ecx, MAX_TP
    jae     .usage
    xor     eax, eax
    xor     edx, edx                    ; digit seen flag
.gpu_dig:
    movzx   r8d, byte [rsi]
    cmp     r8b, '0'
    jb      .gpu_sep
    cmp     r8b, '9'
    ja      .gpu_sep
    sub     r8d, '0'
    imul    eax, eax, 10
    add     eax, r8d
    mov     edx, 1
    inc     rsi
    jmp     .gpu_dig
.gpu_sep:
    test    edx, edx
    jz      .usage
    cmp     eax, 64
    jae     .usage
    mov     [gpu_indices + rcx*4], eax
    inc     ecx
    cmp     byte [rsi], ','
    jne     .gpu_end
    inc     rsi
    jmp     .gpu_tok
.gpu_end:
    cmp     byte [rsi], 0
    jne     .usage
    mov     [tp_count], ecx
    jmp     .arg_lp

.args_done:
    mov     eax, [tp_count]
    test    eax, eax
    jz      .usage

    ; Initialize all TP GPUs + shared 16 MiB coherent sysmem AllReduce buffer
    lea     rdi, [gpu_indices]
    mov     esi, [tp_count]
    call    gpu_init_multi
    test    rax, rax
    jns     .init_ok

    push    rax
    lea     rdi, [msg_init_fail]
    call    sys_write_str
    pop     rdi
    neg     rdi
    call    sys_print_u64
    lea     rdi, [msg_err_hex]
    call    sys_write_str
    mov     edi, [g_gpu + 84]
    call    sys_print_hex64
    lea     rdi, [msg_nl]
    call    sys_write_str
    mov     edi, 1
    mov     eax, SYS_exit_group
    syscall

.init_ok:
    cmp     dword [want_p2p], 0
    je      .setup_ranks
    call    gpu_enable_p2p

.setup_ranks:
    xor     ebx, ebx                    ; r = 0..tp-1
.setup_lp:
    cmp     ebx, [tp_count]
    jae     .launch_all
    mov     edi, ebx
    call    gpu_set_rank

    ; 64 KiB sysmem control/QMD/cbuf/pushbuf/sem/readback
    mov     rdi, 0x10000
    mov     rsi, (1 | 2 | 8)
    call    gpu_alloc
    test    rax, rax
    jz      .alloc_err
    mov     [ctrl_va + rbx*8], rax
    mov     r13, rax

    ; 4 KiB BAR-mapped VRAM for SASS kernel code
    mov     rdi, 0x1000
    mov     rsi, (2 | 16)
    call    gpu_alloc
    test    rax, rax
    jz      .alloc_err
    mov     [prog_va + rbx*8], rax
    mov     r12, rax

    ; Copy SASS kernel into rank VRAM
    mov     rdi, r12
    lea     rsi, [sass_smoke_tp_sm80]
    mov     rcx, SASS_SMOKE_TP_SIZE
    rep     movsb
    sfence

    ; 64 KiB pure VRAM output buffer for 2048 verified FP32 results
    mov     rdi, 0x10000
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .alloc_err
    mov     [out_va + rbx*8], rax
    mov     r14, rax

    ; Fill GA100 QMDV02_04 at r13+0, cbuf0 at r13+0x100
    mov     rdi, r13
    mov     rsi, r12
    mov     rdx, SASS_SMOKE_TP_SIZE
    lea     rcx, [r13 + 0x100]
    mov     r8d, 32                     ; regs = 32
    mov     r9d, 1024                   ; shmem = 1024
    call    gpu_fill_qmd_base

    ; Grid = (1, 1, 1), Block = (256, 1, 1)
    mov     dword [r13 + 12*4], 1
    mov     dword [r13 + 13*4], 1
    mov     dword [r13 + 14*4], 1
    mov     word  [r13 + 74], 256

    ; Enable QMDV02_04 RELEASE0 -> r13+0x2000 = 0x12345678 + SYSMEMBAR
    or      dword [r13 + 4*4], QMD_REL0_ENABLE_DW4
    mov     dword [r13 + 11*4], QMD_DW11_SYSMEMBAR
    or      dword [r13 + 33*4], (1 << 18) ; CBUF0 invalidate
    lea     rax, [r13 + 0x2000]
    mov     qword [rax], 0
    mov     [r13 + 23*4], eax
    shr     rax, 32
    and     eax, 0xff
    or      eax, QMD_REL0_ONE_WORD
    mov     [r13 + 24*4], eax
    mov     dword [r13 + 25*4], 0x12345678

    ; Kernel arguments at cbuf0+0x160
    mov     rax, [g_ar_va + rbx*8]
    mov     [r13 + 0x100 + 0x160], rax  ; ar_va
    mov     [r13 + 0x100 + 0x168], r14  ; out_va
    mov     [r13 + 0x100 + 0x170], ebx  ; rank
    mov     eax, [tp_count]
    mov     [r13 + 0x100 + 0x174], eax  ; tp
    mov     dword [r13 + 0x100 + 0x178], 1 ; seq = 1

    ; Pushbuffer at r13+0x1000
    lea     r8, [r13 + 0x1000]
    mov     dword [r8 + 0],  NVM_HDR(1, NVC7C0_INV_SHADER_CACHES_NO_WFI, 1)
    mov     dword [r8 + 4],  NVC7C0_INV_ALL_CACHES_VAL
    mov     dword [r8 + 8],  NVM_HDR(1, NVC7C0_INVALIDATE_SKED_CACHES, 1)
    mov     dword [r8 + 12], 0
    mov     dword [r8 + 16], NVM_HDR(1, NVC7C0_SEND_PCAS_A, 1)
    mov     rax, r13
    shr     rax, 8
    mov     [r8 + 20], eax
    mov     dword [r8 + 24], NVM_HDR(1, NVC7C0_SEND_SIGNALING_PCAS2_B, 1)
    mov     dword [r8 + 28], NVC7C0_PCAS_PREFETCH_SCHEDULE
    sfence

    inc     ebx
    jmp     .setup_lp

    ; Phase 1: Kick ALL TP ranks back-to-back before waiting on ANY rank!
.launch_all:
    xor     ebx, ebx
.kick_lp:
    cmp     ebx, [tp_count]
    jae     .wait_all
    mov     edi, ebx
    call    gpu_set_rank
    mov     rdi, [ctrl_va + rbx*8]
    add     rdi, 0x1000
    mov     esi, 8
    call    gpu_submit_compute
    inc     ebx
    jmp     .kick_lp

    ; Phase 2: Wait for every rank RELEASE0 == 0x12345678
.wait_all:
    xor     ebx, ebx
.wait_rank:
    cmp     ebx, [tp_count]
    jae     .verify_all
    mov     r13, [ctrl_va + rbx*8]
    mov     rcx, 50000000
.spin:
    lfence
    mov     eax, [r13 + 0x2000]
    cmp     eax, 0x12345678
    je      .rank_done
    pause
    dec     rcx
    jnz     .spin

    lea     rdi, [msg_tmout]
    call    sys_write_str
    mov     edi, ebx
    call    sys_print_u64
    lea     rdi, [msg_sem]
    call    sys_write_str
    mov     edi, [r13 + 0x2000]
    call    sys_print_hex64
    lea     rdi, [msg_nl]
    call    sys_write_str
    mov     edi, 3
    mov     eax, SYS_exit_group
    syscall

.rank_done:
    inc     ebx
    jmp     .wait_rank

    ; Phase 3: DMA back and verify exact FP32 sum for all ranks and all 2048 floats
.verify_all:
    xor     ebx, ebx
.ver_rank:
    cmp     ebx, [tp_count]
    jae     .all_pass
    mov     edi, ebx
    call    gpu_set_rank
    mov     r13, [ctrl_va + rbx*8]
    lea     rdi, [r13 + 0x3000]
    mov     rsi, [out_va + rbx*8]
    mov     rdx, SMOKE_BYTES
    call    gpu_dma_copy

    lea     r8, [r13 + 0x3000]
    xor     ecx, ecx                    ; i = 0..2047
    mov     r9d, [tp_count]
.ver_elem:
    cmp     ecx, SMOKE_ELEMS
    jae     .ver_next_rank
    ; Expected = sum_{p=0..tp-1} ((p+1)*1.0f + i*0.25f) in exact fixed p=0..tp-1 order
    cvtsi2ss xmm2, ecx
    mulss   xmm2, [f32_quarter]         ; i * 0.25f
    xorps   xmm0, xmm0                  ; acc = 0.0f
    xor     edx, edx                    ; p = 0..tp-1
.exp_lp:
    lea     eax, [edx + 1]
    cvtsi2ss xmm1, eax                  ; (p+1)*1.0f
    addss   xmm1, xmm2                  ; + i*0.25f
    addss   xmm0, xmm1
    inc     edx
    cmp     edx, r9d
    jb      .exp_lp

    movd    edx, xmm0
    mov     eax, [r8 + rcx*4]
    cmp     eax, edx
    jne     .mismatch
    inc     ecx
    jmp     .ver_elem

.ver_next_rank:
    inc     ebx
    jmp     .ver_rank

.mismatch:
    push    rdx
    push    rax
    push    rcx
    lea     rdi, [msg_mismatch]
    call    sys_write_str
    mov     edi, ebx
    call    sys_print_u64
    lea     rdi, [msg_idx]
    call    sys_write_str
    pop     rdi
    call    sys_print_u64
    lea     rdi, [msg_got]
    call    sys_write_str
    pop     rdi
    call    sys_print_hex64
    lea     rdi, [msg_exp]
    call    sys_write_str
    pop     rdi
    call    sys_print_hex64
    lea     rdi, [msg_nl]
    call    sys_write_str
    mov     edi, 2
    mov     eax, SYS_exit_group
    syscall

.all_pass:
    lea     rdi, [msg_pass]
    call    sys_write_str
    mov     edi, [tp_count]
    call    sys_print_u64
    lea     rdi, [msg_mode_sys]
    cmp     dword [g_ar_p2p_active], 0
    je      .print_mode
    lea     rdi, [msg_mode_p2p]
.print_mode:
    call    sys_write_str
    xor     edi, edi
    mov     eax, SYS_exit_group
    syscall

.usage:
    lea     rdi, [msg_usage]
    call    sys_write_str
    mov     edi, 1
    mov     eax, SYS_exit_group
    syscall

.alloc_err:
    mov     edi, 1
    mov     eax, SYS_exit_group
    syscall

; ============================================================================
; SM80 Multi-GPU Smoke AllReduce Kernel (1 CTA x 256 threads, regs = 32)
;   c0[0x160] u64 ar_va   (flags[r] at +r*64, data slot 0 at +0x200000)
;   c0[0x168] u64 out_va  (2048 FP32 outputs in rank VRAM)
;   c0[0x170] u32 rank    (0..tp-1)
;   c0[0x174] u32 tp      (1..8)
;   c0[0x178] u32 seq     (monotonic arrival sequence, e.g. 1)
; ============================================================================
section .sass alloc noexec nowrite align=256
sass_smoke_tp_sm80:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_MOV_C0            R2, 0x160, CTRL_ALU(1)          ; ar_va
    S_MOV_C0            R3, 0x164, CTRL_ALU(1)
    S_MOV_C0            R4, 0x168, CTRL_ALU(1)          ; out_va
    S_MOV_C0            R5, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R6, 0x170, CTRL_ALU(1)          ; rank
    S_MOV_C0            R7, 0x174, CTRL_ALU(1)          ; tp
    S_MOV_C0            R8, 0x178, CTRL_ALU(1)          ; seq
    S_MOV_I             R10, 0x3e800000, CTRL_ALU(1)    ; 0.25f
    S_MOV_I             R24, 1, CTRL_ALU(6)             ; const 1

    ; R9 = (float)(rank + 1)
    S_IADD3_I           R9, R6, 1, RZ, CTRL_ALU(6)
    S_I2F_S32           R9, R9, CTRL_WR(1, 2)

    ; R16:R17 = ar_va + AR_SLOT0_OFF (0x200000)
    S_IMAD_WIDE_U32_I   R16, R24, AR_SLOT0_OFF, R2, CTRL_ALU(1)

    ; Phase 1: Write own 8 values i = tid + k*256 (k=0..7) -> ar_slot0[rank*2048 + i]
    S_IMAD_I            R15, R6, SMOKE_ELEMS, R0, CTRL_WAIT(1, 6) ; wait tid bar 0
    S_IMAD_WIDE_U32_I   R18, R15, 4, R16, CTRL_ALU(1)   ; my_buf_ptr
    S_MOV_R             R12, R0, CTRL_ALU(1)            ; i = tid
    S_MOV_I             R11, 0, CTRL_ALU(6)             ; k = 0
    S_NOP               CTRL_WAIT(2, 1)                 ; wait R9 I2F bar 1

.wr_lp:
    S_I2F_S32           R13, R12, CTRL_WR(0, 2)         ; (float)i (XU bar 0)
    S_FFMA_R            R14, R13, R10, R9, CTRL_WAIT(1, 6) ; val = i*0.25f + (rank+1)
    S_STG_E_STRONG_SYS  R18, 0, R14, CTRL_RD(1, 6)
    S_IMAD_WIDE_U32_I   R18, R24, 1024, R18, CTRL_WAIT(2, 1) ; += 256*4 (wait STG rd bar 1)
    S_IADD3_I           R12, R12, 256, RZ, CTRL_ALU(1)
    S_IADD3_I           R11, R11, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P0, R11, 8, CTRL_YLD(13)
    S_BRA               .wr_lp, PRED_P0, CTRL_ALU(5)

    ; Phase 2: System-scope release + per-rank monotonic flag barrier (zero AtomicOps!)
    S_MEMBAR_ALL_SYS    CTRL_ALU(5)
    S_ERRBAR            CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_BRA               .sync_done, PRED_P0, CTRL_ALU(5)

    ; Thread 0: publish flags[rank*64] = seq
    S_IMAD_WIDE_U32_I   R20, R6, 64, R2, CTRL_ALU(6)
    S_STG_E_STRONG_SYS  R20, 0, R8, CTRL_RD(1, 6)

    ; Thread 0: poll flags[p*64] >= seq for all p = 0..tp-1
    S_MOV_R             R20, R2, CTRL_WAIT(2, 1)        ; wait STG rd bar 1
    S_MOV_R             R21, R3, CTRL_ALU(1)
    S_MOV_I             R22, 0, CTRL_ALU(6)             ; p = 0
.poll_peer:
    S_LDG_E_STRONG_SYS  R23, R20, 0, CTRL_WR(2, 4)
    S_ISETP_U32_R       CMP_LT, P1, R23, R8, CTRL_WAIT_YLD(4, 13)
    S_BRA               .poll_peer, PRED_P1, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R20, R24, 64, R20, CTRL_ALU(1)
    S_IADD3_I           R22, R22, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R22, R7, CTRL_YLD(13)
    S_BRA               .poll_peer, PRED_P1, CTRL_ALU(5)

.sync_done:
    S_BAR_SYNC          CTRL_ALU(6)
    S_CCTL_IVALL        CTRL_ALU(5)

    ; Phase 3: Sum all p = 0..tp-1 in fixed order for each of 8 indices -> out_va[i]
    S_IMAD_WIDE_U32_I   R18, R0, 4, R4, CTRL_ALU(1)     ; out_ptr = out_va + tid*4
    S_MOV_R             R12, R0, CTRL_ALU(1)            ; i = tid
    S_MOV_I             R11, 0, CTRL_ALU(6)             ; k = 0
.sum_k:
    S_MOV_I             R14, 0, CTRL_ALU(1)             ; acc = 0.0f
    S_MOV_I             R22, 0, CTRL_ALU(1)             ; p = 0
    S_IMAD_WIDE_U32_I   R20, R12, 4, R16, CTRL_ALU(6)   ; src_ptr = ar_slot0 + i*4
.sum_p:
    S_LDG_E_STRONG_SYS  R23, R20, 0, CTRL_WR_RD_WAIT(2, 3, 0, 4)
    S_IMAD_WIDE_U32_I   R20, R24, SMOKE_BYTES, R20, CTRL_WAIT(8, 1) ; wait rd bar 3
    S_IADD3_I           R22, R22, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R22, R7, CTRL_YLD(13)
    S_FADD_R            R14, R14, R23, CTRL_WAIT(4, 6)  ; wait data bar 2
    S_BRA               .sum_p, PRED_P1, CTRL_ALU(5)

    S_STG_E             R18, 0, R14, CTRL_RD(1, 6)
    S_IMAD_WIDE_U32_I   R18, R24, 1024, R18, CTRL_WAIT(2, 1) ; wait STG rd bar 1
    S_IADD3_I           R12, R12, 256, RZ, CTRL_ALU(1)
    S_IADD3_I           R11, R11, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P0, R11, 8, CTRL_YLD(13)
    S_BRA               .sum_k, PRED_P0, CTRL_ALU(5)

    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
sass_smoke_tp_sm80_end:
SASS_SMOKE_TP_SIZE equ (sass_smoke_tp_sm80_end - sass_smoke_tp_sm80)
