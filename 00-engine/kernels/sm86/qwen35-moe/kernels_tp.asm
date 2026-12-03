; ============================================================================
; kernels_tp.asm - Multi-GPU Tensor-Parallel + Slot-Parallel MoE SASS Kernels
;   1. k_allreduce_f32_sm80    : Chunked double-buffered AllReduce (+ optional residual add)
;                                using per-rank monotonic STG/LDG.STRONG.SYS (zero AtomicOps)
;   2. k_moe_slice_slots_sm80  : Slot-parallel MoE compaction (selects slots s % TP == rank)
;   3. k_moe_scatter_sum_sm80  : Deterministic 128-bit MoE prefill scatter-sum (overwrite dst)
;   4. k_argmax_p2_tp_sm80     : Vocab-sharded argmax stage-2 -> (best_val, global_id) in sysmem
; ============================================================================

; ----------------------------------------------------------------------------
; 1. k_allreduce_f32_sm80
;    grid = (1, 1, 1), block = 256, regs = 40, shmem = 0x400
;    c0[0x160] u64 src_va        (local partial [total_floats] FP32, 16B aligned)
;    c0[0x168] u64 dst_va        (local output/residual [total_floats] FP32, 16B aligned)
;    c0[0x170] u64 ar_va         (shared 16 MiB buffer: flags at +r*64, slot0 +0x200000, slot1 +0x800000)
;    c0[0x178] u64 ar_seq_va     (rank-local u32 monotonic sequence counter in VRAM)
;    c0[0x180] u32 total_floats  (batch * dim, multiple of 4)
;    c0[0x184] u32 chunk_floats  (max floats/rank/chunk, multiple of 4, tp*chunk_floats*4 <= 6 MiB)
;    c0[0x188] u32 rank          (0..tp-1)
;    c0[0x18c] u32 tp            (1..8)
;    c0[0x190] u32 add_res       (0 = overwrite dst, 1 = dst += sum)
; ----------------------------------------------------------------------------
KERNEL k_allreduce_f32_sm80
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_MOV_C0            R2,  0x160, CTRL_ALU(1)         ; src_va
    S_MOV_C0            R3,  0x164, CTRL_ALU(1)
    S_MOV_C0            R4,  0x168, CTRL_ALU(1)         ; dst_va
    S_MOV_C0            R5,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R6,  0x170, CTRL_ALU(1)         ; ar_va
    S_MOV_C0            R7,  0x174, CTRL_ALU(1)
    S_MOV_C0            R8,  0x178, CTRL_ALU(1)         ; ar_seq_va
    S_MOV_C0            R9,  0x17c, CTRL_ALU(1)
    S_MOV_C0            R32, 0x180, CTRL_ALU(1)         ; total_floats
    S_MOV_C0            R33, 0x184, CTRL_ALU(1)         ; chunk_floats
    S_MOV_C0            R34, 0x188, CTRL_ALU(1)         ; rank
    S_MOV_C0            R35, 0x18c, CTRL_ALU(1)         ; tp
    S_MOV_C0            R36, 0x190, CTRL_ALU(1)         ; add_res
    S_MOV_I             R1,  1,     CTRL_ALU(4)         ; const 1

    ; Load current monotonic seq from *ar_seq_va
    S_LDG_E             R10, R8, 0, CTRL_WR(1, 1)
    S_SHL_I             R37, R0, 2, CTRL_WAIT(1, 1)     ; tid4 = tid * 4 (wait bar 0)
    S_ISETP_U32_I       CMP_NE, P5, R36, 0, CTRL_ALU(1) ; P5 = (add_res != 0)
    S_MOV_I             R11, 0, CTRL_ALU(4)             ; off = 0
    S_NOP               CTRL_WAIT(2, 1)                 ; wait seq bar 1

.ar_chunk:
    ; cnt = min(total_floats - off, chunk_floats)
    S_ISUB_R            R23, R32, R11, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GT, P0, R23, R33, CTRL_YLD(13)
    S_SEL_R             R12, R33, R23, P0, CTRL_ALU(1)  ; cnt
    S_SHL_I             R13, R12, 2, CTRL_ALU(1)        ; rank_stride_bytes = cnt * 4

    ; seq += 1; slot_off = (seq & 1) ? 0x800000 : 0x200000
    S_IADD3_I           R10, R10, 1, RZ, CTRL_ALU(6)
    S_LOP3_I            R23, R10, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R23, 0, CTRL_YLD(13)
    S_MOV_I             R23, AR_SLOT0_OFF, CTRL_ALU(1)
    S_MOV_I             R23, AR_SLOT1_OFF, CTRL_ALU(4), PRED_P0
    S_IMAD_WIDE_U32_R   R14, R1, R23, R6, CTRL_ALU(6)   ; slot_base = ar_va + slot_off
    S_IMAD_WIDE_U32_R   R38, R34, R13, R14, CTRL_ALU(6) ; my_slot_base = slot_base + rank * stride

    ; --- Phase 1: Copy local src_va[off .. off+cnt) -> my_slot_base via 128-bit STRONG.SYS ---
    S_MOV_R             R18, R37, CTRL_ALU(6)           ; idx = tid * 4
    S_ISETP_U32_R       CMP_GE, P0, R18, R12, CTRL_YLD(13)
    S_BRA               .ar_copy_done, PRED_P0, CTRL_ALU(5)

.ar_copy_lp:
    S_IADD3_R           R19, R11, R18, RZ, CTRL_ALU(6)  ; g_idx = off + idx
    S_IMAD_WIDE_U32_I   R20, R19, 4, R2, CTRL_ALU(1)    ; src_ptr = src_va + g_idx*4
    S_IMAD_WIDE_U32_I   R16, R18, 4, R38, CTRL_ALU(6)   ; dst_slot_ptr = my_slot_base + idx*4
    S_LDG_E_128         R24, R20, 0, CTRL_WR(0, 4)
    S_STG_E_128_STRONG_SYS R16, 0, R24, CTRL_RD_WAIT(1, 1, 6) ; wait LDG bar 0, set STG rd bar 1
    S_IADD3_I           R18, R18, 1024, RZ, CTRL_WAIT(2, 6)   ; wait STG rd bar 1 before next iter
    S_ISETP_U32_R       CMP_LT, P0, R18, R12, CTRL_YLD(13)
    S_BRA               .ar_copy_lp, PRED_P0, CTRL_ALU(5)

.ar_copy_done:
    ; --- Phase 2: System-scope release + per-rank monotonic flag barrier ---
    S_MEMBAR_ALL_SYS    CTRL_ALU(5)
    S_ERRBAR            CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_BRA               .ar_sync_done, PRED_P0, CTRL_ALU(5)

    ; Thread 0 publishes flags[rank*64] = seq
    S_IMAD_WIDE_U32_I   R16, R34, 64, R6, CTRL_ALU(6)
    S_STG_E_STRONG_SYS  R16, 0, R10, CTRL_RD(1, 6)

    ; Thread 0 polls flags[p*64] >= seq for all p = 0..tp-1
    S_MOV_R             R16, R6, CTRL_WAIT(2, 1)        ; wait STG rd bar 1
    S_MOV_R             R17, R7, CTRL_ALU(1)
    S_MOV_I             R22, 0,  CTRL_ALU(6)            ; p = 0
.ar_poll_lp:
    S_LDG_E_STRONG_SYS  R23, R16, 0, CTRL_WR(2, 4)
    S_ISETP_U32_R       CMP_LT, P1, R23, R10, CTRL_WAIT_YLD(4, 13)
    S_BRA               .ar_poll_lp, PRED_P1, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R16, R1, 64, R16, CTRL_ALU(1)
    S_IADD3_I           R22, R22, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R22, R35, CTRL_YLD(13)
    S_BRA               .ar_poll_lp, PRED_P1, CTRL_ALU(5)

.ar_sync_done:
    S_BAR_SYNC          CTRL_ALU(6)
    S_CCTL_IVALL        CTRL_ALU(5)

    ; --- Phase 3: Deterministic FP32 sum in fixed order p = 0..tp-1 (+ optional dst_va) ---
    S_MOV_R             R18, R37, CTRL_ALU(6)           ; idx = tid * 4
    S_ISETP_U32_R       CMP_GE, P0, R18, R12, CTRL_YLD(13)
    S_BRA               .ar_red_done, PRED_P0, CTRL_ALU(5)

.ar_red_lp:
    S_IADD3_R           R19, R11, R18, RZ, CTRL_ALU(1)  ; g_idx = off + idx
    S_MOV_I             R24, 0, CTRL_ALU(1)
    S_MOV_I             R25, 0, CTRL_ALU(1)
    S_MOV_I             R26, 0, CTRL_ALU(1)
    S_MOV_I             R27, 0, CTRL_ALU(1)
    S_MOV_I             R22, 0, CTRL_ALU(4)             ; p = 0
    S_IMAD_WIDE_U32_I   R20, R19, 4, R2,  CTRL_ALU(1)   ; local_src_ptr = src_va + g_idx*4
    S_IMAD_WIDE_U32_I   R16, R18, 4, R14, CTRL_ALU(6)   ; peer_ptr = slot_base + idx*4

.ar_peer_lp:
    S_ISETP_U32_R       CMP_EQ, P2, R22, R34, CTRL_YLD(13) ; warp-uniform (p == rank)
    S_BRA               .ar_use_local, PRED_P2, CTRL_ALU(5)
    S_LDG_E_128_STRONG_SYS R28, R16, 0, CTRL_WR_RD_WAIT(0, 1, 0, 4)
    S_BRA               .ar_peer_add, PRED_PT, CTRL_ALU(5)
.ar_use_local:
    S_LDG_E_128         R28, R20, 0, CTRL_WR_RD_WAIT(0, 1, 0, 4)
.ar_peer_add:
    S_IMAD_WIDE_U32_R   R16, R1, R13, R16, CTRL_WAIT(2, 1) ; peer_ptr += stride (wait rd bar 1)
    S_IADD3_I           R22, R22, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R22, R35, CTRL_ALU(1)
    S_FADD_R            R24, R24, R28, CTRL_WAIT(1, 1)  ; wait data bar 0
    S_FADD_R            R25, R25, R29, CTRL_ALU(1)
    S_FADD_R            R26, R26, R30, CTRL_ALU(1)
    S_FADD_R            R27, R27, R31, CTRL_ALU(4)
    S_BRA               .ar_peer_lp, PRED_P1, CTRL_ALU(5)

    ; dst_ptr = dst_va + g_idx*4
    S_IMAD_WIDE_U32_I   R20, R19, 4, R4, CTRL_ALU(6)
    S_BRA               .ar_store_dst, PRED_NP5, CTRL_ALU(5)
    S_LDG_E_128         R28, R20, 0, CTRL_WR(0, 4)
    S_FADD_R            R24, R24, R28, CTRL_WAIT(1, 1)
    S_FADD_R            R25, R25, R29, CTRL_ALU(1)
    S_FADD_R            R26, R26, R30, CTRL_ALU(1)
    S_FADD_R            R27, R27, R31, CTRL_ALU(4)
.ar_store_dst:
    S_STG_E_128         R20, 0, R24, CTRL_RD(1, 6)
    S_IADD3_I           R18, R18, 1024, RZ, CTRL_WAIT(2, 6) ; wait STG rd bar 1
    S_ISETP_U32_R       CMP_LT, P0, R18, R12, CTRL_YLD(13)
    S_BRA               .ar_red_lp, PRED_P0, CTRL_ALU(5)

.ar_red_done:
    S_BAR_SYNC          CTRL_ALU(6)
    S_IADD3_R           R11, R11, R12, RZ, CTRL_ALU(6)  ; off += cnt
    S_ISETP_U32_R       CMP_LT, P0, R11, R32, CTRL_YLD(13)
    S_BRA               .ar_chunk, PRED_P0, CTRL_ALU(5)

    ; Save updated monotonic seq back to *ar_seq_va (thread 0 only)
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_STG_E             R8, 0, R10, CTRL_ALU(6)
    FINISH

; ----------------------------------------------------------------------------
; 2. k_moe_slice_slots_sm80
;    Compacts (sids, sprob) [batch x topk_full] -> (sids_out, sprob_out) [batch x topk_local]
;    keeping ONLY slots s where s % tp == rank (s = j * tp + rank).
;    grid = (ceil(total_local / 128), 1, 1), block = 128, regs = 24, shmem = 0x400
;    c0[0x160] u64 sids_in
;    c0[0x168] u64 sprob_in
;    c0[0x170] u64 sids_out
;    c0[0x178] u64 sprob_out
;    c0[0x180] u32 total_local      (batch * topk_local)
;    c0[0x184] u32 topk_full        (e.g. 8)
;    c0[0x188] u32 topk_local_shift (log2(topk_local): 2 for TP2, 1 for TP4, 0 for TP8)
;    c0[0x18c] u32 tp_shift         (log2(tp): 1 for TP2, 2 for TP4, 3 for TP8)
;    c0[0x190] u32 rank             (0..tp-1)
; ----------------------------------------------------------------------------
KERNEL k_moe_slice_slots_sm80
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R4,  0x160, CTRL_ALU(1)         ; sids_in
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)         ; sprob_in
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)         ; sids_out
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)         ; sprob_out
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)         ; total_local
    S_MOV_C0            R13, 0x184, CTRL_ALU(1)         ; topk_full
    S_MOV_C0            R14, 0x188, CTRL_ALU(1)         ; topk_local_shift
    S_MOV_C0            R15, 0x18c, CTRL_ALU(1)         ; tp_shift
    S_MOV_C0            R16, 0x190, CTRL_ALU(1)         ; rank
    S_MOV_I             R17, 1,     CTRL_ALU(4)

    S_IMAD_I            R2, R1, 128, R0, CTRL_WAIT(3, 6) ; idx = cta*128 + tid
    S_ISETP_U32_R       CMP_GE, P0, R2, R12, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; b = idx >> topk_local_shift; mask = (1 << topk_local_shift) - 1; j = idx & mask
    ; Use SHF.L.U32 (1 << shift) and SHF.R.U32: shift right via (0, idx) >> shift? Wait:
    ; S_SHF_R_U32_R is not in sass_sm86.inc; compute via R14 in {0, 1, 2} with simple mask/shift!
    S_SHF_L_U32_R       R18, R17, R14, RZ, CTRL_ALU(6)  ; topk_local = 1 << topk_local_shift
    S_IADD3_I           R19, R18, -1, RZ, CTRL_ALU(6)   ; mask = topk_local - 1
    S_LOP3_R            R20, R2, R19, LOP3_AND, CTRL_ALU(1) ; j = idx & mask
    ; b = idx >> topk_local_shift (topk_local_shift is 0, 1, or 2!)
    S_MOV_R             R3, R2, CTRL_ALU(1)             ; b = idx (shift == 0)
    S_ISETP_U32_I       CMP_EQ, P1, R14, 1, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P2, R14, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R3, R2, 1, CTRL_ALU(1), PRED_P1
    S_SHF_R_U32_I       R3, R2, 2, CTRL_ALU(4), PRED_P2

    ; s = (j << tp_shift) + rank
    S_SHF_L_U32_R       R21, R20, R15, RZ, CTRL_ALU(6)
    S_IADD3_R           R21, R21, R16, RZ, CTRL_ALU(6)  ; s = j * tp + rank
    S_IMAD_R            R22, R3, R13, R21, CTRL_ALU(6)  ; src_idx = b * topk_full + s

    S_IMAD_WIDE_U32_I   R4,  R22, 4, R4,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6,  R22, 4, R6,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R2,  4, R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R2,  4, R10, CTRL_ALU(6)
    S_LDG_E             R20, R4, 0, CTRL_WR(0, 1)
    S_LDG_E             R21, R6, 0, CTRL_WR(1, 4)
    S_STG_E             R8,  0, R20, CTRL_WAIT(1, 1)
    S_STG_E             R10, 0, R21, CTRL_WAIT(2, 6)
    FINISH

; ----------------------------------------------------------------------------
; 3. k_moe_scatter_sum_sm80
;    Deterministic 128-bit scatter-sum: dst[b, m..m+3] = sum_{j=0..topk-1} moe_out[b*topk+j, m..m+3]
;    (Same ABI as k_moe_scatter_add, but overwrites dst instead of accumulating into dst.)
;    grid = (ceil(dim / 512), batch, 1), block = 128, regs = 32, shmem = 0x400
; ----------------------------------------------------------------------------
KERNEL k_moe_scatter_sum_sm80
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)   ; b
    S_MOV_C0            R4,  0x160, CTRL_ALU(1)         ; dst_va (srouted)
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)         ; moe_out_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)         ; dim
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)         ; topk_local
    S_MOV_I             R10, 1,     CTRL_ALU(4)

    S_IMAD_I            R11, R1, 128, R0, CTRL_WAIT(7, 6)
    S_SHL_I             R11, R11, 2, CTRL_ALU(6)        ; m = tid_glob * 4
    S_ISETP_U32_R       CMP_GE, P0, R11, R8, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_IMAD_R            R12, R2, R8, R11, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4,  R12, 4, R4, CTRL_ALU(1)
    S_IMAD_R            R13, R2, R9, RZ, CTRL_ALU(6)
    S_IMAD_R            R13, R13, R8, R11, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6,  R13, 4, R6, CTRL_ALU(1)
    S_SHL_I             R14, R8, 2, CTRL_ALU(1)         ; stride = dim * 4

    S_MOV_I             R16, 0, CTRL_ALU(1)
    S_MOV_I             R17, 0, CTRL_ALU(1)
    S_MOV_I             R18, 0, CTRL_ALU(1)
    S_MOV_I             R19, 0, CTRL_ALU(1)
    S_MOV_I             R15, 0, CTRL_ALU(4)             ; j = 0

.mss_lp:
    S_LDG_E_128         R20, R6, 0, CTRL_WR_RD_WAIT(1, 2, 0, 4)
    S_IMAD_WIDE_U32_R   R6, R10, R14, R6, CTRL_WAIT(4, 1) ; wait rd bar 2
    S_IADD3_I           R15, R15, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R15, R9, CTRL_ALU(1)
    S_FADD_R            R16, R16, R20, CTRL_WAIT(2, 1)  ; wait data bar 1
    S_FADD_R            R17, R17, R21, CTRL_ALU(1)
    S_FADD_R            R18, R18, R22, CTRL_ALU(1)
    S_FADD_R            R19, R19, R23, CTRL_ALU(4)
    S_BRA               .mss_lp, PRED_P1, CTRL_ALU(5)

    S_STG_E_128         R4, 0, R16, CTRL_ALU(6)
    FINISH

; ----------------------------------------------------------------------------
; 4. k_argmax_p2_tp_sm80
;    Stage-2 reduction over 128 (f32 val, u32 local_id) pairs -> adds vocab_base
;    and publishes (best_val, global_id) to host-coherent sysmem via STG.E.64.STRONG.SYS.
;    grid = (1, 1, 1), block = 128, regs = 32, shmem = 0x400
;    c0[0x160] u64 scratch_va (sgate: 128 pairs of (f32 val, u32 local_id))
;    c0[0x168] u64 out_va     (g_ar_sys_va + AR_ARGMAX_OFF + rank*64, 8B aligned)
;    c0[0x170] u32 n_tiles    (128)
;    c0[0x174] u32 vocab_base (rank * vocab_local)
; ----------------------------------------------------------------------------
KERNEL k_argmax_p2_tp_sm80
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)          ; scratch_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)          ; out_va
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)          ; n_tiles
    S_MOV_C0            R9, 0x174, CTRL_ALU(4)          ; vocab_base

    S_MOV_I             R10, F32_NEG_INF, CTRL_WAIT(1, 1)
    S_MOV_I             R11, 0x7fffffff, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P0, R0, R8, CTRL_YLD(13)
    S_IMAD_WIDE_U32_I   R4, R0, 8, R4, CTRL_ALU(6)
    S_LDG_E_64          R10, R4, 0, CTRL_WR(0, 4), PRED_P0
    S_NOP               CTRL_WAIT(1, 1)

    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R16, R10, _d, CTRL_WR(0, 1)
        S_SHFL_BFLY     R17, R11, _d, CTRL_WR(1, 4)
        S_NOP           CTRL_WAIT(3, 1)
        ARGMAX_TIE_UPDATE R10, R11, R16, R17
        %assign _d (_d >> 1)
    %endrep

    S_LOP3_I            R2, R0, 31, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R3, R0, 5, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R2, 0, CTRL_YLD(13)
    S_SHL_I             R14, R3, 3, CTRL_ALU(6)
    S_STS_64            R14, 0, R10, CTRL_ALU(4), PRED_P0
    S_BAR_SYNC          CTRL_ALU(6)

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_LDS_64            R10, RZ, 0,  CTRL_WR(0, 1)
    S_LDS_64            R12, RZ, 8,  CTRL_WR(1, 1)
    S_LDS_64            R14, RZ, 16, CTRL_WR(2, 1)
    S_LDS_64            R16, RZ, 24, CTRL_WR(3, 4)
    S_NOP               CTRL_WAIT(15, 1)
    ARGMAX_TIE_UPDATE   R10, R11, R12, R13
    ARGMAX_TIE_UPDATE   R10, R11, R14, R15
    ARGMAX_TIE_UPDATE   R10, R11, R16, R17
    S_IADD3_R           R11, R11, R9, RZ, CTRL_ALU(6)   ; global_id = local_id + vocab_base
    S_STG_E_64_STRONG_SYS R6, 0, R10, CTRL_RD(0, 6)     ; store (best_val, global_id)
    S_MEMBAR_ALL_SYS    CTRL_WAIT(1, 5)
    S_ERRBAR            CTRL_ALU(5)
    FINISH
