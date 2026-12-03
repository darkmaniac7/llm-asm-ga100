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
    S_MOV_I             R1,  1,     CTRL_ALU(6)         ; const 1

    ; Load current monotonic seq from *ar_seq_va
    S_LDG_E             R10, R8, 0, CTRL_WR(1, 1)
    S_SHL_I             R37, R0, 2, CTRL_WAIT(1, 1)     ; tid4 = tid * 4 (wait bar 0)
    S_ISETP_U32_I       CMP_NE, P5, R36, 0, CTRL_YLD(13) ; P5 = (add_res != 0)
    S_MOV_I             R11, 0, CTRL_ALU(6)             ; off = 0
    S_NOP               CTRL_WAIT(2, 1)                 ; wait seq bar 1

.ar_chunk:
    ; cnt = min(total_floats - off, chunk_floats)
    S_ISUB_R            R23, R32, R11, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GT, P0, R23, R33, CTRL_YLD(13)
    S_SEL_R             R12, R33, R23, P0, CTRL_ALU(6)  ; cnt
    S_SHL_I             R13, R12, 2, CTRL_ALU(6)        ; rank_stride_bytes = cnt * 4

    ; seq += 1; slot_off = (seq & 1) ? 0x800000 : 0x200000
    S_IADD3_I           R10, R10, 1, RZ, CTRL_ALU(6)
    S_LOP3_I            R23, R10, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R23, 0, CTRL_YLD(13)
    S_MOV_I             R23, AR_SLOT0_OFF, CTRL_ALU(6)
    S_MOV_I             R23, AR_SLOT1_OFF, CTRL_ALU(6), PRED_P0
    S_IMAD_WIDE_U32_R   R14, R1, R23, R6, CTRL_ALU(6)   ; slot_base = ar_va + slot_off
    S_IMAD_WIDE_U32_R   R38, R34, R13, R14, CTRL_ALU(6) ; my_slot_base = slot_base + rank * stride

    ; --- Phase 1: Copy local src_va[off .. off+cnt) -> my_slot_base via 128-bit STRONG.SYS ---
    S_MOV_R             R18, R37, CTRL_ALU(6)           ; idx = tid * 4
    S_ISETP_U32_R       CMP_GE, P0, R18, R12, CTRL_YLD(13)
    S_BRA               .ar_copy_done, PRED_P0, CTRL_ALU(5)

.ar_copy_lp:
    S_IADD3_R           R19, R11, R18, RZ, CTRL_ALU(6)  ; g_idx = off + idx
    S_IMAD_WIDE_U32_I   R20, R19, 4, R2, CTRL_ALU(6)    ; src_ptr = src_va + g_idx*4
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
    S_MOV_R             R16, R6, CTRL_WAIT(2, 6)        ; wait STG rd bar 1
    S_MOV_R             R17, R7, CTRL_ALU(6)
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
    S_IMAD_WIDE_U32_I   R20, R19, 4, R2,  CTRL_ALU(6)   ; local_src_ptr = src_va + g_idx*4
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
    S_ISETP_U32_R       CMP_LT, P1, R22, R35, CTRL_YLD(13)
    S_FADD_R            R24, R24, R28, CTRL_WAIT(1, 1)  ; wait data bar 0
    S_FADD_R            R25, R25, R29, CTRL_ALU(1)
    S_FADD_R            R26, R26, R30, CTRL_ALU(1)
    S_FADD_R            R27, R27, R31, CTRL_ALU(6)
    S_BRA               .ar_peer_lp, PRED_P1, CTRL_ALU(5)

    ; dst_ptr = dst_va + g_idx*4
    S_IMAD_WIDE_U32_I   R20, R19, 4, R4, CTRL_ALU(6)
    S_BRA               .ar_store_dst, PRED_NP5, CTRL_ALU(5)
    S_LDG_E_128         R28, R20, 0, CTRL_WR(0, 4)
    S_FADD_R            R24, R24, R28, CTRL_WAIT(1, 1)
    S_FADD_R            R25, R25, R29, CTRL_ALU(1)
    S_FADD_R            R26, R26, R30, CTRL_ALU(1)
    S_FADD_R            R27, R27, R31, CTRL_ALU(6)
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
    S_LOP3_R            R20, R2, R19, LOP3_AND, CTRL_ALU(6) ; j = idx & mask
    ; b = idx >> topk_local_shift (topk_local_shift is 0, 1, or 2!)
    S_MOV_R             R3, R2, CTRL_ALU(1)             ; b = idx (shift == 0)
    S_ISETP_U32_I       CMP_EQ, P1, R14, 1, CTRL_YLD(13)
    S_ISETP_U32_I       CMP_EQ, P2, R14, 2, CTRL_YLD(13)
    S_SHF_R_U32_I       R3, R2, 1, CTRL_ALU(6), PRED_P1
    S_SHF_R_U32_I       R3, R2, 2, CTRL_ALU(6), PRED_P2

    ; s = (j << tp_shift) + rank
    S_SHF_L_U32_R       R21, R20, R15, RZ, CTRL_ALU(6)
    S_IADD3_R           R21, R21, R16, RZ, CTRL_ALU(6)  ; s = j * tp + rank
    S_IMAD_R            R22, R3, R13, R21, CTRL_ALU(6)  ; src_idx = b * topk_full + s

    S_IMAD_WIDE_U32_I   R4,  R22, 4, R4,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6,  R22, 4, R6,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8,  R2,  4, R8,  CTRL_ALU(6)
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
    S_MOV_I             R10, 1,     CTRL_ALU(6)

    S_IMAD_I            R11, R1, 128, R0, CTRL_WAIT(7, 6)
    S_SHL_I             R11, R11, 2, CTRL_ALU(6)        ; m = tid_glob * 4
    S_ISETP_U32_R       CMP_GE, P0, R11, R8, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_IMAD_R            R12, R2, R8, R11, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4,  R12, 4, R4, CTRL_ALU(1)
    S_IMAD_R            R13, R2, R9, RZ, CTRL_ALU(6)
    S_IMAD_R            R13, R13, R8, R11, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6,  R13, 4, R6, CTRL_ALU(1)
    S_SHL_I             R14, R8, 2, CTRL_ALU(6)         ; stride = dim * 4

    S_MOV_I             R16, 0, CTRL_ALU(1)
    S_MOV_I             R17, 0, CTRL_ALU(1)
    S_MOV_I             R18, 0, CTRL_ALU(1)
    S_MOV_I             R19, 0, CTRL_ALU(1)
    S_MOV_I             R15, 0, CTRL_ALU(4)             ; j = 0

.mss_lp:
    S_LDG_E_128         R20, R6, 0, CTRL_WR_RD_WAIT(1, 2, 0, 4)
    S_IMAD_WIDE_U32_R   R6, R10, R14, R6, CTRL_WAIT(4, 1) ; wait rd bar 2
    S_IADD3_I           R15, R15, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R15, R9, CTRL_YLD(13)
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

; ----------------------------------------------------------------------------
; 5. k_allreduce_prefill_sm80
;    Multi-CTA pipelined FP32 AllReduce (+ optional residual add) for batch > 1.
;    Zero inter-CTA sync: each CTA c in [0..N_CTA-1] owns a disjoint token range,
;    its own ar_seq_va[1+c], its own AR_PREFILL_FLAGS_OFF + (c*8+r)*64 flag line,
;    and its own disjoint cta_slot_stride sub-region inside SLOT0/SLOT1.
;    Uses write-combining STG.E.128 (2x unrolled = 2048 floats/iter) + single
;    MEMBAR.ALL.SYS per chunk, and 2x-pipelined LDG.E.128.STRONG.SYS peer reads.
;    grid = (N_CTA, 1, 1), block = 256, regs = 56 (max_reg=R49), shmem = 0x400
;    c0[0x160] u64 src_va           (local partial [batch, dim] FP32, 16B aligned)
;    c0[0x168] u64 dst_va           (local output/residual [batch, dim] FP32)
;    c0[0x170] u64 ar_va            (shared 16 MiB buffer)
;    c0[0x178] u64 ar_seq_va        (rank-local u32 array: [1+cta_x] per CTA)
;    c0[0x180] u32 dim              (multiple of 2048)
;    c0[0x184] u32 q_toks           (1 if batch<=32 else batch>>5)
;    c0[0x188] u32 r_toks           (0 if batch<=32 else batch&31)
;    c0[0x18c] u32 chunk_floats     (chunk_toks_per_cta * dim, multiple of 2048)
;    c0[0x190] u32 cta_slot_stride  (tp * chunk_floats * 4 bytes)
;    c0[0x194] u32 rank             (0..tp-1)
;    c0[0x198] u32 tp               (2..8)
;    c0[0x19c] u32 add_res          (0 or 1)
; ----------------------------------------------------------------------------
KERNEL k_allreduce_prefill_sm80
    S_S2R               R0,  SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R44, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R2,  0x160, CTRL_ALU(1)         ; src_va
    S_MOV_C0            R3,  0x164, CTRL_ALU(1)
    S_MOV_C0            R4,  0x168, CTRL_ALU(1)         ; dst_va
    S_MOV_C0            R5,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R6,  0x170, CTRL_ALU(1)         ; ar_va
    S_MOV_C0            R7,  0x174, CTRL_ALU(1)
    S_MOV_C0            R8,  0x178, CTRL_ALU(1)         ; ar_seq_va
    S_MOV_C0            R9,  0x17c, CTRL_ALU(1)
    S_MOV_C0            R22, 0x180, CTRL_ALU(1)         ; dim
    S_MOV_C0            R18, 0x184, CTRL_ALU(1)         ; q_toks
    S_MOV_C0            R19, 0x188, CTRL_ALU(1)         ; r_toks
    S_MOV_C0            R41, 0x18c, CTRL_ALU(1)         ; chunk_floats
    S_MOV_C0            R45, 0x190, CTRL_ALU(1)         ; cta_slot_stride
    S_MOV_C0            R42, 0x194, CTRL_ALU(1)         ; rank
    S_MOV_C0            R43, 0x198, CTRL_ALU(1)         ; tp
    S_MOV_C0            R23, 0x19c, CTRL_ALU(1)         ; add_res
    S_MOV_I             R1,  1,     CTRL_ALU(6)         ; const 1

    ; P5 = (add_res != 0); wait tid (bar 0) + cta_x (bar 1)
    S_ISETP_U32_I       CMP_NE, P5, R23, 0, CTRL_WAIT_YLD(3, 13)
    ; Partition tokens: tok_start = cta_x * q_toks + min(cta_x, r_toks)
    ;                   my_toks   = q_toks + (cta_x < r_toks ? 1 : 0)
    S_ISETP_U32_R       CMP_LT, P0, R44, R19, CTRL_YLD(13)
    S_SEL_R             R23, R44, R19, P0, CTRL_ALU(6)
    S_IMAD_R            R23, R44, R18, R23, CTRL_ALU(6)
    S_IADD3_I           R18, R18, 1, RZ, CTRL_ALU(6), PRED_P0
    S_IMAD_R            R23, R23, R22, RZ, CTRL_ALU(6)  ; tok_start * dim
    S_IMAD_R            R40, R18, R22, RZ, CTRL_ALU(6)  ; my_total_floats
    S_IMAD_WIDE_U32_I   R2,  R23, 4, R2, CTRL_ALU(6)    ; CTA src_va
    S_IMAD_WIDE_U32_I   R4,  R23, 4, R4, CTRL_ALU(6)    ; CTA dst_va

    ; Per-CTA monotonic seq counter at ar_seq_va + (1 + cta_x) * 4
    S_IADD3_I           R23, R44, 1, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8,  R23, 4, R8, CTRL_ALU(6)
    S_LDG_E             R10, R8,  0, CTRL_WR(0, 1)      ; seq
    S_SHL_I             R46, R0,  4, CTRL_ALU(6)        ; tid16 = tid * 16 bytes
    S_MOV_I             R11, 0,      CTRL_WAIT(1, 6)    ; off = 0 (wait seq bar 0)

.arp_chunk:
    ; cnt = min(my_total_floats - off, chunk_floats) (always positive multiple of 2048)
    S_ISUB_R            R23, R40, R11, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GT, P0, R23, R41, CTRL_YLD(13)
    S_SEL_R             R12, R41, R23, P0, CTRL_ALU(6)  ; cnt
    S_SHL_I             R13, R12, 2, CTRL_ALU(6)        ; rank_stride = cnt * 4

    ; seq += 1; slot_off = (seq & 1) ? AR_SLOT1_OFF : AR_SLOT0_OFF
    S_IADD3_I           R10, R10, 1, RZ, CTRL_ALU(6)
    S_LOP3_I            R23, R10, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R23, 0, CTRL_YLD(13)
    S_MOV_I             R23, AR_SLOT0_OFF, CTRL_ALU(6)
    S_MOV_I             R23, AR_SLOT1_OFF, CTRL_ALU(6), PRED_P0
    S_IMAD_R            R23, R44, R45, R23, CTRL_ALU(6) ; slot_off + cta_x * cta_slot_stride
    S_IMAD_WIDE_U32_R   R14, R1,  R23, R6,  CTRL_ALU(6) ; cta_slot_base
    S_IMAD_WIDE_U32_R   R48, R42, R13, R14, CTRL_ALU(6) ; my_slot_base = cta_slot_base + rank*stride

    ; --- Phase 1: Pipelined 2x128-bit upload (2048 floats/iter, write-combining STG.E.128) ---
    S_IMAD_WIDE_U32_I   R20, R11, 4, R2,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R20, R1, R46, R20, CTRL_ALU(6)  ; src_ptr = src_va + off*4 + tid*16
    S_IMAD_WIDE_U32_R   R16, R1, R46, R48, CTRL_ALU(6)  ; dst_slot_ptr = my_slot_base + tid*16
    S_MOV_R             R18, R12, CTRL_ALU(6)           ; rem_floats = cnt

.arp_up_lp:
    S_LDG_E_128         R24, R20, 0,    CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E_128         R28, R20, 4096, CTRL_WR_RD_WAIT(1, 4, 0, 1)
    S_IADD3_I           R18, R18, -2048, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R18, 0, CTRL_YLD(13)
    S_IMAD_WIDE_U32_I   R20, R1, 8192, R20, CTRL_WAIT(16, 1) ; wait LDG rd bar 4
    S_STG_E_128_STRONG_SYS R16, 0,    R24, CTRL_RD_WAIT(2, 1, 2) ; wait data bar 0, rd bar 2
    S_STG_E_128_STRONG_SYS R16, 4096, R28, CTRL_RD_WAIT(3, 2, 6) ; wait data bar 1, rd bar 3
    S_NOP               CTRL_WAIT(12, 1)                         ; wait BOTH STG rd bars 2+3 before mutating R16!
    S_IMAD_WIDE_U32_I   R16, R1, 8192, R16, CTRL_ALU(6)
    S_BRA               .arp_up_lp, PRED_P0, CTRL_ALU(5)

    ; --- Phase 2: System-scope release + independent per-CTA flag barrier ---
    S_MEMBAR_ALL_SYS    CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_BRA               .arp_sync_done, PRED_P0, CTRL_ALU(5)

    ; Thread 0: flag_base = ar_va + AR_PREFILL_FLAGS_OFF + cta_x * 512
    S_SHL_I             R23, R44, 9, CTRL_ALU(6)
    S_IADD3_I           R23, R23, AR_PREFILL_FLAGS_OFF, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R20, R1,  R23, R6, CTRL_ALU(6)  ; flag_base
    S_IMAD_WIDE_U32_I   R16, R42, 64, R20, CTRL_ALU(6)  ; my_flag_ptr
    S_STG_E_STRONG_SYS  R16, 0, R10, CTRL_RD(1, 6)

    ; Thread 0 polls flags[(cta_x*8 + p)*64] >= seq for p = 0..tp-1
    S_MOV_I             R22, 0, CTRL_WAIT(2, 6)         ; p = 0 (wait STG rd bar 1)
.arp_poll_lp:
    S_LDG_E_STRONG_SYS  R23, R20, 0, CTRL_WR(2, 4)
    S_ISETP_U32_R       CMP_LT, P1, R23, R10, CTRL_WAIT_YLD(4, 13)
    S_BRA               .arp_poll_lp, PRED_P1, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R20, R1, 64, R20, CTRL_ALU(6)
    S_IADD3_I           R22, R22, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R22, R43, CTRL_YLD(13)
    S_BRA               .arp_poll_lp, PRED_P1, CTRL_ALU(5)

.arp_sync_done:
    S_WARPSYNC_ALL      CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)

    ; --- Phase 3: 2x-pipelined deterministic FP32 sum in fixed order p = 0..tp-1 ---
    S_MOV_I             R18, 0, CTRL_ALU(6)             ; idx = 0

.arp_red_lp:
    S_IADD3_R           R19, R11, R18, RZ, CTRL_ALU(6)  ; g_idx = off + idx
    S_MOV_I             R24, 0, CTRL_ALU(1)
    S_MOV_I             R25, 0, CTRL_ALU(1)
    S_MOV_I             R26, 0, CTRL_ALU(1)
    S_MOV_I             R27, 0, CTRL_ALU(1)
    S_MOV_I             R28, 0, CTRL_ALU(1)
    S_MOV_I             R29, 0, CTRL_ALU(1)
    S_MOV_I             R30, 0, CTRL_ALU(1)
    S_MOV_I             R31, 0, CTRL_ALU(1)
    S_MOV_I             R22, 0, CTRL_ALU(6)             ; p = 0
    S_IMAD_WIDE_U32_I   R20, R19, 4, R2,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R20, R1, R46, R20, CTRL_ALU(6)  ; local_src_ptr
    S_IMAD_WIDE_U32_I   R16, R18, 4, R14, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R16, R1, R46, R16, CTRL_ALU(6)  ; peer_ptr

.arp_peer_lp:
    S_ISETP_U32_R       CMP_EQ, P2, R22, R42, CTRL_YLD(13) ; warp-uniform (p == rank)
    S_BRA               .arp_use_local, PRED_P2, CTRL_ALU(5)
    S_LDG_E_128_STRONG_SYS R32, R16, 0,    CTRL_WR_RD_WAIT(0, 2, 0, 1)
    S_LDG_E_128_STRONG_SYS R36, R16, 4096, CTRL_WR_RD_WAIT(1, 2, 0, 1)
    S_BRA               .arp_peer_add, PRED_PT, CTRL_ALU(5)
.arp_use_local:
    S_LDG_E_128         R32, R20, 0,    CTRL_WR_RD_WAIT(0, 2, 0, 1)
    S_LDG_E_128         R36, R20, 4096, CTRL_WR_RD_WAIT(1, 2, 0, 1)
.arp_peer_add:
    S_IMAD_WIDE_U32_R   R16, R1, R13, R16, CTRL_WAIT(4, 1) ; peer_ptr += stride (wait rd bar 2)
    S_IADD3_I           R22, R22, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R22, R43, CTRL_YLD(13)
    S_FADD_R            R24, R24, R32, CTRL_WAIT(1, 1)  ; wait data bar 0
    S_FADD_R            R25, R25, R33, CTRL_ALU(1)
    S_FADD_R            R26, R26, R34, CTRL_ALU(1)
    S_FADD_R            R27, R27, R35, CTRL_ALU(1)
    S_FADD_R            R28, R28, R36, CTRL_WAIT(2, 1)  ; wait data bar 1
    S_FADD_R            R29, R29, R37, CTRL_ALU(1)
    S_FADD_R            R30, R30, R38, CTRL_ALU(1)
    S_FADD_R            R31, R31, R39, CTRL_ALU(6)
    S_BRA               .arp_peer_lp, PRED_P1, CTRL_ALU(5)

    ; dst_ptr = dst_va + g_idx*4 + tid*16
    S_IMAD_WIDE_U32_I   R20, R19, 4, R4,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R20, R1, R46, R20, CTRL_ALU(6)
    S_BRA               .arp_store_dst, PRED_NP5, CTRL_ALU(5)
    S_LDG_E_128         R32, R20, 0,    CTRL_WR(0, 1)
    S_LDG_E_128         R36, R20, 4096, CTRL_WR(1, 4)
    S_FADD_R            R24, R24, R32, CTRL_WAIT(1, 1)
    S_FADD_R            R25, R25, R33, CTRL_ALU(1)
    S_FADD_R            R26, R26, R34, CTRL_ALU(1)
    S_FADD_R            R27, R27, R35, CTRL_ALU(1)
    S_FADD_R            R28, R28, R36, CTRL_WAIT(2, 1)
    S_FADD_R            R29, R29, R37, CTRL_ALU(1)
    S_FADD_R            R30, R30, R38, CTRL_ALU(1)
    S_FADD_R            R31, R31, R39, CTRL_ALU(6)
.arp_store_dst:
    S_STG_E_128         R20, 0,    R24, CTRL_RD(2, 1)
    S_STG_E_128         R20, 4096, R28, CTRL_RD(3, 6)
    S_IADD3_I           R18, R18, 2048, RZ, CTRL_WAIT(12, 6) ; wait STG rd bars 2+3
    S_ISETP_U32_R       CMP_LT, P0, R18, R12, CTRL_YLD(13)
    S_BRA               .arp_red_lp, PRED_P0, CTRL_ALU(5)

    S_BAR_SYNC          CTRL_ALU(6)
    S_IADD3_R           R11, R11, R12, RZ, CTRL_ALU(6)  ; off += cnt
    S_ISETP_U32_R       CMP_LT, P0, R11, R40, CTRL_YLD(13)
    S_BRA               .arp_chunk, PRED_P0, CTRL_ALU(5)

    ; Thread 0 saves updated monotonic seq back to ar_seq_va[1+cta_x]
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_STG_E             R8, 0, R10, CTRL_ALU(6)
    FINISH

; ----------------------------------------------------------------------------
; 6. k_allreduce_norm_quant256_sm80
;    Fused 1-shot decode AllReduce (dim == 2048, zero loop, FP32 8 KiB or
;    --ar-fp16 4 KiB wire) + Residual Add into sx + RMSNorm + Q8_1 Quant!
;    Eliminates 80 QMDs/tok + 80 CCTL.IVALL + local re-reads in decode.
;    Matches k_norm_quant256 to 0 ULP when ar_fp16 == 0.
;    grid = (1, 1, 1), block = 256, regs = 64 (max_reg=R55), shmem = 0x400
;    c0[0x160] u64 src_va       (sdn or srouted, 2048 f32, 16B aligned)
;    c0[0x168] u64 sx_va        (residual + updated hidden state, 2048 f32)
;    c0[0x170] u64 ar_va        (shared 16 MiB buffer; flags at +r*64)
;    c0[0x178] u64 ar_seq_va    (rank-local u32 monotonic seq at offset 0)
;    c0[0x180] u64 norm_w_va    (RMSNorm weight VA; 0 = skip norm + quant)
;    c0[0x188] u64 out_norm_va  (sx_norm or snorm, 2048 f32)
;    c0[0x190] u64 imma_q_va    (Q8_1 int8 buffer; 0 = skip Q8_1 quant)
;    c0[0x198] u64 imma_sc_va   (Q8_1 (d,s) buffer)
;    c0[0x1a0] u32 rank         (0..tp-1)
;    c0[0x1a4] u32 tp           (2..8)
;    c0[0x1a8] f32 eps          (RMSNorm epsilon)
;    c0[0x1ac] u32 ar_fp16      (0 = FP32 8 KiB wire, 1 = FP16 4 KiB wire)
; ----------------------------------------------------------------------------
KERNEL k_allreduce_norm_quant256_sm80
    S_S2R               R0,  SR_TID_X, CTRL_WR(0, 1)
    S_MOV_C0            R46, 0x160, CTRL_ALU(1)         ; src_va
    S_MOV_C0            R47, 0x164, CTRL_ALU(1)
    S_MOV_C0            R4,  0x168, CTRL_ALU(1)         ; sx_va
    S_MOV_C0            R5,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R6,  0x170, CTRL_ALU(1)         ; ar_va
    S_MOV_C0            R7,  0x174, CTRL_ALU(1)
    S_MOV_C0            R8,  0x178, CTRL_ALU(1)         ; ar_seq_va
    S_MOV_C0            R9,  0x17c, CTRL_ALU(1)
    S_MOV_C0            R11, 0x1a0, CTRL_ALU(1)         ; rank
    S_MOV_C0            R12, 0x1a4, CTRL_ALU(1)         ; tp
    S_MOV_C0            R13, 0x1ac, CTRL_ALU(1)         ; ar_fp16
    S_MOV_I             R1,  1,     CTRL_ALU(6)         ; const 1

    ; Wait tid bar 0; precompute lane, warp, src_ptr, sx_ptr (coalesced +0 / +4096)
    S_LOP3_I            R2,  R0, 31, LOP3_AND, CTRL_WAIT(1, 1) ; lane
    S_SHF_R_U32_I       R3,  R0, 5,  CTRL_ALU(1)               ; warp
    S_IMAD_WIDE_U32_I   R46, R0, 16, R46, CTRL_ALU(1)          ; src_ptr
    S_IMAD_WIDE_U32_I   R4,  R0, 16, R4,  CTRL_ALU(6)          ; sx_ptr

    ; Issue seq + both local src 128-bit loads in parallel (keep local in R48..R55!)
    S_LDG_E             R10, R8,  0,    CTRL_WR(0, 1)   ; seq (bar 0)
    S_LDG_E_128         R48, R46, 0,    CTRL_WR(1, 1)   ; local src[0..3] (bar 1)
    S_LDG_E_128         R52, R46, 4096, CTRL_WR(2, 1)   ; local src[4..7] (bar 2)

    ; seq += 1; slot_base = ar_va + ((seq & 1) ? SLOT1 : SLOT0)
    S_IADD3_I           R10, R10, 1, RZ, CTRL_WAIT(1, 6) ; wait seq bar 0
    S_LOP3_I            R44, R10, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R44, 0, CTRL_YLD(13)
    S_MOV_I             R44, AR_SLOT0_OFF, CTRL_ALU(6)
    S_MOV_I             R44, AR_SLOT1_OFF, CTRL_ALU(6), PRED_P0
    S_IMAD_WIDE_U32_R   R14, R1, R44, R6, CTRL_ALU(6)   ; slot_base
    S_ISETP_U32_I       CMP_NE, P4, R13, 0, CTRL_YLD(13) ; P4 = (ar_fp16 != 0)
    S_BRA               .arnq_up_fp16, PRED_P4, CTRL_ALU(5)

    ; --- Upload FP32 wire (8 KiB/rank, 2x coalesced write-combining STG.E.128) ---
    S_MOV_I             R45, 8192, CTRL_ALU(6)          ; rank_stride_bytes
    S_IMAD_WIDE_U32_R   R46, R11, R45, R14, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R46, R0,  16,  R46, CTRL_ALU(6) ; my_slot_ptr
    S_STG_E_128_STRONG_SYS R46, 0,    R48, CTRL_RD_WAIT(3, 2, 1) ; wait bar 1, rd bar 3
    S_STG_E_128_STRONG_SYS R46, 4096, R52, CTRL_RD_WAIT(3, 4, 6) ; wait bar 2, rd bar 3
    S_BRA               .arnq_barrier, PRED_PT, CTRL_ALU(5)

.arnq_up_fp16:
    ; --- Upload BF16 wire (4 KiB/rank, 1x coalesced STG.E.128, exact FP32 exponent range!) ---
    S_MOV_I             R45, 4096, CTRL_ALU(6)          ; rank_stride_bytes
    S_IMAD_WIDE_U32_R   R46, R11, R45, R14, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R46, R0,  16,  R46, CTRL_WAIT(6, 6) ; wait bars 1+2 (R48..R55)
    ; Round-to-nearest BF16 (add 0x7fff) + pack 2x FP32 -> 1x BF16x2 via pure-ALU PRMT (0 XU stalls!)
    S_IADD3_I           R48, R48, 0x7fff, RZ, CTRL_ALU(1)
    S_IADD3_I           R49, R49, 0x7fff, RZ, CTRL_ALU(1)
    S_IADD3_I           R50, R50, 0x7fff, RZ, CTRL_ALU(1)
    S_IADD3_I           R51, R51, 0x7fff, RZ, CTRL_ALU(1)
    S_IADD3_I           R52, R52, 0x7fff, RZ, CTRL_ALU(1)
    S_IADD3_I           R53, R53, 0x7fff, RZ, CTRL_ALU(1)
    S_IADD3_I           R54, R54, 0x7fff, RZ, CTRL_ALU(1)
    S_IADD3_I           R55, R55, 0x7fff, RZ, CTRL_ALU(6)
    S_PRMT_I            R32, R48, 0x7632, R49, CTRL_ALU(1)
    S_PRMT_I            R33, R50, 0x7632, R51, CTRL_ALU(1)
    S_PRMT_I            R34, R52, 0x7632, R53, CTRL_ALU(1)
    S_PRMT_I            R35, R54, 0x7632, R55, CTRL_ALU(6)
    S_STG_E_128_STRONG_SYS R46, 0, R32, CTRL_RD(3, 6)   ; rd bar 3
    ; Unpack local BF16 back to R48..R55 so all ranks sum bit-identical values!
    S_PRMT_I            R48, R32, 0x1044, RZ, CTRL_ALU(1)
    S_PRMT_I            R49, R32, 0x3244, RZ, CTRL_ALU(1)
    S_PRMT_I            R50, R33, 0x1044, RZ, CTRL_ALU(1)
    S_PRMT_I            R51, R33, 0x3244, RZ, CTRL_ALU(1)
    S_PRMT_I            R52, R34, 0x1044, RZ, CTRL_ALU(1)
    S_PRMT_I            R53, R34, 0x3244, RZ, CTRL_ALU(1)
    S_PRMT_I            R54, R35, 0x1044, RZ, CTRL_ALU(1)
    S_PRMT_I            R55, R35, 0x3244, RZ, CTRL_ALU(6)

.arnq_barrier:
    ; --- System-scope release + monotonic flag barrier (NO CCTL.IVALL, NO ERRBAR!) ---
    S_MEMBAR_ALL_SYS    CTRL_WAIT(8, 5)                 ; wait upload STG rd bar 3
    S_BAR_SYNC          CTRL_ALU(6)

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_BRA               .arnq_sync_done, PRED_P0, CTRL_ALU(5)

    S_IMAD_WIDE_U32_I   R38, R11, 64, R6, CTRL_ALU(6)   ; flags[rank*64]
    S_STG_E_STRONG_SYS  R38, 0, R10, CTRL_RD(1, 6)

    S_MOV_R             R38, R6, CTRL_WAIT(2, 6)        ; wait STG rd bar 1
    S_MOV_R             R39, R7, CTRL_ALU(6)
    S_MOV_I             R44, 0,  CTRL_ALU(6)            ; p = 0
.arnq_poll_lp:
    S_LDG_E_STRONG_SYS  R36, R38, 0, CTRL_WR(2, 4)
    S_ISETP_U32_R       CMP_LT, P1, R36, R10, CTRL_WAIT_YLD(4, 13)
    S_BRA               .arnq_poll_lp, PRED_P1, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R38, R1, 64, R38, CTRL_ALU(6)
    S_IADD3_I           R44, R44, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R44, R12, CTRL_YLD(13)
    S_BRA               .arnq_poll_lp, PRED_P1, CTRL_ALU(5)

    S_STG_E             R8, 0, R10, CTRL_RD(1, 6)       ; save updated seq
    S_NOP               CTRL_WAIT(2, 1)

.arnq_sync_done:
    S_WARPSYNC_ALL      CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)

    ; --- Reduce in fixed order p = 0..tp-1, overlapping sx residual load from HBM ---
    S_LDG_E_128         R24, R4, 0,    CTRL_WR(4, 1)    ; sx[0..3] (bar 4)
    S_LDG_E_128         R28, R4, 4096, CTRL_WR(5, 1)    ; sx[4..7] (bar 5)
    S_MOV_I             R16, 0, CTRL_ALU(1)
    S_MOV_I             R17, 0, CTRL_ALU(1)
    S_MOV_I             R18, 0, CTRL_ALU(1)
    S_MOV_I             R19, 0, CTRL_ALU(1)
    S_MOV_I             R20, 0, CTRL_ALU(1)
    S_MOV_I             R21, 0, CTRL_ALU(1)
    S_MOV_I             R22, 0, CTRL_ALU(1)
    S_MOV_I             R23, 0, CTRL_ALU(1)
    S_MOV_I             R44, 0, CTRL_ALU(6)             ; p = 0
    S_IMAD_WIDE_U32_I   R38, R0, 16, R14, CTRL_ALU(6)   ; peer_ptr = slot_base + tid*16

.arnq_peer_lp:
    S_ISETP_U32_R       CMP_EQ, P2, R44, R11, CTRL_YLD(13) ; warp-uniform (p == rank)
    S_BRA               .arnq_add_local, PRED_P2, CTRL_ALU(5)
    S_BRA               .arnq_peer_fp16, PRED_P4, CTRL_ALU(5)

    ; Peer FP32 (2x 128-bit STRONG.SYS in flight)
    S_LDG_E_128_STRONG_SYS R32, R38, 0,    CTRL_WR_RD_WAIT(0, 2, 0, 1)
    S_LDG_E_128_STRONG_SYS R40, R38, 4096, CTRL_WR_RD_WAIT(1, 2, 0, 1)
    S_IMAD_WIDE_U32_R   R38, R1, R45, R38, CTRL_WAIT(4, 1) ; wait rd bar 2
    S_IADD3_I           R44, R44, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R44, R12, CTRL_YLD(13)
    S_FADD_R            R16, R16, R32, CTRL_WAIT(1, 1)
    S_FADD_R            R17, R17, R33, CTRL_ALU(1)
    S_FADD_R            R18, R18, R34, CTRL_ALU(1)
    S_FADD_R            R19, R19, R35, CTRL_ALU(1)
    S_FADD_R            R20, R20, R40, CTRL_WAIT(2, 1)
    S_FADD_R            R21, R21, R41, CTRL_ALU(1)
    S_FADD_R            R22, R22, R42, CTRL_ALU(1)
    S_FADD_R            R23, R23, R43, CTRL_ALU(6)
    S_BRA               .arnq_peer_lp, PRED_P1, CTRL_ALU(5)
    S_BRA               .arnq_peer_done, PRED_PT, CTRL_ALU(5)

.arnq_peer_fp16:
    ; Peer BF16 (1x 128-bit STRONG.SYS -> pure-ALU PRMT unpack to 8 FP32)
    S_LDG_E_128_STRONG_SYS R32, R38, 0, CTRL_WR_RD_WAIT(0, 2, 0, 1)
    S_IMAD_WIDE_U32_R   R38, R1, R45, R38, CTRL_WAIT(4, 1) ; wait rd bar 2
    S_IADD3_I           R44, R44, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R44, R12, CTRL_YLD(13)
    S_PRMT_I            R40, R34, 0x1044, RZ, CTRL_WAIT(1, 1)
    S_PRMT_I            R41, R34, 0x3244, RZ, CTRL_ALU(1)
    S_PRMT_I            R42, R35, 0x1044, RZ, CTRL_ALU(1)
    S_PRMT_I            R43, R35, 0x3244, RZ, CTRL_ALU(1)
    S_PRMT_I            R36, R32, 0x1044, RZ, CTRL_ALU(1)
    S_PRMT_I            R37, R32, 0x3244, RZ, CTRL_ALU(1)
    S_PRMT_I            R34, R33, 0x1044, RZ, CTRL_ALU(1)
    S_PRMT_I            R35, R33, 0x3244, RZ, CTRL_ALU(6)
    S_FADD_R            R16, R16, R36, CTRL_ALU(1)
    S_FADD_R            R17, R17, R37, CTRL_ALU(1)
    S_FADD_R            R18, R18, R34, CTRL_ALU(1)
    S_FADD_R            R19, R19, R35, CTRL_ALU(1)
    S_FADD_R            R20, R20, R40, CTRL_ALU(1)
    S_FADD_R            R21, R21, R41, CTRL_ALU(1)
    S_FADD_R            R22, R22, R42, CTRL_ALU(1)
    S_FADD_R            R23, R23, R43, CTRL_ALU(6)
    S_BRA               .arnq_peer_lp, PRED_P1, CTRL_ALU(5)
    S_BRA               .arnq_peer_done, PRED_PT, CTRL_ALU(5)

.arnq_add_local:
    ; Local already resident in R48..R55 (zero HBM/PCIe re-read!)
    S_IMAD_WIDE_U32_R   R38, R1, R45, R38, CTRL_ALU(6)
    S_IADD3_I           R44, R44, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R44, R12, CTRL_YLD(13)
    S_FADD_R            R16, R16, R48, CTRL_ALU(1)
    S_FADD_R            R17, R17, R49, CTRL_ALU(1)
    S_FADD_R            R18, R18, R50, CTRL_ALU(1)
    S_FADD_R            R19, R19, R51, CTRL_ALU(1)
    S_FADD_R            R20, R20, R52, CTRL_ALU(1)
    S_FADD_R            R21, R21, R53, CTRL_ALU(1)
    S_FADD_R            R22, R22, R54, CTRL_ALU(1)
    S_FADD_R            R23, R23, R55, CTRL_ALU(6)
    S_BRA               .arnq_peer_lp, PRED_P1, CTRL_ALU(5)

.arnq_peer_done:
    ; Add sx residual (bars 4 & 5) and write updated sx back to HBM
    S_FADD_R            R16, R16, R24, CTRL_WAIT(16, 1)
    S_FADD_R            R17, R17, R25, CTRL_ALU(1)
    S_FADD_R            R18, R18, R26, CTRL_ALU(1)
    S_FADD_R            R19, R19, R27, CTRL_ALU(1)
    S_FADD_R            R20, R20, R28, CTRL_WAIT(32, 1)
    S_FADD_R            R21, R21, R29, CTRL_ALU(1)
    S_FADD_R            R22, R22, R30, CTRL_ALU(1)
    S_FADD_R            R23, R23, R31, CTRL_ALU(6)
    S_STG_E_128         R4,  0,    R16, CTRL_RD(0, 1)
    S_STG_E_128         R4,  4096, R20, CTRL_RD(1, 1)

    ; --- Optional Fused RMSNorm (exact 0-ULP match to k_norm_quant256) ---
    S_MOV_C0            R46, 0x180, CTRL_ALU(1)         ; norm_w_va
    S_MOV_C0            R47, 0x184, CTRL_ALU(6)
    S_LOP3_R            R44, R46, R47, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R44, 0, CTRL_YLD(13)
    S_BRA               .arnq_exit, PRED_P0, CTRL_ALU(5)

    S_MOV_C0            R36, 0x188, CTRL_ALU(1)         ; out_norm_va
    S_MOV_C0            R37, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R11, 0x1a8, CTRL_ALU(1)         ; eps
    S_MOV_I             R12, 0x3a000000, CTRL_ALU(6)    ; inv_dim = 1.0f / 2048.0f
    S_IMAD_WIDE_U32_I   R46, R0, 16, R46, CTRL_ALU(1)   ; w_ptr
    S_IMAD_WIDE_U32_I   R36, R0, 16, R36, CTRL_ALU(6)   ; out_norm_ptr
    S_LDG_E_128         R24, R46, 0,    CTRL_WR(3, 1)   ; w0..3 (bar 3)
    S_LDG_E_128         R28, R46, 4096, CTRL_WR(4, 2)   ; w4..7 (bar 4)

    S_FMUL_R            R13, R16, R16, CTRL_ALU(1)
    S_FMUL_R            R14, R17, R17, CTRL_ALU(4)
    S_FFMA_R            R13, R18, R18, R13, CTRL_ALU(1)
    S_FFMA_R            R14, R19, R19, R14, CTRL_ALU(4)
    S_FFMA_R            R13, R20, R20, R13, CTRL_ALU(1)
    S_FFMA_R            R14, R21, R21, R14, CTRL_ALU(4)
    S_FFMA_R            R13, R22, R22, R13, CTRL_ALU(1)
    S_FFMA_R            R14, R23, R23, R14, CTRL_ALU(4)
    S_FADD_R            R13, R13, R14, CTRL_ALU(6)

    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R14, R13, _d, CTRL_WR(2, 4)
        S_FADD_R        R13, R13, R14, CTRL_WAIT(4, 6)
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_EQ, P0, R2, 0, CTRL_YLD(13)
    S_SHL_I             R14, R3, 2, CTRL_ALU(6)
    S_STS               R14, 0, R13, CTRL_ALU(4), PRED_P0
    S_BAR_SYNC          CTRL_ALU(6)

    S_LDS_128           R32, RZ, 0, CTRL_WR(2, 4)
    S_FADD_R            R13, R32, R33, CTRL_WAIT(4, 1)
    S_FADD_R            R14, R34, R35, CTRL_ALU(4)
    S_LDS_128           R32, RZ, 16, CTRL_WR(2, 1)
    S_FADD_R            R13, R13, R14, CTRL_ALU(4)
    S_FADD_R            R14, R32, R33, CTRL_WAIT(4, 1)
    S_FADD_R            R15, R34, R35, CTRL_ALU(4)
    S_FADD_R            R14, R14, R15, CTRL_ALU(4)
    S_FADD_R            R13, R13, R14, CTRL_ALU(4)
    S_FFMA_R            R13, R13, R12, R11, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R13, R13, CTRL_WR(2, 4)

    ; Wait sx STG rd bars 0+1 (3) + RSQ bar 2 (4) + w bars 3+4 (24) = mask 31!
    S_FMUL_R            R16, R16, R13, CTRL_WAIT(31, 1)
    S_FMUL_R            R17, R17, R13, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R13, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R13, CTRL_ALU(1)
    S_FMUL_R            R20, R20, R13, CTRL_ALU(1)
    S_FMUL_R            R21, R21, R13, CTRL_ALU(1)
    S_FMUL_R            R22, R22, R13, CTRL_ALU(1)
    S_FMUL_R            R23, R23, R13, CTRL_ALU(4)
    S_FMUL_R            R16, R16, R24, CTRL_ALU(1)
    S_FMUL_R            R17, R17, R25, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R26, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R27, CTRL_ALU(1)
    S_FMUL_R            R20, R20, R28, CTRL_ALU(1)
    S_FMUL_R            R21, R21, R29, CTRL_ALU(1)
    S_FMUL_R            R22, R22, R30, CTRL_ALU(1)
    S_FMUL_R            R23, R23, R31, CTRL_ALU(4)
    S_STG_E_128         R36, 0,    R16, CTRL_RD(0, 1)
    S_STG_E_128         R36, 4096, R20, CTRL_RD(1, 6)

    ; --- Optional Fused Q8_1 Quant (exact RMS_QUANT4 macro!) ---
    S_MOV_C0            R40, 0x190, CTRL_ALU(1)         ; imma_q_va
    S_MOV_C0            R41, 0x194, CTRL_ALU(1)
    S_MOV_C0            R42, 0x198, CTRL_ALU(1)         ; imma_sc_va
    S_MOV_C0            R43, 0x19c, CTRL_ALU(6)
    S_LOP3_R            R44, R40, R41, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R44, 0, CTRL_YLD(13)
    S_BRA               .arnq_exit, PRED_P0, CTRL_ALU(5)

    ; Wait out_norm STG rd bars 0+1 before RMS_QUANT4 reuses bars 0+1!
    S_SHF_R_U32_I       R44, R0, 3, CTRL_WAIT(3, 1)
    S_LOP3_I            R45, R0, 7, LOP3_AND, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R40, R0,  4, R40, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R42, R44, 8, R42, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P1, R45, 0, CTRL_YLD(13)
    RMS_QUANT4          16, 0
    RMS_QUANT4          20, 1024
    S_EXIT              PRED_PT, CTRL_ALU(5)

.arnq_exit:
    S_NOP               CTRL_WAIT(3, 1)
    FINISH

; ----------------------------------------------------------------------------
; 7. k_moe_gate_up_dp4a_topk_tp
;    Fused TP Warp-0 256-expert top-8 + bit-identical full-8 softmax +
;    slot slicing (s % tp == rank) + Q4_K DP4A Gate/Up/SwiGLU!
;    Eliminates BOTH k_moe_router_topk_256 AND k_moe_slice_slots_sm80 (-80 QMDs/tok).
;    grid = (ceil(ffwidth/4), topk_local, 1), block = 128, regs = 56 (max_reg=R47), shmem = 0x400
;    c0[0x160..0x1b7]: identical to k_moe_gate_up_dp4a_topk (0x198=sids_tp, 0x1a0=sprob_tp)
;    c0[0x1b8] u32 tp       (2, 4, or 8)
;    c0[0x1bc] u32 rank     (0..tp-1)
;    c0[0x1c0] u32 tp_shift (1, 2, or 3)
; ----------------------------------------------------------------------------
KERNEL k_moe_gate_up_dp4a_topk_tp
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 4)
    S_ISETP_U32_I       CMP_GE, P0, R0, 32, CTRL_WAIT_YLD(7, 13)
    S_BRA               .tptk_wait, PRED_P0, CTRL_ALU(5)

    S_MOV_C0            R4, 0x1b0, CTRL_ALU(1)          ; sroute_va
    S_MOV_C0            R5, 0x1b4, CTRL_ALU(1)
    S_MOV_C0            R6, 0x1b8, CTRL_ALU(1)          ; tp
    S_MOV_C0            R7, 0x1bc, CTRL_ALU(6)          ; rank
    S_IMAD_WIDE_U32_I   R4, R0, 32, R4, CTRL_ALU(6)
    S_LDG_E_128         R8,  R4, 0,  CTRL_WR(0, 1)      ; v0..v3
    S_LDG_E_128         R12, R4, 16, CTRL_WR(1, 1)      ; v4..v7
    S_LOP3_R            R3, R1, R2, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P6, R3, 0, CTRL_YLD(13) ; P6 = CTA (0,0)
    ; Target global rank for CTA_Y = j is slot = j * tp + rank -> n_iters = slot + 1
    S_IMAD_R            R23, R2, R6, R7, CTRL_ALU(6)
    S_IADD3_I           R23, R23, 1, RZ, CTRL_ALU(6)
    S_MOV_I             R23, 8, CTRL_ALU(6), PRED_P6    ; CTA (0,0) runs all 8
    S_SHL_I             R22, R0, 3, CTRL_ALU(1)         ; base_id = lane * 8
    S_MOV_I             R21, 0xff800000, CTRL_ALU(1)    ; -inf
    S_MOV_I             R20, 0, CTRL_ALU(6)             ; iter k = 0
    S_NOP               CTRL_WAIT(3, 1)                 ; wait sroute bars 0+1

.tptk_iter:
    S_FSETP_R           CMP_GT, P0, R9,  R8,  CTRL_ALU(1)
    S_FSETP_R           CMP_GT, P1, R11, R10, CTRL_ALU(1)
    S_FSETP_R           CMP_GT, P2, R13, R12, CTRL_ALU(1)
    S_FSETP_R           CMP_GT, P3, R15, R14, CTRL_YLD(13)
    S_FSEL_R            R26, R9,  R8,  P0, CTRL_ALU(1)
    S_FSEL_R            R28, R11, R10, P1, CTRL_ALU(1)
    S_FSEL_R            R30, R13, R12, P2, CTRL_ALU(1)
    S_FSEL_R            R32, R15, R14, P3, CTRL_ALU(1)
    S_IADD3_I           R27, R22, 0, RZ, CTRL_ALU(1)
    S_IADD3_I           R29, R22, 2, RZ, CTRL_ALU(1)
    S_IADD3_I           R31, R22, 4, RZ, CTRL_ALU(1)
    S_IADD3_I           R33, R22, 6, RZ, CTRL_ALU(1)
    S_IADD3_I           R27, R22, 1, RZ, CTRL_ALU(1), PRED_P0
    S_IADD3_I           R29, R22, 3, RZ, CTRL_ALU(1), PRED_P1
    S_IADD3_I           R31, R22, 5, RZ, CTRL_ALU(1), PRED_P2
    S_IADD3_I           R33, R22, 7, RZ, CTRL_ALU(4), PRED_P3

    S_FSETP_R           CMP_GT, P0, R28, R26, CTRL_ALU(1)
    S_FSETP_R           CMP_GT, P1, R32, R30, CTRL_YLD(13)
    S_FSEL_R            R26, R28, R26, P0, CTRL_ALU(1)
    S_SEL_R             R27, R29, R27, P0, CTRL_ALU(1)
    S_FSEL_R            R30, R32, R30, P1, CTRL_ALU(1)
    S_SEL_R             R31, R33, R31, P1, CTRL_ALU(6)

    S_FSETP_R           CMP_GT, P0, R30, R26, CTRL_YLD(13)
    S_FSEL_R            R16, R30, R26, P0, CTRL_ALU(1)
    S_SEL_R             R17, R31, R27, P0, CTRL_ALU(6)

    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R18, R16, _d, CTRL_WR(0, 1)
        S_SHFL_BFLY     R19, R17, _d, CTRL_WR(1, 4)
        S_FSETP_R       CMP_GT, P0, R18, R16, CTRL_WAIT(3, 1)
        S_FSETP_R       CMP_EQ, P1, R18, R16, CTRL_ALU(1)
        S_ISETP_U32_R   CMP_LT, P2, R19, R17, CTRL_YLD(13)
        S_SEL_R         R17, R19, R17, P2, CTRL_ALU(1), PRED_P1
        S_MOV_R         R17, R19, CTRL_ALU(1), PRED_P0
        S_MOV_R         R16, R18, CTRL_ALU(6), PRED_P0
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_R       CMP_EQ, P3, R20, R0, CTRL_YLD(13)
    S_IADD3_I           R20, R20, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_EQ, P4, R20, R23, CTRL_YLD(13)
    S_MOV_R             R24, R16, CTRL_ALU(1), PRED_P3
    S_MOV_R             R25, R17, CTRL_ALU(1), PRED_P3
    S_BRA               .tptk_done, PRED_P4, CTRL_ALU(5)

    S_ISUB_R            R18, R17, R22, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R18, 0, CTRL_YLD(13)
    S_ISETP_U32_I       CMP_EQ, P1, R18, 1, CTRL_YLD(13)
    S_ISETP_U32_I       CMP_EQ, P2, R18, 2, CTRL_YLD(13)
    S_ISETP_U32_I       CMP_EQ, P3, R18, 3, CTRL_YLD(13)
    S_MOV_R             R8,  R21, CTRL_ALU(1), PRED_P0
    S_MOV_R             R9,  R21, CTRL_ALU(1), PRED_P1
    S_MOV_R             R10, R21, CTRL_ALU(1), PRED_P2
    S_MOV_R             R11, R21, CTRL_ALU(1), PRED_P3
    S_ISETP_U32_I       CMP_EQ, P0, R18, 4, CTRL_YLD(13)
    S_ISETP_U32_I       CMP_EQ, P1, R18, 5, CTRL_YLD(13)
    S_ISETP_U32_I       CMP_EQ, P2, R18, 6, CTRL_YLD(13)
    S_ISETP_U32_I       CMP_EQ, P3, R18, 7, CTRL_YLD(13)
    S_MOV_R             R12, R21, CTRL_ALU(1), PRED_P0
    S_MOV_R             R13, R21, CTRL_ALU(1), PRED_P1
    S_MOV_R             R14, R21, CTRL_ALU(1), PRED_P2
    S_MOV_R             R15, R21, CTRL_ALU(6), PRED_P3
    S_BRA               .tptk_iter, PRED_PT, CTRL_ALU(5)

.tptk_done:
    S_BRA               .tptk_cta00, PRED_P6, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_YLD(13)
    S_STS               RZ, 0, R17, CTRL_ALU(4), PRED_P0
    S_BRA               .tptk_wait, PRED_PT, CTRL_ALU(5)

.tptk_cta00:
    S_MOV_C0            R6,  0x198, CTRL_ALU(1)         ; sids_tp
    S_MOV_C0            R7,  0x19c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x1a0, CTRL_ALU(1)         ; sprob_tp
    S_MOV_C0            R9,  0x1a4, CTRL_ALU(1)
    S_MOV_C0            R12, 0x1a8, CTRL_ALU(1)         ; expert_scale
    S_MOV_C0            R16, 0x1b8, CTRL_ALU(1)         ; tp
    S_MOV_C0            R17, 0x1bc, CTRL_ALU(1)         ; rank
    S_MOV_C0            R18, 0x1c0, CTRL_ALU(6)         ; tp_shift

    ; CTA (0,0) owns slot = 0*tp + rank = rank -> lane rank writes SMEM[0] = id[rank]!
    S_ISETP_U32_R       CMP_EQ, P0, R0, R17, CTRL_YLD(13)
    S_STS               RZ, 0, R25, CTRL_ALU(4), PRED_P0

    ; Bit-identical softmax over ALL 8 top-k experts (lanes 0..7)
    S_SHFL_IDX          R14, R24, 0, CTRL_WR(1, 4)
    S_FSUB_R            R13, R24, R14, CTRL_WAIT(2, 6)
    S_FMUL_I            R13, R13, F32_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R13, R13, CTRL_WR(2, 4)
    S_MOV_R             R15, R13, CTRL_WAIT(4, 6)
    %assign _d 4
    %rep 3
        S_SHFL_BFLY     R14, R15, _d, CTRL_WR(0, 4)
        S_FADD_R        R15, R15, R14, CTRL_WAIT(1, 6)
        %assign _d (_d >> 1)
    %endrep
    S_MUFU              MUFU_RCP, R15, R15, CTRL_WR(2, 4)
    S_FMUL_R            R15, R15, R12, CTRL_WAIT(4, 6)
    S_FMUL_R            R13, R13, R15, CTRL_ALU(6)      ; prob[lane]

    ; Select ONLY slots belonging to this rank: (lane < 8) && ((lane & (tp-1)) == rank)
    S_IADD3_I           R19, R16, -1, RZ, CTRL_ALU(6)
    S_LOP3_R            R19, R0, R19, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P1, R0, 8, CTRL_YLD(13)
    S_ISETP_U32_R       CMP_EQ, P2, R19, R17, CTRL_YLD(13)
    S_MOV_I             R20, 0, CTRL_ALU(6)
    S_MOV_I             R20, 1, CTRL_ALU(6), PRED_P1
    S_MOV_I             R20, 0, CTRL_ALU(6), PRED_NP2
    S_ISETP_U32_I       CMP_NE, P1, R20, 0, CTRL_YLD(13)

    ; Local index j = lane >> tp_shift (tp_shift in {1, 2, 3})
    S_SHF_R_U32_I       R21, R0, 1, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R18, 2, CTRL_YLD(13)
    S_ISETP_U32_I       CMP_EQ, P3, R18, 3, CTRL_YLD(13)
    S_SHF_R_U32_I       R21, R0, 2, CTRL_ALU(6), PRED_P2
    S_SHF_R_U32_I       R21, R0, 3, CTRL_ALU(6), PRED_P3

    S_IMAD_WIDE_U32_I   R6, R21, 4, R6, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R21, 4, R8, CTRL_ALU(6)
    S_STG_E             R6, 0, R25, CTRL_RD(4, 1), PRED_P1 ; sids_tp[j]
    S_STG_E             R8, 0, R13, CTRL_RD(5, 1), PRED_P1 ; sprob_tp[j]
    S_NOP               CTRL_WAIT(48, 1)

.tptk_wait:
    S_BAR_SYNC          CTRL_ALU(6)
    Q4_GATE_UP_ROWS     1
