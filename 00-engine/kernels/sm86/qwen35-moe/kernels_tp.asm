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
    S_LDG_E_128_STRONG_SYS R32, R16, 0,    CTRL_WR_RD_WAIT(0, 2, 0, 6)
    S_LDG_E_128_STRONG_SYS R36, R16, 4096, CTRL_WR_RD_WAIT(1, 2, 0, 6)
    S_BRA               .arp_peer_add, PRED_PT, CTRL_ALU(5)
.arp_use_local:
    S_LDG_E_128         R32, R20, 0,    CTRL_WR_RD_WAIT(0, 2, 0, 1)
    S_LDG_E_128         R36, R20, 4096, CTRL_WR_RD_WAIT(1, 2, 0, 6)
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
;    Fused 1-shot Dual-NUMA decode AllReduce (dim == 2048, FP32 8 KiB or
;    --ar-bf16 4 KiB wire) + Residual Add into sx + RMSNorm + Q8_1 Quant!
;    Ranks 0..3 upload to ar_s0_va (NUMA 0), ranks 4..7 upload to ar_s1_va (NUMA 1).
;    grid = (1, 1, 1), block = 256, regs = 64 (max_reg=R59), shmem = 0x400
;    c0[0x160] u64 src_va       (sdn or srouted, 2048 f32, 16B aligned)
;    c0[0x168] u64 sx_va        (residual + updated hidden state, 2048 f32)
;    c0[0x170] u64 ar_s0_va     (socket-0 64 MiB sysmem buffer; flags at +lrank*64)
;    c0[0x178] u64 ar_seq_va    (rank-local u32 monotonic seq at offset 0)
;    c0[0x180] u64 norm_w_va    (RMSNorm weight VA; 0 = skip norm + quant)
;    c0[0x188] u64 out_norm_va  (sx_norm or snorm, 2048 f32)
;    c0[0x190] u64 imma_q_va    (Q8_1 int8 buffer; 0 = skip Q8_1 quant)
;    c0[0x198] u64 imma_sc_va   (Q8_1 (d,s) buffer)
;    c0[0x1a0] u32 rank         (0..tp-1)
;    c0[0x1a4] u32 tp           (2..8)
;    c0[0x1a8] f32 eps          (RMSNorm epsilon)
;    c0[0x1ac] u32 ar_bf16      (0 = FP32 8 KiB wire, 1 = BF16 4 KiB wire)
;    c0[0x1b0] u64 ar_s1_va     (socket-1 64 MiB sysmem buffer; == ar_s0_va if tp<8)
; ----------------------------------------------------------------------------
KERNEL k_allreduce_norm_quant256_sm80
    S_S2R               R0,  SR_TID_X, CTRL_WR(0, 1)
    S_MOV_C0            R46, 0x160, CTRL_ALU(1)         ; src_va
    S_MOV_C0            R47, 0x164, CTRL_ALU(1)
    S_MOV_C0            R4,  0x168, CTRL_ALU(1)         ; sx_va
    S_MOV_C0            R5,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R6,  0x170, CTRL_ALU(1)         ; ar_s0_va
    S_MOV_C0            R7,  0x174, CTRL_ALU(1)
    S_MOV_C0            R56, 0x1b0, CTRL_ALU(1)         ; ar_s1_va
    S_MOV_C0            R57, 0x1b4, CTRL_ALU(1)
    S_MOV_C0            R8,  0x178, CTRL_ALU(1)         ; ar_seq_va
    S_MOV_C0            R9,  0x17c, CTRL_ALU(1)
    S_MOV_C0            R11, 0x1a0, CTRL_ALU(1)         ; rank
    S_MOV_C0            R12, 0x1a4, CTRL_ALU(1)         ; tp
    S_MOV_C0            R13, 0x1ac, CTRL_ALU(1)         ; ar_bf16
    S_MOV_I             R1,  1,     CTRL_ALU(6)         ; const 1

    ; Wait tid bar 0; precompute lane, warp, src_ptr, sx_ptr (coalesced +0 / +4096)
    S_LOP3_I            R2,  R0, 31, LOP3_AND, CTRL_WAIT(1, 1) ; lane
    S_SHF_R_U32_I       R3,  R0, 5,  CTRL_ALU(1)               ; warp
    S_IMAD_WIDE_U32_I   R46, R0, 16, R46, CTRL_ALU(1)          ; src_ptr
    S_IMAD_WIDE_U32_I   R4,  R0, 16, R4,  CTRL_ALU(6)          ; sx_ptr

    ; Issue seq + both local src 128-bit loads in parallel (keep local in R48..R55!)
    S_LDG_E             R10, R8,  0,    CTRL_WR(0, 6)   ; seq (bar 0)
    S_LDG_E_128         R48, R46, 0,    CTRL_WR(1, 1)   ; local src[0..3] (bar 1)
    S_LDG_E_128         R52, R46, 4096, CTRL_WR(2, 1)   ; local src[4..7] (bar 2)

    ; seq += 1; slot_off = (seq & 1) ? SLOT1 : SLOT0
    S_IADD3_I           R10, R10, 1, RZ, CTRL_WAIT(1, 6) ; wait seq bar 0
    S_LOP3_I            R44, R10, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R44, 0, CTRL_YLD(13)
    S_MOV_I             R44, AR_SLOT0_OFF, CTRL_ALU(6)
    S_MOV_I             R44, AR_SLOT1_OFF, CTRL_ALU(6), PRED_P0
    S_IMAD_WIDE_U32_R   R14, R1, R44, R6,  CTRL_ALU(1)  ; slot_s0
    S_IMAD_WIDE_U32_R   R58, R1, R44, R56, CTRL_ALU(6)  ; slot_s1

    ; Select NUMA-local upload buffer: P3 = (rank >= 4), R36 = lrank = rank & 3
    S_ISETP_U32_I       CMP_GE, P3, R11, 4, CTRL_YLD(13)
    S_LOP3_I            R36, R11, 3, LOP3_AND, CTRL_ALU(6)
    S_SEL_R             R46, R58, R14, P3, CTRL_ALU(1)  ; my_slot_base lo
    S_SEL_R             R47, R59, R15, P3, CTRL_ALU(6)  ; my_slot_base hi

    S_ISETP_U32_I       CMP_NE, P4, R13, 0, CTRL_YLD(13) ; P4 = (ar_bf16 != 0)
    S_BRA               .arnq_up_fp16, PRED_P4, CTRL_ALU(5)

    ; --- Upload FP32 wire (8 KiB/rank) to NUMA-local slot ---
    S_MOV_I             R45, 8192, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R46, R36, R45, R46, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R46, R0,  16,  R46, CTRL_ALU(6)
    S_STG_E_128_STRONG_SYS R46, 0,    R48, CTRL_RD_WAIT(3, 2, 1)
    S_STG_E_128_STRONG_SYS R46, 4096, R52, CTRL_RD_WAIT(3, 4, 6)
    S_BRA               .arnq_barrier, PRED_PT, CTRL_ALU(5)

.arnq_up_fp16:
    ; --- Upload BF16 wire (4 KiB/rank) to NUMA-local slot ---
    S_MOV_I             R45, 4096, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R46, R36, R45, R46, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R46, R0,  16,  R46, CTRL_WAIT(6, 6)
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
    S_STG_E_128_STRONG_SYS R46, 0, R32, CTRL_RD(3, 6)
    S_PRMT_I            R48, R32, 0x1044, RZ, CTRL_ALU(1)
    S_PRMT_I            R49, R32, 0x3244, RZ, CTRL_ALU(1)
    S_PRMT_I            R50, R33, 0x1044, RZ, CTRL_ALU(1)
    S_PRMT_I            R51, R33, 0x3244, RZ, CTRL_ALU(1)
    S_PRMT_I            R52, R34, 0x1044, RZ, CTRL_ALU(1)
    S_PRMT_I            R53, R34, 0x3244, RZ, CTRL_ALU(1)
    S_PRMT_I            R54, R35, 0x1044, RZ, CTRL_ALU(1)
    S_PRMT_I            R55, R35, 0x3244, RZ, CTRL_ALU(6)

.arnq_barrier:
    S_MEMBAR_ALL_SYS    CTRL_WAIT(8, 5)
    S_BAR_SYNC          CTRL_ALU(6)

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_BRA               .arnq_sync_done, PRED_P0, CTRL_ALU(5)

    ; Thread 0 writes NUMA-local flag: (rank >= 4 ? ar_s1 : ar_s0) + lrank*64
    S_SEL_R             R38, R56, R6, P3, CTRL_ALU(1)
    S_SEL_R             R39, R57, R7, P3, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R38, R36, 64, R38, CTRL_ALU(6)
    S_STG_E_STRONG_SYS  R38, 0, R10, CTRL_RD(1, 6)

    ; Poll p = 0..tp-1 (p<4 on ar_s0, p>=4 on ar_s1)
    S_MOV_R             R38, R6, CTRL_WAIT(2, 1)
    S_MOV_R             R39, R7, CTRL_ALU(1)
    S_MOV_I             R44, 0,  CTRL_ALU(6)
.arnq_poll_lp:
    S_LDG_E_STRONG_SYS  R36, R38, 0, CTRL_WR(2, 4)
    S_ISETP_U32_R       CMP_LT, P1, R36, R10, CTRL_WAIT_YLD(4, 13)
    S_BRA               .arnq_poll_lp, PRED_P1, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R38, R1, 64, R38, CTRL_ALU(1)
    S_IADD3_I           R44, R44, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R44, 4, CTRL_YLD(13)
    S_MOV_R             R38, R56, CTRL_ALU(1), PRED_P2  ; switch to ar_s1 at p == 4
    S_MOV_R             R39, R57, CTRL_ALU(6), PRED_P2
    S_ISETP_U32_R       CMP_LT, P1, R44, R12, CTRL_YLD(13)
    S_BRA               .arnq_poll_lp, PRED_P1, CTRL_ALU(5)

    S_STG_E             R8, 0, R10, CTRL_RD(1, 6)
    S_NOP               CTRL_WAIT(2, 1)

.arnq_sync_done:
    S_WARPSYNC_ALL      CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)

    ; Reduce in fixed order p = 0..tp-1 (p<4 from slot_s0, p>=4 from slot_s1)
    S_LDG_E_128         R24, R4, 0,    CTRL_WR(4, 1)
    S_LDG_E_128         R28, R4, 4096, CTRL_WR(5, 1)
    S_MOV_I             R16, 0, CTRL_ALU(1)
    S_MOV_I             R17, 0, CTRL_ALU(1)
    S_MOV_I             R18, 0, CTRL_ALU(1)
    S_MOV_I             R19, 0, CTRL_ALU(1)
    S_MOV_I             R20, 0, CTRL_ALU(1)
    S_MOV_I             R21, 0, CTRL_ALU(1)
    S_MOV_I             R22, 0, CTRL_ALU(1)
    S_MOV_I             R23, 0, CTRL_ALU(1)
    S_MOV_I             R44, 0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R38, R0, 16, R14, CTRL_ALU(1)   ; peer_ptr = slot_s0 + tid*16
    S_IMAD_WIDE_U32_I   R58, R0, 16, R58, CTRL_ALU(6)   ; peer_s1  = slot_s1 + tid*16

.arnq_peer_lp:
    S_ISETP_U32_R       CMP_EQ, P2, R44, R11, CTRL_YLD(13)
    S_BRA               .arnq_add_local, PRED_P2, CTRL_ALU(5)
    S_BRA               .arnq_peer_fp16, PRED_P4, CTRL_ALU(5)

    S_LDG_E_128_STRONG_SYS R32, R38, 0,    CTRL_WR_RD_WAIT(0, 2, 0, 1)
    S_LDG_E_128_STRONG_SYS R40, R38, 4096, CTRL_WR_RD_WAIT(1, 2, 0, 6)
    S_IMAD_WIDE_U32_R   R38, R1, R45, R38, CTRL_WAIT(4, 1)
    S_IADD3_I           R44, R44, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P3, R44, 4, CTRL_YLD(13)
    S_MOV_R             R38, R58, CTRL_ALU(1), PRED_P3
    S_MOV_R             R39, R59, CTRL_ALU(6), PRED_P3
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
    S_LDG_E_128_STRONG_SYS R32, R38, 0, CTRL_WR_RD_WAIT(0, 2, 0, 6)
    S_IMAD_WIDE_U32_R   R38, R1, R45, R38, CTRL_WAIT(4, 1)
    S_IADD3_I           R44, R44, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P3, R44, 4, CTRL_YLD(13)
    S_MOV_R             R38, R58, CTRL_ALU(1), PRED_P3
    S_MOV_R             R39, R59, CTRL_ALU(6), PRED_P3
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
    S_IMAD_WIDE_U32_R   R38, R1, R45, R38, CTRL_ALU(6)
    S_IADD3_I           R44, R44, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P3, R44, 4, CTRL_YLD(13)
    S_MOV_R             R38, R58, CTRL_ALU(1), PRED_P3
    S_MOV_R             R39, R59, CTRL_ALU(6), PRED_P3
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

    S_FMUL_R            R13, R16, R16, CTRL_ALU(6)
    S_FMUL_R            R14, R17, R17, CTRL_ALU(6)
    S_FFMA_R            R13, R18, R18, R13, CTRL_ALU(6)
    S_FFMA_R            R14, R19, R19, R14, CTRL_ALU(6)
    S_FFMA_R            R13, R20, R20, R13, CTRL_ALU(6)
    S_FFMA_R            R14, R21, R21, R14, CTRL_ALU(6)
    S_FFMA_R            R13, R22, R22, R13, CTRL_ALU(6)
    S_FFMA_R            R14, R23, R23, R14, CTRL_ALU(6)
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
    S_FADD_R            R14, R34, R35, CTRL_ALU(6)
    S_LDS_128           R32, RZ, 16, CTRL_WR(2, 1)
    S_FADD_R            R13, R13, R14, CTRL_ALU(4)
    S_FADD_R            R14, R32, R33, CTRL_WAIT(4, 6)
    S_FADD_R            R15, R34, R35, CTRL_ALU(6)
    S_FADD_R            R14, R14, R15, CTRL_ALU(6)
    S_FADD_R            R13, R13, R14, CTRL_ALU(6)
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
    S_FMUL_R            R23, R23, R31, CTRL_ALU(6)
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
    S_STG_E             R6, 0, R25, CTRL_RD(4, 6), PRED_P1 ; sids_tp[j]
    S_STG_E             R8, 0, R13, CTRL_RD(5, 6), PRED_P1 ; sprob_tp[j]
    S_NOP               CTRL_WAIT(48, 1)

.tptk_wait:
    S_BAR_SYNC          CTRL_ALU(6)
    Q4_GATE_UP_ROWS     1

; ----------------------------------------------------------------------------
; 9. k_allreduce_norm_quant256_p2p_sm80
;    Push-Only Full BAR1 P2P Mesh Fused Decode AllReduce + Residual + RMSNorm + Q8_1!
;    ZERO PCIe reads: every rank pushes data + flag into peers' local HBM2e mailboxes
;    (p2p_base + p * AR_P2P_STRIDE), then polls & reduces 100% from its OWN local HBM2e.
;    grid = (1, 1, 1), block = 256, regs = 64 (max_reg=R59), shmem = 0x400
;    c0[0x160..0x1ac]: identical to k_allreduce_norm_quant256_sm80 (c0[0x170] = p2p_base)
; ----------------------------------------------------------------------------
KERNEL k_allreduce_norm_quant256_p2p_sm80
    S_S2R               R0,  SR_TID_X, CTRL_WR(0, 1)
    S_MOV_C0            R46, 0x160, CTRL_ALU(1)         ; src_va
    S_MOV_C0            R47, 0x164, CTRL_ALU(1)
    S_MOV_C0            R4,  0x168, CTRL_ALU(1)         ; sx_va
    S_MOV_C0            R5,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R6,  0x170, CTRL_ALU(1)         ; p2p_base
    S_MOV_C0            R7,  0x174, CTRL_ALU(1)
    S_MOV_C0            R8,  0x178, CTRL_ALU(1)         ; ar_seq_va
    S_MOV_C0            R9,  0x17c, CTRL_ALU(1)
    S_MOV_C0            R11, 0x1a0, CTRL_ALU(1)         ; rank
    S_MOV_C0            R12, 0x1a4, CTRL_ALU(1)         ; tp
    S_MOV_C0            R13, 0x1ac, CTRL_ALU(1)         ; ar_bf16
    S_MOV_I             R1,  1,     CTRL_ALU(6)

    S_LOP3_I            R2,  R0, 31, LOP3_AND, CTRL_WAIT(1, 1)
    S_SHF_R_U32_I       R3,  R0, 5,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R46, R0, 16, R46, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R4,  R0, 16, R4,  CTRL_ALU(6)

    S_LDG_E             R10, R8,  0,    CTRL_WR(0, 6)   ; seq (bar 0)
    S_LDG_E_128         R48, R46, 0,    CTRL_WR(1, 1)   ; local src[0..3] (bar 1)
    S_LDG_E_128         R52, R46, 4096, CTRL_WR(2, 1)   ; local src[4..7] (bar 2)

    S_IADD3_I           R10, R10, 1, RZ, CTRL_WAIT(1, 6)
    S_LOP3_I            R44, R10, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R44, 0, CTRL_YLD(13)
    S_MOV_I             R58, AR_P2P_SLOT0_OFF, CTRL_ALU(6)
    S_MOV_I             R58, AR_P2P_SLOT1_OFF, CTRL_ALU(6), PRED_P0
    S_MOV_I             R59, AR_P2P_STRIDE,    CTRL_ALU(6)
    ; my_mb = p2p_base + rank * AR_P2P_STRIDE -> R56:R57; my_slot = my_mb + slot_off -> R14:R15
    S_IMAD_WIDE_U32_R   R56, R11, R59, R6, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R14, R1,  R58, R56, CTRL_ALU(6)

    S_ISETP_U32_I       CMP_NE, P4, R13, 0, CTRL_YLD(13) ; P4 = ar_bf16
    S_MOV_I             R45, 8192, CTRL_ALU(6)
    S_MOV_I             R45, 4096, CTRL_ALU(6), PRED_P4
    S_NOP               CTRL_WAIT(6, 1)                 ; wait local src bars 1+2 (R48..R55)
    S_BRA               .p2pd_push_init, PRED_NP4, CTRL_ALU(5)

    ; Pack BF16 into R32..R35 + unpack back to R48..R55 for bit-exact local sum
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
    S_PRMT_I            R48, R32, 0x1044, RZ, CTRL_ALU(1)
    S_PRMT_I            R49, R32, 0x3244, RZ, CTRL_ALU(1)
    S_PRMT_I            R50, R33, 0x1044, RZ, CTRL_ALU(1)
    S_PRMT_I            R51, R33, 0x3244, RZ, CTRL_ALU(1)
    S_PRMT_I            R52, R34, 0x1044, RZ, CTRL_ALU(1)
    S_PRMT_I            R53, R34, 0x3244, RZ, CTRL_ALU(1)
    S_PRMT_I            R54, R35, 0x1044, RZ, CTRL_ALU(1)
    S_PRMT_I            R55, R35, 0x3244, RZ, CTRL_ALU(6)

.p2pd_push_init:
    ; Push data to every peer p != rank: peer_dst = p2p_base + p*STRIDE + slot_off + rank*rank_stride + tid*16
    S_IMAD_R            R44, R11, R45, R58, CTRL_ALU(6) ; slot_off + rank*rank_stride
    S_IMAD_WIDE_U32_R   R46, R1,  R44, R6,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R46, R0,  16,  R46, CTRL_ALU(6) ; peer_dst for p = 0
    S_MOV_I             R44, 0, CTRL_ALU(6)             ; p = 0
.p2pd_push_lp:
    S_ISETP_U32_R       CMP_EQ, P2, R44, R11, CTRL_YLD(13)
    S_BRA               .p2pd_push_next, PRED_P2, CTRL_ALU(5)
    S_BRA               .p2pd_push_bf16, PRED_P4, CTRL_ALU(5)
    S_STG_E_128_STRONG_SYS R46, 0,    R48, CTRL_RD(3, 1)
    S_STG_E_128_STRONG_SYS R46, 4096, R52, CTRL_RD(4, 6)
    S_NOP               CTRL_WAIT(24, 1)
    S_BRA               .p2pd_push_next, PRED_PT, CTRL_ALU(5)
.p2pd_push_bf16:
    S_STG_E_128_STRONG_SYS R46, 0, R32, CTRL_RD(3, 6)
    S_NOP               CTRL_WAIT(8, 1)
.p2pd_push_next:
    S_IMAD_WIDE_U32_R   R46, R1, R59, R46, CTRL_ALU(1)  ; += AR_P2P_STRIDE
    S_IADD3_I           R44, R44, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R44, R12, CTRL_YLD(13)
    S_BRA               .p2pd_push_lp, PRED_P1, CTRL_ALU(5)

    S_MEMBAR_ALL_SYS    CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_BRA               .p2pd_sync_done, PRED_P0, CTRL_ALU(5)

    ; Thread 0 pushes flag seq to EVERY peer p != rank's local HBM2e mailbox
    S_IMAD_WIDE_U32_I   R38, R11, 64, R6, CTRL_ALU(6)   ; p2p_base + rank*64
    S_MOV_I             R44, 0, CTRL_ALU(6)
.p2pd_fpush_lp:
    S_ISETP_U32_R       CMP_EQ, P2, R44, R11, CTRL_YLD(13)
    S_BRA               .p2pd_fpush_next, PRED_P2, CTRL_ALU(5)
    S_STG_E_STRONG_SYS  R38, 0, R10, CTRL_RD(1, 6)
    S_NOP               CTRL_WAIT(2, 1)
.p2pd_fpush_next:
    S_IMAD_WIDE_U32_R   R38, R1, R59, R38, CTRL_ALU(1)
    S_IADD3_I           R44, R44, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R44, R12, CTRL_YLD(13)
    S_BRA               .p2pd_fpush_lp, PRED_P1, CTRL_ALU(5)

    ; Thread 0 polls 100% LOCAL HBM2e flags: my_mb + p*64 >= seq (p != rank)
    S_MOV_R             R38, R56, CTRL_ALU(1)
    S_MOV_R             R39, R57, CTRL_ALU(1)
    S_MOV_I             R44, 0,   CTRL_ALU(6)
.p2pd_poll_lp:
    S_ISETP_U32_R       CMP_EQ, P2, R44, R11, CTRL_YLD(13)
    S_BRA               .p2pd_poll_next, PRED_P2, CTRL_ALU(5)
.p2pd_poll_spin:
    S_LDG_E_STRONG_SYS  R36, R38, 0, CTRL_WR(2, 4)
    S_ISETP_U32_R       CMP_LT, P1, R36, R10, CTRL_WAIT_YLD(4, 13)
    S_BRA               .p2pd_poll_spin, PRED_P1, CTRL_ALU(5)
.p2pd_poll_next:
    S_IMAD_WIDE_U32_I   R38, R1, 64, R38, CTRL_ALU(1)
    S_IADD3_I           R44, R44, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R44, R12, CTRL_YLD(13)
    S_BRA               .p2pd_poll_lp, PRED_P1, CTRL_ALU(5)

    S_STG_E             R8, 0, R10, CTRL_RD(1, 6)
    S_NOP               CTRL_WAIT(2, 1)

.p2pd_sync_done:
    S_WARPSYNC_ALL      CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)

    ; 100% LOCAL HBM2e reduce from my_slot (R14:R15) + overlap sx load!
    S_LDG_E_128         R24, R4, 0,    CTRL_WR(4, 1)
    S_LDG_E_128         R28, R4, 4096, CTRL_WR(5, 1)
    S_MOV_I             R16, 0, CTRL_ALU(1)
    S_MOV_I             R17, 0, CTRL_ALU(1)
    S_MOV_I             R18, 0, CTRL_ALU(1)
    S_MOV_I             R19, 0, CTRL_ALU(1)
    S_MOV_I             R20, 0, CTRL_ALU(1)
    S_MOV_I             R21, 0, CTRL_ALU(1)
    S_MOV_I             R22, 0, CTRL_ALU(1)
    S_MOV_I             R23, 0, CTRL_ALU(1)
    S_MOV_I             R44, 0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R38, R0, 16, R14, CTRL_ALU(6)   ; my_slot + tid*16

.p2pd_peer_lp:
    S_ISETP_U32_R       CMP_EQ, P2, R44, R11, CTRL_YLD(13)
    S_BRA               .p2pd_add_local, PRED_P2, CTRL_ALU(5)
    S_BRA               .p2pd_peer_bf16, PRED_P4, CTRL_ALU(5)

    S_LDG_E_128_STRONG_SYS R32, R38, 0,    CTRL_WR_RD_WAIT(0, 2, 0, 1)
    S_LDG_E_128_STRONG_SYS R40, R38, 4096, CTRL_WR_RD_WAIT(1, 2, 0, 6)
    S_IMAD_WIDE_U32_R   R38, R1, R45, R38, CTRL_WAIT(4, 1)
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
    S_BRA               .p2pd_peer_lp, PRED_P1, CTRL_ALU(5)
    S_BRA               .p2pd_peer_done, PRED_PT, CTRL_ALU(5)

.p2pd_peer_bf16:
    S_LDG_E_128_STRONG_SYS R32, R38, 0, CTRL_WR_RD_WAIT(0, 2, 0, 6)
    S_IMAD_WIDE_U32_R   R38, R1, R45, R38, CTRL_WAIT(4, 1)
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
    S_BRA               .p2pd_peer_lp, PRED_P1, CTRL_ALU(5)
    S_BRA               .p2pd_peer_done, PRED_PT, CTRL_ALU(5)

.p2pd_add_local:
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
    S_BRA               .p2pd_peer_lp, PRED_P1, CTRL_ALU(5)

.p2pd_peer_done:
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

    S_MOV_C0            R46, 0x180, CTRL_ALU(1)
    S_MOV_C0            R47, 0x184, CTRL_ALU(6)
    S_LOP3_R            R44, R46, R47, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R44, 0, CTRL_YLD(13)
    S_BRA               .p2pd_exit, PRED_P0, CTRL_ALU(5)

    S_MOV_C0            R36, 0x188, CTRL_ALU(1)
    S_MOV_C0            R37, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R11, 0x1a8, CTRL_ALU(1)
    S_MOV_I             R12, 0x3a000000, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R46, R0, 16, R46, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R36, R0, 16, R36, CTRL_ALU(6)
    S_LDG_E_128         R24, R46, 0,    CTRL_WR(3, 1)
    S_LDG_E_128         R28, R46, 4096, CTRL_WR(4, 2)

    S_FMUL_R            R13, R16, R16, CTRL_ALU(6)
    S_FMUL_R            R14, R17, R17, CTRL_ALU(6)
    S_FFMA_R            R13, R18, R18, R13, CTRL_ALU(6)
    S_FFMA_R            R14, R19, R19, R14, CTRL_ALU(6)
    S_FFMA_R            R13, R20, R20, R13, CTRL_ALU(6)
    S_FFMA_R            R14, R21, R21, R14, CTRL_ALU(6)
    S_FFMA_R            R13, R22, R22, R13, CTRL_ALU(6)
    S_FFMA_R            R14, R23, R23, R14, CTRL_ALU(6)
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
    S_FADD_R            R14, R34, R35, CTRL_ALU(6)
    S_LDS_128           R32, RZ, 16, CTRL_WR(2, 1)
    S_FADD_R            R13, R13, R14, CTRL_ALU(4)
    S_FADD_R            R14, R32, R33, CTRL_WAIT(4, 6)
    S_FADD_R            R15, R34, R35, CTRL_ALU(6)
    S_FADD_R            R14, R14, R15, CTRL_ALU(6)
    S_FADD_R            R13, R13, R14, CTRL_ALU(6)
    S_FFMA_R            R13, R13, R12, R11, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R13, R13, CTRL_WR(2, 4)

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
    S_FMUL_R            R23, R23, R31, CTRL_ALU(6)
    S_STG_E_128         R36, 0,    R16, CTRL_RD(0, 1)
    S_STG_E_128         R36, 4096, R20, CTRL_RD(1, 6)

    S_MOV_C0            R40, 0x190, CTRL_ALU(1)
    S_MOV_C0            R41, 0x194, CTRL_ALU(1)
    S_MOV_C0            R42, 0x198, CTRL_ALU(1)
    S_MOV_C0            R43, 0x19c, CTRL_ALU(6)
    S_LOP3_R            R44, R40, R41, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R44, 0, CTRL_YLD(13)
    S_BRA               .p2pd_exit, PRED_P0, CTRL_ALU(5)

    S_SHF_R_U32_I       R44, R0, 3, CTRL_WAIT(3, 1)
    S_LOP3_I            R45, R0, 7, LOP3_AND, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R40, R0,  4, R40, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R42, R44, 8, R42, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P1, R45, 0, CTRL_YLD(13)
    RMS_QUANT4          16, 0
    RMS_QUANT4          20, 1024
    S_EXIT              PRED_PT, CTRL_ALU(5)

.p2pd_exit:
    S_NOP               CTRL_WAIT(3, 1)
    FINISH

; ----------------------------------------------------------------------------
; 10. k_allreduce_prefill_p2p_sm80
;     Push-Only Full BAR1 P2P Mesh Prefill AllReduce (FP32 or BF16 wire).
;     ZERO PCIe reads:
;       - tp == 2: Direct full-duplex push into peer's local HBM2e + local sum.
;       - tp >= 4: Owner-CTA (owner = cta_x & (tp-1)) Push-Only Reduce-Scatter
;                  followed by Owner Push-Only AllGather into peers' local HBM2e.
;     grid = (N_CTA, 1, 1) [N_CTA <= 64], block = 256, regs = 64 (max_reg=R61), shmem = 0x400
;     c0[0x160] u64 src_va
;     c0[0x168] u64 dst_va
;     c0[0x170] u64 p2p_base        (contiguous tp * AR_P2P_STRIDE BAR1 mesh)
;     c0[0x178] u64 ar_seq_va       ([1 + cta_x] per CTA)
;     c0[0x180] u32 dim             (multiple of 2048)
;     c0[0x184] u32 q_toks
;     c0[0x188] u32 r_toks
;     c0[0x18c] u32 chunk_floats    (multiple of 2048)
;     c0[0x190] u32 cta_up_stride   (tp * chunk_wire_bytes)
;     c0[0x194] u32 cta_fin_stride  (chunk_wire_bytes)
;     c0[0x198] u32 rank
;     c0[0x19c] u32 tp              (2, 4, or 8)
;     c0[0x1a0] u32 add_res         (0 or 1)
;     c0[0x1a4] u32 ar_bf16         (0 = FP32, 1 = BF16)
; ----------------------------------------------------------------------------
KERNEL k_allreduce_prefill_p2p_sm80
    S_S2R               R0,  SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R44, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R2,  0x160, CTRL_ALU(1)         ; src_va
    S_MOV_C0            R3,  0x164, CTRL_ALU(1)
    S_MOV_C0            R4,  0x168, CTRL_ALU(1)         ; dst_va
    S_MOV_C0            R5,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R6,  0x170, CTRL_ALU(1)         ; p2p_base
    S_MOV_C0            R7,  0x174, CTRL_ALU(1)
    S_MOV_C0            R8,  0x178, CTRL_ALU(1)         ; ar_seq_va
    S_MOV_C0            R9,  0x17c, CTRL_ALU(1)
    S_MOV_C0            R22, 0x180, CTRL_ALU(1)         ; dim
    S_MOV_C0            R18, 0x184, CTRL_ALU(1)         ; q_toks
    S_MOV_C0            R19, 0x188, CTRL_ALU(1)         ; r_toks
    S_MOV_C0            R41, 0x18c, CTRL_ALU(1)         ; chunk_floats
    S_MOV_C0            R45, 0x190, CTRL_ALU(1)         ; cta_up_stride
    S_MOV_C0            R47, 0x194, CTRL_ALU(1)         ; cta_fin_stride
    S_MOV_C0            R42, 0x198, CTRL_ALU(1)         ; rank
    S_MOV_C0            R43, 0x19c, CTRL_ALU(1)         ; tp
    S_MOV_C0            R23, 0x1a0, CTRL_ALU(1)         ; add_res
    S_MOV_C0            R50, 0x1a4, CTRL_ALU(1)         ; ar_bf16
    S_MOV_I             R1,  1,     CTRL_ALU(6)

    S_ISETP_U32_I       CMP_NE, P5, R23, 0, CTRL_WAIT_YLD(3, 13) ; P5 = add_res
    S_ISETP_U32_I       CMP_NE, P4, R50, 0, CTRL_YLD(13)         ; P4 = ar_bf16
    S_ISETP_U32_I       CMP_EQ, P3, R43, 2, CTRL_YLD(13)         ; P3 = (tp == 2)

    ; Partition tokens across N_CTA CTAs
    S_ISETP_U32_R       CMP_LT, P0, R44, R19, CTRL_YLD(13)
    S_SEL_R             R23, R44, R19, P0, CTRL_ALU(6)
    S_IMAD_R            R23, R44, R18, R23, CTRL_ALU(6)
    S_IADD3_I           R18, R18, 1, RZ, CTRL_ALU(6), PRED_P0
    S_IMAD_R            R23, R23, R22, RZ, CTRL_ALU(6)
    S_IMAD_R            R40, R18, R22, RZ, CTRL_ALU(6)  ; my_total_floats
    S_IMAD_WIDE_U32_I   R2,  R23, 4, R2, CTRL_ALU(6)    ; CTA src_va
    S_IMAD_WIDE_U32_I   R4,  R23, 4, R4, CTRL_ALU(6)    ; CTA dst_va

    ; Per-CTA seq at ar_seq_va + (1 + cta_x) * 4
    S_IADD3_I           R23, R44, 1, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8,  R23, 4, R8, CTRL_ALU(6)
    S_LDG_E             R10, R8,  0, CTRL_WR(0, 1)      ; seq (bar 0)

    S_SHL_I             R46, R0,  4, CTRL_ALU(1)        ; tid16 = tid * 16
    S_MOV_I             R51, AR_P2P_STRIDE, CTRL_ALU(6)
    ; my_mb = p2p_base + rank * AR_P2P_STRIDE -> R52:R53
    S_IMAD_WIDE_U32_R   R52, R42, R51, R6, CTRL_ALU(1)
    ; flag_off_cta = AR_PREFILL_FLAGS_OFF + cta_x * 1024 -> R54
    S_SHL_I             R23, R44, 10, CTRL_ALU(6)
    S_IADD3_I           R54, R23, AR_PREFILL_FLAGS_OFF, RZ, CTRL_ALU(1)
    ; owner = cta_x & (tp - 1) -> R55; owned_idx = cta_x >> (tp==8 ? 3 : 2) -> R56
    S_IADD3_I           R23, R43, -1, RZ, CTRL_ALU(6)
    S_LOP3_R            R55, R44, R23, LOP3_AND, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P6, R43, 8, CTRL_YLD(13)
    S_SHF_R_U32_I       R56, R44, 2, CTRL_ALU(6)
    S_SHF_R_U32_I       R56, R44, 3, CTRL_ALU(6), PRED_P6
    ; owner_mb (or peer_mb for tp==2) -> R58:R59
    S_LOP3_I            R23, R42, 1, LOP3_XOR, CTRL_ALU(6) ; peer = rank ^ 1
    S_SEL_R             R23, R23, R55, P3, CTRL_ALU(6)     ; tp==2 ? peer : owner
    S_IMAD_WIDE_U32_R   R58, R23, R51, R6, CTRL_ALU(6)     ; target_mb
    ; R60 = wire_step (4096 if BF16 else 8192)
    S_MOV_I             R60, 8192, CTRL_ALU(6)
    S_MOV_I             R60, 4096, CTRL_ALU(6), PRED_P4
    S_MOV_I             R11, 0,    CTRL_WAIT(1, 6)         ; off = 0 (wait seq bar 0)

.p2pp_chunk:
    S_ISUB_R            R23, R40, R11, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GT, P0, R23, R41, CTRL_YLD(13)
    S_SEL_R             R12, R41, R23, P0, CTRL_ALU(6)     ; cnt (multiple of 2048)
    ; wire_stride = cnt * (BF16 ? 2 : 4) -> R13
    S_SHL_I             R13, R12, 2, CTRL_ALU(6)
    S_SHL_I             R13, R12, 1, CTRL_ALU(6), PRED_P4

    ; seq += 1; slot_off -> R57
    S_IADD3_I           R10, R10, 1, RZ, CTRL_ALU(6)
    S_LOP3_I            R23, R10, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R23, 0, CTRL_YLD(13)
    S_MOV_I             R57, AR_P2P_SLOT0_OFF, CTRL_ALU(6)
    S_MOV_I             R57, AR_P2P_SLOT1_OFF, CTRL_ALU(6), PRED_P0

    S_BRA               .p2pp_tp4_entry, PRED_NP3, CTRL_ALU(5)

    ; ==================== TP == 2: Direct Full-Duplex Push-Only ====================
    S_IMAD_R            R23, R44, R47, R57, CTRL_ALU(6)    ; slot_off + cta_x*cta_fin_stride
    S_IMAD_WIDE_U32_R   R16, R1,  R23, R58, CTRL_ALU(1)    ; peer_slot_base
    S_IMAD_WIDE_U32_R   R14, R1,  R23, R52, CTRL_ALU(6)    ; my_slot_base
    S_IMAD_WIDE_U32_I   R20, R11, 4,   R2,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R20, R1,  R46, R20, CTRL_ALU(1)    ; src_ptr
    S_IMAD_WIDE_U32_R   R16, R1,  R46, R16, CTRL_ALU(1)    ; peer_dst_ptr
    S_MOV_R             R18, R12, CTRL_ALU(6)
.p2pp2_up:
    S_LDG_E_128         R24, R20, 0,    CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E_128         R28, R20, 4096, CTRL_WR_RD_WAIT(1, 4, 0, 1)
    S_IADD3_I           R18, R18, -2048, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R18, 0, CTRL_YLD(13)
    S_IMAD_WIDE_U32_I   R20, R1, 8192, R20, CTRL_WAIT(16, 1)
    S_BRA               .p2pp2_up_bf16, PRED_P4, CTRL_ALU(5)
    S_STG_E_128_STRONG_SYS R16, 0,    R24, CTRL_RD_WAIT(2, 1, 2)
    S_STG_E_128_STRONG_SYS R16, 4096, R28, CTRL_RD_WAIT(3, 2, 6)
    S_NOP               CTRL_WAIT(12, 1)
    S_IMAD_WIDE_U32_R   R16, R1, R60, R16, CTRL_ALU(6)
    S_BRA               .p2pp2_up, PRED_P0, CTRL_ALU(5)
    S_BRA               .p2pp2_sync, PRED_PT, CTRL_ALU(5)
.p2pp2_up_bf16:
    S_NOP               CTRL_WAIT(3, 1)
    S_IADD3_I           R24, R24, 0x7fff, RZ, CTRL_ALU(1)
    S_IADD3_I           R25, R25, 0x7fff, RZ, CTRL_ALU(1)
    S_IADD3_I           R26, R26, 0x7fff, RZ, CTRL_ALU(1)
    S_IADD3_I           R27, R27, 0x7fff, RZ, CTRL_ALU(1)
    S_IADD3_I           R28, R28, 0x7fff, RZ, CTRL_ALU(1)
    S_IADD3_I           R29, R29, 0x7fff, RZ, CTRL_ALU(1)
    S_IADD3_I           R30, R30, 0x7fff, RZ, CTRL_ALU(1)
    S_IADD3_I           R31, R31, 0x7fff, RZ, CTRL_ALU(6)
    S_PRMT_I            R32, R24, 0x7632, R25, CTRL_ALU(1)
    S_PRMT_I            R33, R26, 0x7632, R27, CTRL_ALU(1)
    S_PRMT_I            R34, R28, 0x7632, R29, CTRL_ALU(1)
    S_PRMT_I            R35, R30, 0x7632, R31, CTRL_ALU(6)
    S_STG_E_128_STRONG_SYS R16, 0, R32, CTRL_RD(2, 6)
    S_NOP               CTRL_WAIT(4, 1)
    S_IMAD_WIDE_U32_R   R16, R1, R60, R16, CTRL_ALU(6)
    S_BRA               .p2pp2_up, PRED_P0, CTRL_ALU(5)

.p2pp2_sync:
    S_MEMBAR_ALL_SYS    CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_BRA               .p2pp2_sdon, PRED_P0, CTRL_ALU(5)
    ; Push flag to peer_mb + flag_off_cta + rank*64
    S_IMAD_WIDE_U32_R   R16, R1,  R54, R58, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R16, R42, 64,  R16, CTRL_ALU(6)
    S_STG_E_STRONG_SYS  R16, 0, R10, CTRL_RD(1, 6)
    ; Poll LOCAL flag at my_mb + flag_off_cta + (rank^1)*64
    S_LOP3_I            R23, R42, 1, LOP3_XOR, CTRL_WAIT(2, 6)
    S_IMAD_WIDE_U32_R   R20, R1,  R54, R52, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R20, R23, 64,  R20, CTRL_ALU(6)
.p2pp2_poll:
    S_LDG_E_STRONG_SYS  R23, R20, 0, CTRL_WR(2, 4)
    S_ISETP_U32_R       CMP_LT, P1, R23, R10, CTRL_WAIT_YLD(4, 13)
    S_BRA               .p2pp2_poll, PRED_P1, CTRL_ALU(5)
.p2pp2_sdon:
    S_WARPSYNC_ALL      CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)

    ; Sum local src + LOCAL HBM2e peer receive buffer (my_slot_base)
    S_IMAD_WIDE_U32_I   R20, R11, 4,   R2,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R20, R1,  R46, R20, CTRL_ALU(1)    ; src_ptr
    S_IMAD_WIDE_U32_I   R48, R11, 4,   R4,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R48, R1,  R46, R48, CTRL_ALU(1)    ; dst_ptr
    S_IMAD_WIDE_U32_R   R16, R1,  R46, R14, CTRL_ALU(1)    ; my_rx_ptr
    S_MOV_R             R18, R12, CTRL_ALU(6)
.p2pp2_red:
    S_LDG_E_128         R24, R20, 0,    CTRL_WR_RD_WAIT(0, 4, 0, 6)
    S_LDG_E_128         R28, R20, 4096, CTRL_WR_RD_WAIT(1, 4, 0, 6)
    S_BRA               .p2pp2_red_bf16, PRED_P4, CTRL_ALU(5)
    S_LDG_E_128_STRONG_SYS R32, R16, 0,    CTRL_WR_RD_WAIT(2, 5, 0, 6)
    S_LDG_E_128_STRONG_SYS R36, R16, 4096, CTRL_WR_RD_WAIT(3, 5, 0, 1)
    S_FADD_R            R24, R24, R32, CTRL_WAIT(5, 1)
    S_FADD_R            R25, R25, R33, CTRL_ALU(1)
    S_FADD_R            R26, R26, R34, CTRL_ALU(1)
    S_FADD_R            R27, R27, R35, CTRL_ALU(1)
    S_FADD_R            R28, R28, R36, CTRL_WAIT(10, 1)
    S_FADD_R            R29, R29, R37, CTRL_ALU(1)
    S_FADD_R            R30, R30, R38, CTRL_ALU(1)
    S_FADD_R            R31, R31, R39, CTRL_ALU(6)
    S_BRA               .p2pp2_res, PRED_PT, CTRL_ALU(5)
.p2pp2_red_bf16:
    S_LDG_E_128_STRONG_SYS R32, R16, 0, CTRL_WR_RD_WAIT(2, 5, 0, 1)
    ; Round local src to BF16 too so both ranks match bit-for-bit
    S_IADD3_I           R24, R24, 0x7fff, RZ, CTRL_WAIT(1, 1)
    S_IADD3_I           R25, R25, 0x7fff, RZ, CTRL_ALU(1)
    S_IADD3_I           R26, R26, 0x7fff, RZ, CTRL_ALU(1)
    S_IADD3_I           R27, R27, 0x7fff, RZ, CTRL_ALU(1)
    S_IADD3_I           R28, R28, 0x7fff, RZ, CTRL_WAIT(2, 1)
    S_IADD3_I           R29, R29, 0x7fff, RZ, CTRL_ALU(1)
    S_IADD3_I           R30, R30, 0x7fff, RZ, CTRL_ALU(1)
    S_IADD3_I           R31, R31, 0x7fff, RZ, CTRL_ALU(6)
    S_LOP3_I            R24, R24, 0xffff0000, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R25, R25, 0xffff0000, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R26, R26, 0xffff0000, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R27, R27, 0xffff0000, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R28, R28, 0xffff0000, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R29, R29, 0xffff0000, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R30, R30, 0xffff0000, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R31, R31, 0xffff0000, LOP3_AND, CTRL_ALU(6)
    ; Unpack R32..R35 -> R32..R39 in-place (reverse order)
    S_PRMT_I            R39, R35, 0x3244, RZ, CTRL_WAIT(4, 1)
    S_PRMT_I            R38, R35, 0x1044, RZ, CTRL_ALU(1)
    S_PRMT_I            R37, R34, 0x3244, RZ, CTRL_ALU(1)
    S_PRMT_I            R36, R34, 0x1044, RZ, CTRL_ALU(1)
    S_PRMT_I            R35, R33, 0x3244, RZ, CTRL_ALU(1)
    S_PRMT_I            R34, R33, 0x1044, RZ, CTRL_ALU(1)
    S_PRMT_I            R33, R32, 0x3244, RZ, CTRL_ALU(1)
    S_PRMT_I            R32, R32, 0x1044, RZ, CTRL_ALU(6)
    S_FADD_R            R24, R24, R32, CTRL_ALU(1)
    S_FADD_R            R25, R25, R33, CTRL_ALU(1)
    S_FADD_R            R26, R26, R34, CTRL_ALU(1)
    S_FADD_R            R27, R27, R35, CTRL_ALU(1)
    S_FADD_R            R28, R28, R36, CTRL_ALU(1)
    S_FADD_R            R29, R29, R37, CTRL_ALU(1)
    S_FADD_R            R30, R30, R38, CTRL_ALU(1)
    S_FADD_R            R31, R31, R39, CTRL_ALU(6)
.p2pp2_res:
    S_BRA               .p2pp2_st, PRED_NP5, CTRL_ALU(5)
    S_LDG_E_128         R32, R48, 0,    CTRL_WR(0, 1)
    S_LDG_E_128         R36, R48, 4096, CTRL_WR(1, 4)
    S_FADD_R            R24, R24, R32, CTRL_WAIT(1, 1)
    S_FADD_R            R25, R25, R33, CTRL_ALU(1)
    S_FADD_R            R26, R26, R34, CTRL_ALU(1)
    S_FADD_R            R27, R27, R35, CTRL_ALU(1)
    S_FADD_R            R28, R28, R36, CTRL_WAIT(2, 1)
    S_FADD_R            R29, R29, R37, CTRL_ALU(1)
    S_FADD_R            R30, R30, R38, CTRL_ALU(1)
    S_FADD_R            R31, R31, R39, CTRL_ALU(6)
.p2pp2_st:
    S_STG_E_128         R48, 0,    R24, CTRL_RD(2, 1)
    S_STG_E_128         R48, 4096, R28, CTRL_RD(3, 6)
    S_IADD3_I           R18, R18, -2048, RZ, CTRL_WAIT(60, 6) ; wait bars 2,3,4,5
    S_ISETP_U32_I       CMP_NE, P0, R18, 0, CTRL_YLD(13)
    S_IMAD_WIDE_U32_I   R20, R1, 8192, R20, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R48, R1, 8192, R48, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R16, R1, R60,  R16, CTRL_ALU(6)
    S_BRA               .p2pp2_red, PRED_P0, CTRL_ALU(5)
    S_BRA               .p2pp_chunk_done, PRED_PT, CTRL_ALU(5)

    ; ==================== TP >= 4: Push-Only Owner-CTA RS + AG ====================
.p2pp_tp4_entry:
    S_ISETP_U32_R       CMP_EQ, P2, R42, R55, CTRL_YLD(13) ; P2 = (rank == owner)
    S_BRA               .p2pp4_owner, PRED_P2, CTRL_ALU(5)

    ; --- Non-Owner: Push src -> owner_mb.slot_up[owned_idx][rank], then wait LOCAL flag_fin ---
    S_IMAD_R            R23, R56, R45, R57, CTRL_ALU(6)    ; slot_off + owned_idx*cta_up_stride
    S_IMAD_R            R23, R42, R13, R23, CTRL_ALU(6)    ; + rank * wire_stride
    S_IMAD_WIDE_U32_R   R16, R1,  R23, R58, CTRL_ALU(6)    ; owner_up_base
    S_IMAD_WIDE_U32_R   R16, R1,  R46, R16, CTRL_ALU(1)    ; owner_up_ptr
    S_IMAD_WIDE_U32_I   R20, R11, 4,   R2,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R20, R1,  R46, R20, CTRL_ALU(1)    ; src_ptr
    S_MOV_R             R18, R12, CTRL_ALU(6)
.p2pp4_no_up:
    S_LDG_E_128         R24, R20, 0,    CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E_128         R28, R20, 4096, CTRL_WR_RD_WAIT(1, 4, 0, 1)
    S_IADD3_I           R18, R18, -2048, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R18, 0, CTRL_YLD(13)
    S_IMAD_WIDE_U32_I   R20, R1, 8192, R20, CTRL_WAIT(16, 1)
    S_BRA               .p2pp4_no_up_bf16, PRED_P4, CTRL_ALU(5)
    S_STG_E_128_STRONG_SYS R16, 0,    R24, CTRL_RD_WAIT(2, 1, 2)
    S_STG_E_128_STRONG_SYS R16, 4096, R28, CTRL_RD_WAIT(3, 2, 6)
    S_NOP               CTRL_WAIT(12, 1)
    S_IMAD_WIDE_U32_R   R16, R1, R60, R16, CTRL_ALU(6)
    S_BRA               .p2pp4_no_up, PRED_P0, CTRL_ALU(5)
    S_BRA               .p2pp4_no_sync, PRED_PT, CTRL_ALU(5)
.p2pp4_no_up_bf16:
    S_NOP               CTRL_WAIT(3, 1)
    S_IADD3_I           R24, R24, 0x7fff, RZ, CTRL_ALU(1)
    S_IADD3_I           R25, R25, 0x7fff, RZ, CTRL_ALU(1)
    S_IADD3_I           R26, R26, 0x7fff, RZ, CTRL_ALU(1)
    S_IADD3_I           R27, R27, 0x7fff, RZ, CTRL_ALU(1)
    S_IADD3_I           R28, R28, 0x7fff, RZ, CTRL_ALU(1)
    S_IADD3_I           R29, R29, 0x7fff, RZ, CTRL_ALU(1)
    S_IADD3_I           R30, R30, 0x7fff, RZ, CTRL_ALU(1)
    S_IADD3_I           R31, R31, 0x7fff, RZ, CTRL_ALU(6)
    S_PRMT_I            R32, R24, 0x7632, R25, CTRL_ALU(1)
    S_PRMT_I            R33, R26, 0x7632, R27, CTRL_ALU(1)
    S_PRMT_I            R34, R28, 0x7632, R29, CTRL_ALU(1)
    S_PRMT_I            R35, R30, 0x7632, R31, CTRL_ALU(6)
    S_STG_E_128_STRONG_SYS R16, 0, R32, CTRL_RD(2, 6)
    S_NOP               CTRL_WAIT(4, 1)
    S_IMAD_WIDE_U32_R   R16, R1, R60, R16, CTRL_ALU(6)
    S_BRA               .p2pp4_no_up, PRED_P0, CTRL_ALU(5)

.p2pp4_no_sync:
    S_MEMBAR_ALL_SYS    CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_BRA               .p2pp4_no_sdon, PRED_P0, CTRL_ALU(5)
    ; Push flag_up to owner_mb + flag_off_cta + rank*64
    S_IMAD_WIDE_U32_R   R16, R1,  R54, R58, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R16, R42, 64,  R16, CTRL_ALU(6)
    S_STG_E_STRONG_SYS  R16, 0, R10, CTRL_RD(1, 6)
    ; Poll LOCAL flag_fin at my_mb + flag_off_cta + 9*64
    S_IMAD_WIDE_U32_R   R20, R1, R54, R52, CTRL_WAIT(2, 6)
    S_IMAD_WIDE_U32_I   R20, R1, 576, R20, CTRL_ALU(6)     ; 9 * 64 = 576
.p2pp4_no_poll:
    S_LDG_E_STRONG_SYS  R23, R20, 0, CTRL_WR(2, 4)
    S_ISETP_U32_R       CMP_LT, P1, R23, R10, CTRL_WAIT_YLD(4, 13)
    S_BRA               .p2pp4_no_poll, PRED_P1, CTRL_ALU(5)
.p2pp4_no_sdon:
    S_WARPSYNC_ALL      CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)

    ; Non-Owner: read final reduced slice from LOCAL my_mb + slot_off + AR_P2P_FIN_OFF + cta_x*cta_fin_stride
    S_IADD3_I           R23, R57, AR_P2P_FIN_OFF, RZ, CTRL_ALU(6)
    S_IMAD_R            R23, R44, R47, R23, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R16, R1,  R23, R52, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R16, R1,  R46, R16, CTRL_ALU(1)    ; my_fin_ptr
    S_IMAD_WIDE_U32_I   R48, R11, 4,   R4,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R48, R1,  R46, R48, CTRL_ALU(1)    ; dst_ptr
    S_MOV_R             R18, R12, CTRL_ALU(6)
.p2pp4_no_fin:
    S_BRA               .p2pp4_no_fin_bf16, PRED_P4, CTRL_ALU(5)
    S_LDG_E_128_STRONG_SYS R24, R16, 0,    CTRL_WR_RD_WAIT(0, 4, 0, 6)
    S_LDG_E_128_STRONG_SYS R28, R16, 4096, CTRL_WR_RD_WAIT(1, 4, 0, 6)
    S_NOP               CTRL_WAIT(3, 1)
    S_BRA               .p2pp4_no_res, PRED_PT, CTRL_ALU(5)
.p2pp4_no_fin_bf16:
    S_LDG_E_128_STRONG_SYS R24, R16, 0, CTRL_WR_RD_WAIT(0, 4, 0, 6)
    S_PRMT_I            R31, R27, 0x3244, RZ, CTRL_WAIT(1, 1)
    S_PRMT_I            R30, R27, 0x1044, RZ, CTRL_ALU(1)
    S_PRMT_I            R29, R26, 0x3244, RZ, CTRL_ALU(1)
    S_PRMT_I            R28, R26, 0x1044, RZ, CTRL_ALU(1)
    S_PRMT_I            R27, R25, 0x3244, RZ, CTRL_ALU(1)
    S_PRMT_I            R26, R25, 0x1044, RZ, CTRL_ALU(1)
    S_PRMT_I            R25, R24, 0x3244, RZ, CTRL_ALU(1)
    S_PRMT_I            R24, R24, 0x1044, RZ, CTRL_ALU(6)
.p2pp4_no_res:
    S_BRA               .p2pp4_no_st, PRED_NP5, CTRL_ALU(5)
    S_LDG_E_128         R32, R48, 0,    CTRL_WR(2, 1)
    S_LDG_E_128         R36, R48, 4096, CTRL_WR(3, 4)
    S_FADD_R            R24, R24, R32, CTRL_WAIT(4, 1)
    S_FADD_R            R25, R25, R33, CTRL_ALU(1)
    S_FADD_R            R26, R26, R34, CTRL_ALU(1)
    S_FADD_R            R27, R27, R35, CTRL_ALU(1)
    S_FADD_R            R28, R28, R36, CTRL_WAIT(8, 1)
    S_FADD_R            R29, R29, R37, CTRL_ALU(1)
    S_FADD_R            R30, R30, R38, CTRL_ALU(1)
    S_FADD_R            R31, R31, R39, CTRL_ALU(6)
.p2pp4_no_st:
    S_STG_E_128         R48, 0,    R24, CTRL_RD(2, 1)
    S_STG_E_128         R48, 4096, R28, CTRL_RD(3, 6)
    S_IADD3_I           R18, R18, -2048, RZ, CTRL_WAIT(28, 6) ; wait bars 2,3,4
    S_ISETP_U32_I       CMP_NE, P0, R18, 0, CTRL_YLD(13)
    S_IMAD_WIDE_U32_I   R48, R1, 8192, R48, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R16, R1, R60,  R16, CTRL_ALU(6)
    S_BRA               .p2pp4_no_fin, PRED_P0, CTRL_ALU(5)
    S_BRA               .p2pp_chunk_done, PRED_PT, CTRL_ALU(5)

    ; --- Owner: Poll LOCAL flag_up[p!=rank], reduce 100% LOCAL HBM2e, push fin to all peers ---
.p2pp4_owner:
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_BRA               .p2pp4_ow_sdon, PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_R   R20, R1, R54, R52, CTRL_ALU(6)     ; my_mb + flag_off_cta
    S_MOV_I             R22, 0, CTRL_ALU(6)                ; p = 0
.p2pp4_ow_poll:
    S_ISETP_U32_R       CMP_EQ, P2, R22, R42, CTRL_YLD(13)
    S_BRA               .p2pp4_ow_pnext, PRED_P2, CTRL_ALU(5)
.p2pp4_ow_pspin:
    S_LDG_E_STRONG_SYS  R23, R20, 0, CTRL_WR(2, 4)
    S_ISETP_U32_R       CMP_LT, P1, R23, R10, CTRL_WAIT_YLD(4, 13)
    S_BRA               .p2pp4_ow_pspin, PRED_P1, CTRL_ALU(5)
.p2pp4_ow_pnext:
    S_IMAD_WIDE_U32_I   R20, R1, 64, R20, CTRL_ALU(1)
    S_IADD3_I           R22, R22, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R22, R43, CTRL_YLD(13)
    S_BRA               .p2pp4_ow_poll, PRED_P1, CTRL_ALU(5)
.p2pp4_ow_sdon:
    S_WARPSYNC_ALL      CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)

    ; my_up_base = my_mb + slot_off + owned_idx*cta_up_stride -> R14:R15
    S_IMAD_R            R23, R56, R45, R57, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R14, R1,  R23, R52, CTRL_ALU(1)
    ; fin_off = slot_off + AR_P2P_FIN_OFF + cta_x*cta_fin_stride -> R61
    S_IADD3_I           R23, R57, AR_P2P_FIN_OFF, RZ, CTRL_ALU(6)
    S_IMAD_R            R61, R44, R47, R23, CTRL_ALU(6)

    S_MOV_I             R18, 0, CTRL_ALU(6)                ; idx = 0 (floats)
.p2pp4_ow_red:
    S_IADD3_R           R19, R11, R18, RZ, CTRL_ALU(6)     ; g_idx = off + idx
    S_MOV_I             R24, 0, CTRL_ALU(1)
    S_MOV_I             R25, 0, CTRL_ALU(1)
    S_MOV_I             R26, 0, CTRL_ALU(1)
    S_MOV_I             R27, 0, CTRL_ALU(1)
    S_MOV_I             R28, 0, CTRL_ALU(1)
    S_MOV_I             R29, 0, CTRL_ALU(1)
    S_MOV_I             R30, 0, CTRL_ALU(1)
    S_MOV_I             R31, 0, CTRL_ALU(1)
    S_MOV_I             R22, 0, CTRL_ALU(6)                ; p = 0
    S_IMAD_WIDE_U32_I   R20, R19, 4,   R2,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R20, R1,  R46, R20, CTRL_ALU(1)    ; local_src_ptr
    ; wire_idx_bytes = idx * (BF16 ? 2 : 4)
    S_SHL_I             R23, R18, 2, CTRL_ALU(6)
    S_SHL_I             R23, R18, 1, CTRL_ALU(6), PRED_P4
    S_IMAD_WIDE_U32_R   R16, R1,  R23, R14, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R16, R1,  R46, R16, CTRL_ALU(6)    ; local_peer_rx_ptr (p=0)

.p2pp4_ow_plp:
    S_ISETP_U32_R       CMP_EQ, P2, R22, R42, CTRL_YLD(13)
    S_BRA               .p2pp4_ow_loc, PRED_P2, CTRL_ALU(5)
    S_BRA               .p2pp4_ow_pbf16, PRED_P4, CTRL_ALU(5)
    S_LDG_E_128_STRONG_SYS R32, R16, 0,    CTRL_WR_RD_WAIT(0, 2, 0, 6)
    S_LDG_E_128_STRONG_SYS R36, R16, 4096, CTRL_WR_RD_WAIT(1, 2, 0, 6)
    S_BRA               .p2pp4_ow_padd, PRED_PT, CTRL_ALU(5)
.p2pp4_ow_pbf16:
    S_LDG_E_128_STRONG_SYS R32, R16, 0, CTRL_WR_RD_WAIT(0, 2, 0, 6)
    S_IMAD_WIDE_U32_R   R16, R1, R13, R16, CTRL_WAIT(4, 1)
    S_IADD3_I           R22, R22, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R22, R43, CTRL_YLD(13)
    S_PRMT_I            R39, R35, 0x3244, RZ, CTRL_WAIT(1, 1)
    S_PRMT_I            R38, R35, 0x1044, RZ, CTRL_ALU(1)
    S_PRMT_I            R37, R34, 0x3244, RZ, CTRL_ALU(1)
    S_PRMT_I            R36, R34, 0x1044, RZ, CTRL_ALU(1)
    S_PRMT_I            R35, R33, 0x3244, RZ, CTRL_ALU(1)
    S_PRMT_I            R34, R33, 0x1044, RZ, CTRL_ALU(1)
    S_PRMT_I            R33, R32, 0x3244, RZ, CTRL_ALU(1)
    S_PRMT_I            R32, R32, 0x1044, RZ, CTRL_ALU(6)
    S_FADD_R            R24, R24, R32, CTRL_ALU(1)
    S_FADD_R            R25, R25, R33, CTRL_ALU(1)
    S_FADD_R            R26, R26, R34, CTRL_ALU(1)
    S_FADD_R            R27, R27, R35, CTRL_ALU(1)
    S_FADD_R            R28, R28, R36, CTRL_ALU(1)
    S_FADD_R            R29, R29, R37, CTRL_ALU(1)
    S_FADD_R            R30, R30, R38, CTRL_ALU(1)
    S_FADD_R            R31, R31, R39, CTRL_ALU(6)
    S_BRA               .p2pp4_ow_plp, PRED_P1, CTRL_ALU(5)
    S_BRA               .p2pp4_ow_pushfin, PRED_PT, CTRL_ALU(5)
.p2pp4_ow_loc:
    S_LDG_E_128         R32, R20, 0,    CTRL_WR(0, 1)
    S_LDG_E_128         R36, R20, 4096, CTRL_WR(1, 1)
.p2pp4_ow_padd:
    S_IMAD_WIDE_U32_R   R16, R1, R13, R16, CTRL_WAIT(4, 1)
    S_IADD3_I           R22, R22, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R22, R43, CTRL_YLD(13)
    S_FADD_R            R24, R24, R32, CTRL_WAIT(1, 1)
    S_FADD_R            R25, R25, R33, CTRL_ALU(1)
    S_FADD_R            R26, R26, R34, CTRL_ALU(1)
    S_FADD_R            R27, R27, R35, CTRL_ALU(1)
    S_FADD_R            R28, R28, R36, CTRL_WAIT(2, 1)
    S_FADD_R            R29, R29, R37, CTRL_ALU(1)
    S_FADD_R            R30, R30, R38, CTRL_ALU(1)
    S_FADD_R            R31, R31, R39, CTRL_ALU(6)
    S_BRA               .p2pp4_ow_plp, PRED_P1, CTRL_ALU(5)

.p2pp4_ow_pushfin:
    ; If BF16: pack R24..R31 -> R32..R35 + unpack back to R24..R31
    S_BRA               .p2pp4_ow_pfin_go, PRED_NP4, CTRL_ALU(5)
    S_IADD3_I           R24, R24, 0x7fff, RZ, CTRL_ALU(1)
    S_IADD3_I           R25, R25, 0x7fff, RZ, CTRL_ALU(1)
    S_IADD3_I           R26, R26, 0x7fff, RZ, CTRL_ALU(1)
    S_IADD3_I           R27, R27, 0x7fff, RZ, CTRL_ALU(1)
    S_IADD3_I           R28, R28, 0x7fff, RZ, CTRL_ALU(1)
    S_IADD3_I           R29, R29, 0x7fff, RZ, CTRL_ALU(1)
    S_IADD3_I           R30, R30, 0x7fff, RZ, CTRL_ALU(1)
    S_IADD3_I           R31, R31, 0x7fff, RZ, CTRL_ALU(6)
    S_PRMT_I            R32, R24, 0x7632, R25, CTRL_ALU(1)
    S_PRMT_I            R33, R26, 0x7632, R27, CTRL_ALU(1)
    S_PRMT_I            R34, R28, 0x7632, R29, CTRL_ALU(1)
    S_PRMT_I            R35, R30, 0x7632, R31, CTRL_ALU(6)
    S_PRMT_I            R24, R32, 0x1044, RZ, CTRL_ALU(1)
    S_PRMT_I            R25, R32, 0x3244, RZ, CTRL_ALU(1)
    S_PRMT_I            R26, R33, 0x1044, RZ, CTRL_ALU(1)
    S_PRMT_I            R27, R33, 0x3244, RZ, CTRL_ALU(1)
    S_PRMT_I            R28, R34, 0x1044, RZ, CTRL_ALU(1)
    S_PRMT_I            R29, R34, 0x3244, RZ, CTRL_ALU(1)
    S_PRMT_I            R30, R35, 0x1044, RZ, CTRL_ALU(1)
    S_PRMT_I            R31, R35, 0x3244, RZ, CTRL_ALU(6)
.p2pp4_ow_pfin_go:
    ; Push final reduced 2048 floats to every peer p != rank's local HBM2e slot_fin
    S_SHL_I             R23, R18, 2, CTRL_ALU(6)
    S_SHL_I             R23, R18, 1, CTRL_ALU(6), PRED_P4
    S_IADD3_R           R23, R61, R23, RZ, CTRL_ALU(6)     ; fin_off + wire_idx_bytes
    S_IMAD_WIDE_U32_R   R16, R1,  R23, R6,  CTRL_ALU(6)    ; p2p_base + fin_off + wire_idx
    S_IMAD_WIDE_U32_R   R16, R1,  R46, R16, CTRL_ALU(1)    ; + tid16
    S_MOV_I             R22, 0, CTRL_ALU(6)
.p2pp4_ow_flp:
    S_ISETP_U32_R       CMP_EQ, P2, R22, R42, CTRL_YLD(13)
    S_BRA               .p2pp4_ow_fnxt, PRED_P2, CTRL_ALU(5)
    S_BRA               .p2pp4_ow_fbf16, PRED_P4, CTRL_ALU(5)
    S_STG_E_128_STRONG_SYS R16, 0,    R24, CTRL_RD(2, 1)
    S_STG_E_128_STRONG_SYS R16, 4096, R28, CTRL_RD(3, 6)
    S_NOP               CTRL_WAIT(12, 1)
    S_BRA               .p2pp4_ow_fnxt, PRED_PT, CTRL_ALU(5)
.p2pp4_ow_fbf16:
    S_STG_E_128_STRONG_SYS R16, 0, R32, CTRL_RD(2, 6)
    S_NOP               CTRL_WAIT(4, 1)
.p2pp4_ow_fnxt:
    S_IMAD_WIDE_U32_R   R16, R1, R51, R16, CTRL_ALU(1)     ; += AR_P2P_STRIDE
    S_IADD3_I           R22, R22, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R22, R43, CTRL_YLD(13)
    S_BRA               .p2pp4_ow_flp, PRED_P1, CTRL_ALU(5)

    ; Write owner's own HBM dst (+ optional residual)
    S_IMAD_WIDE_U32_I   R20, R19, 4,   R4,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R20, R1,  R46, R20, CTRL_ALU(6)
    S_BRA               .p2pp4_ow_dst, PRED_NP5, CTRL_ALU(5)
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
.p2pp4_ow_dst:
    S_STG_E_128         R20, 0,    R24, CTRL_RD(2, 1)
    S_STG_E_128         R20, 4096, R28, CTRL_RD(3, 6)
    S_IADD3_I           R18, R18, 2048, RZ, CTRL_WAIT(12, 6)
    S_ISETP_U32_R       CMP_LT, P0, R18, R12, CTRL_YLD(13)
    S_BRA               .p2pp4_ow_red, PRED_P0, CTRL_ALU(5)

    ; Owner: release fin writes + push flag_fin (line 9 = +576) to every peer p != rank
    S_MEMBAR_ALL_SYS    CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_BRA               .p2pp4_ow_fdon, PRED_P0, CTRL_ALU(5)
    S_IADD3_I           R23, R54, 576, RZ, CTRL_ALU(6)     ; flag_off_cta + 9*64
    S_IMAD_WIDE_U32_R   R16, R1, R23, R6, CTRL_ALU(6)
    S_MOV_I             R22, 0, CTRL_ALU(6)
.p2pp4_ow_fg_lp:
    S_ISETP_U32_R       CMP_EQ, P2, R22, R42, CTRL_YLD(13)
    S_BRA               .p2pp4_ow_fg_nx, PRED_P2, CTRL_ALU(5)
    S_STG_E_STRONG_SYS  R16, 0, R10, CTRL_RD(1, 6)
    S_NOP               CTRL_WAIT(2, 1)
.p2pp4_ow_fg_nx:
    S_IMAD_WIDE_U32_R   R16, R1, R51, R16, CTRL_ALU(1)
    S_IADD3_I           R22, R22, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R22, R43, CTRL_YLD(13)
    S_BRA               .p2pp4_ow_fg_lp, PRED_P1, CTRL_ALU(5)
.p2pp4_ow_fdon:
    S_WARPSYNC_ALL      CTRL_ALU(5)

.p2pp_chunk_done:
    S_BAR_SYNC          CTRL_ALU(6)
    S_IADD3_R           R11, R11, R12, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R11, R40, CTRL_YLD(13)
    S_BRA               .p2pp_chunk, PRED_P0, CTRL_ALU(5)

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_STG_E             R8, 0, R10, CTRL_ALU(6)
    FINISH

; ----------------------------------------------------------------------------
; 11. k_allreduce_prefill_hier_sm80
;     Dual-NUMA 64 MiB Coherent Sysmem Prefill AllReduce (FP32 or BF16 wire).
;       - tp == 2: Direct 2-way on ar_s0_va (1 chunk for pp512, FP32 or BF16).
;       - tp == 4: Single-socket Owner-CTA (owner = cta_x & 3) RS + AG on ar_s0_va.
;       - tp == 8: 2-Level Dual-NUMA Hierarchical Owner-CTA:
;                  * Socket 0 (ranks 0..3) reduces 100% locally in ar_s0_va (NUMA 0)
;                  * Socket 1 (ranks 4..7) reduces 100% locally in ar_s1_va (NUMA 1)
;                  * ONLY the 4 socket owners merge across xGMI (16x FP32 / 32x BF16
;                    less cross-NUMA traffic!), then broadcast 100% NUMA-locally!
;     grid = (N_CTA, 1, 1) [N_CTA <= 64], block = 256, regs = 64 (max_reg=R61), shmem = 0x400
;     c0[0x160] u64 src_va
;     c0[0x168] u64 dst_va
;     c0[0x170] u64 ar_s0_va        (64 MiB NUMA-0 coherent sysmem)
;     c0[0x178] u64 ar_s1_va        (64 MiB NUMA-1 coherent sysmem; == ar_s0_va if tp<8)
;     c0[0x180] u64 ar_seq_va       ([1 + cta_x] per CTA)
;     c0[0x188] u32 dim             (multiple of 2048)
;     c0[0x18c] u32 q_toks
;     c0[0x190] u32 r_toks
;     c0[0x194] u32 chunk_floats    (multiple of 2048)
;     c0[0x198] u32 cta_up_stride   (local_tp * chunk_wire_bytes)
;     c0[0x19c] u32 cta_fin_stride  (chunk_wire_bytes)
;     c0[0x1a0] u32 rank            (0..tp-1)
;     c0[0x1a4] u32 tp              (2, 4, or 8)
;     c0[0x1a8] u32 add_res         (0 or 1)
;     c0[0x1ac] u32 ar_bf16         (0 = FP32, 1 = BF16)
; ----------------------------------------------------------------------------
KERNEL k_allreduce_prefill_hier_sm80
    S_S2R               R0,  SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R44, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R2,  0x160, CTRL_ALU(1)         ; src_va
    S_MOV_C0            R3,  0x164, CTRL_ALU(1)
    S_MOV_C0            R4,  0x168, CTRL_ALU(1)         ; dst_va
    S_MOV_C0            R5,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R6,  0x170, CTRL_ALU(1)         ; ar_s0_va
    S_MOV_C0            R7,  0x174, CTRL_ALU(1)
    S_MOV_C0            R58, 0x178, CTRL_ALU(1)         ; ar_s1_va
    S_MOV_C0            R59, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x180, CTRL_ALU(1)         ; ar_seq_va
    S_MOV_C0            R9,  0x184, CTRL_ALU(1)
    S_MOV_C0            R22, 0x188, CTRL_ALU(1)         ; dim
    S_MOV_C0            R18, 0x18c, CTRL_ALU(1)         ; q_toks
    S_MOV_C0            R19, 0x190, CTRL_ALU(1)         ; r_toks
    S_MOV_C0            R41, 0x194, CTRL_ALU(1)         ; chunk_floats
    S_MOV_C0            R45, 0x198, CTRL_ALU(1)         ; cta_up_stride
    S_MOV_C0            R47, 0x19c, CTRL_ALU(1)         ; cta_fin_stride
    S_MOV_C0            R42, 0x1a0, CTRL_ALU(1)         ; rank
    S_MOV_C0            R43, 0x1a4, CTRL_ALU(1)         ; tp
    S_MOV_C0            R23, 0x1a8, CTRL_ALU(1)         ; add_res
    S_MOV_C0            R50, 0x1ac, CTRL_ALU(1)         ; ar_bf16
    S_MOV_I             R1,  1,     CTRL_ALU(6)

    S_ISETP_U32_I       CMP_NE, P5, R23, 0, CTRL_WAIT_YLD(3, 13) ; P5 = add_res
    S_ISETP_U32_I       CMP_NE, P4, R50, 0, CTRL_YLD(13)         ; P4 = ar_bf16
    S_ISETP_U32_I       CMP_EQ, P3, R43, 2, CTRL_YLD(13)         ; P3 = (tp == 2)
    S_ISETP_U32_I       CMP_EQ, P6, R43, 8, CTRL_YLD(13)         ; P6 = (tp == 8)

    ; Partition tokens across N_CTA CTAs
    S_ISETP_U32_R       CMP_LT, P0, R44, R19, CTRL_YLD(13)
    S_SEL_R             R23, R44, R19, P0, CTRL_ALU(6)
    S_IMAD_R            R23, R44, R18, R23, CTRL_ALU(6)
    S_IADD3_I           R18, R18, 1, RZ, CTRL_ALU(6), PRED_P0
    S_IMAD_R            R23, R23, R22, RZ, CTRL_ALU(6)
    S_IMAD_R            R40, R18, R22, RZ, CTRL_ALU(6)  ; my_total_floats
    S_IMAD_WIDE_U32_I   R2,  R23, 4, R2, CTRL_ALU(6)    ; CTA src_va
    S_IMAD_WIDE_U32_I   R4,  R23, 4, R4, CTRL_ALU(6)    ; CTA dst_va

    ; Per-CTA seq at ar_seq_va + (1 + cta_x) * 4
    S_IADD3_I           R23, R44, 1, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8,  R23, 4, R8, CTRL_ALU(6)
    S_LDG_E             R10, R8,  0, CTRL_WR(0, 1)

    S_SHL_I             R46, R0,  4, CTRL_ALU(1)        ; tid16
    ; Select my_ar (R52:R53) and rem_ar (R58:R59) based on sock = (rank >= 4)
    S_ISETP_U32_I       CMP_GE, P0, R42, 4, CTRL_YLD(13)
    S_SEL_R             R52, R58, R6, P0, CTRL_ALU(1)   ; my_ar lo
    S_SEL_R             R53, R59, R7, P0, CTRL_ALU(1)   ; my_ar hi
    S_SEL_R             R58, R6, R58, P0, CTRL_ALU(1)   ; rem_ar lo
    S_SEL_R             R59, R7, R59, P0, CTRL_ALU(6)   ; rem_ar hi

    ; lrank = rank & 3 -> R51; local_tp = (tp == 8) ? 4 : tp -> R56
    S_LOP3_I            R51, R42, 3, LOP3_AND, CTRL_ALU(1)
    S_MOV_I             R56, 4, CTRL_ALU(6)
    S_SEL_R             R56, R56, R43, P6, CTRL_ALU(1)
    ; local_owner = cta_x & 3 -> R55; flag_off_cta = AR_PREFILL_FLAGS_OFF + cta_x*1024 -> R54
    S_LOP3_I            R55, R44, 3, LOP3_AND, CTRL_ALU(1)
    S_SHL_I             R23, R44, 10, CTRL_ALU(6)
    S_IADD3_I           R54, R23, AR_PREFILL_FLAGS_OFF, RZ, CTRL_ALU(1)
    S_MOV_I             R60, 8192, CTRL_ALU(6)
    S_MOV_I             R60, 4096, CTRL_ALU(6), PRED_P4 ; wire_step
    S_MOV_I             R11, 0, CTRL_WAIT(1, 6)         ; off = 0 (wait seq bar 0)

.hier_chunk:
    S_ISUB_R            R23, R40, R11, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GT, P0, R23, R41, CTRL_YLD(13)
    S_SEL_R             R12, R41, R23, P0, CTRL_ALU(6)  ; cnt (multiple of 2048)
    S_SHL_I             R13, R12, 2, CTRL_ALU(6)
    S_SHL_I             R13, R12, 1, CTRL_ALU(6), PRED_P4 ; wire_stride

    S_IADD3_I           R10, R10, 1, RZ, CTRL_ALU(6)
    S_LOP3_I            R23, R10, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R23, 0, CTRL_YLD(13)
    S_MOV_I             R57, AR_SLOT0_OFF, CTRL_ALU(6)
    S_MOV_I             R57, AR_SLOT1_OFF, CTRL_ALU(6), PRED_P0

    ; Step 1 (ALL ranks, ALL tp): 100% NUMA-local upload to my_ar + slot_off + cta_x*cta_up_stride + lrank*wire_stride
    S_IMAD_R            R23, R44, R45, R57, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R14, R1,  R23, R52, CTRL_ALU(6) ; cta_up_base (in my_ar)
    S_IMAD_WIDE_U32_R   R16, R51, R13, R14, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R16, R1,  R46, R16, CTRL_ALU(1) ; my_up_ptr
    S_IMAD_WIDE_U32_I   R20, R11, 4,   R2,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R20, R1,  R46, R20, CTRL_ALU(1) ; src_ptr
    S_MOV_R             R18, R12, CTRL_ALU(6)
.hier_up:
    S_LDG_E_128         R24, R20, 0,    CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E_128         R28, R20, 4096, CTRL_WR_RD_WAIT(1, 4, 0, 1)
    S_IADD3_I           R18, R18, -2048, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R18, 0, CTRL_YLD(13)
    S_IMAD_WIDE_U32_I   R20, R1, 8192, R20, CTRL_WAIT(16, 1)
    S_BRA               .hier_up_bf16, PRED_P4, CTRL_ALU(5)
    S_STG_E_128_STRONG_SYS R16, 0,    R24, CTRL_RD_WAIT(2, 1, 2)
    S_STG_E_128_STRONG_SYS R16, 4096, R28, CTRL_RD_WAIT(3, 2, 6)
    S_NOP               CTRL_WAIT(12, 1)
    S_IMAD_WIDE_U32_R   R16, R1, R60, R16, CTRL_ALU(6)
    S_BRA               .hier_up, PRED_P0, CTRL_ALU(5)
    S_BRA               .hier_up_done, PRED_PT, CTRL_ALU(5)
.hier_up_bf16:
    S_NOP               CTRL_WAIT(3, 1)
    S_IADD3_I           R24, R24, 0x7fff, RZ, CTRL_ALU(1)
    S_IADD3_I           R25, R25, 0x7fff, RZ, CTRL_ALU(1)
    S_IADD3_I           R26, R26, 0x7fff, RZ, CTRL_ALU(1)
    S_IADD3_I           R27, R27, 0x7fff, RZ, CTRL_ALU(1)
    S_IADD3_I           R28, R28, 0x7fff, RZ, CTRL_ALU(1)
    S_IADD3_I           R29, R29, 0x7fff, RZ, CTRL_ALU(1)
    S_IADD3_I           R30, R30, 0x7fff, RZ, CTRL_ALU(1)
    S_IADD3_I           R31, R31, 0x7fff, RZ, CTRL_ALU(6)
    S_PRMT_I            R32, R24, 0x7632, R25, CTRL_ALU(1)
    S_PRMT_I            R33, R26, 0x7632, R27, CTRL_ALU(1)
    S_PRMT_I            R34, R28, 0x7632, R29, CTRL_ALU(1)
    S_PRMT_I            R35, R30, 0x7632, R31, CTRL_ALU(6)
    S_STG_E_128_STRONG_SYS R16, 0, R32, CTRL_RD(2, 6)
    S_NOP               CTRL_WAIT(4, 1)
    S_IMAD_WIDE_U32_R   R16, R1, R60, R16, CTRL_ALU(6)
    S_BRA               .hier_up, PRED_P0, CTRL_ALU(5)

.hier_up_done:
    S_MEMBAR_ALL_SYS    CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)

    ; Raise NUMA-local flag_up[lrank] = seq
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_BRA               .hier_fl_done, PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_R   R20, R1,  R54, R52, CTRL_ALU(6) ; my_ar + flag_off_cta
    S_IMAD_WIDE_U32_I   R16, R51, 64,  R20, CTRL_ALU(6)
    S_STG_E_STRONG_SYS  R16, 0, R10, CTRL_RD(1, 6)
    S_NOP               CTRL_WAIT(2, 1)
.hier_fl_done:
    S_WARPSYNC_ALL      CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)

    S_BRA               .hier_tp48, PRED_NP3, CTRL_ALU(5)

    ; ==================== TP == 2: Direct 2-way on my_ar ====================
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_BRA               .hier2_sdon, PRED_P0, CTRL_ALU(5)
    S_LOP3_I            R23, R51, 1, LOP3_XOR, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R20, R1,  R54, R52, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R20, R23, 64,  R20, CTRL_ALU(6)
.hier2_poll:
    S_LDG_E_STRONG_SYS  R23, R20, 0, CTRL_WR(2, 4)
    S_ISETP_U32_R       CMP_LT, P1, R23, R10, CTRL_WAIT_YLD(4, 13)
    S_BRA               .hier2_poll, PRED_P1, CTRL_ALU(5)
.hier2_sdon:
    S_WARPSYNC_ALL      CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)

    S_LOP3_I            R23, R51, 1, LOP3_XOR, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R16, R23, R13, R14, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R16, R1,  R46, R16, CTRL_ALU(1) ; peer_ptr
    S_IMAD_WIDE_U32_I   R20, R11, 4,   R2,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R20, R1,  R46, R20, CTRL_ALU(1) ; src_ptr
    S_IMAD_WIDE_U32_I   R48, R11, 4,   R4,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R48, R1,  R46, R48, CTRL_ALU(1) ; dst_ptr
    S_MOV_R             R18, R12, CTRL_ALU(6)
.hier2_red:
    S_LDG_E_128         R24, R20, 0,    CTRL_WR_RD_WAIT(0, 4, 0, 6)
    S_LDG_E_128         R28, R20, 4096, CTRL_WR_RD_WAIT(1, 4, 0, 6)
    S_BRA               .hier2_red_bf16, PRED_P4, CTRL_ALU(5)
    S_LDG_E_128_STRONG_SYS R32, R16, 0,    CTRL_WR_RD_WAIT(2, 5, 0, 6)
    S_LDG_E_128_STRONG_SYS R36, R16, 4096, CTRL_WR_RD_WAIT(3, 5, 0, 1)
    S_FADD_R            R24, R24, R32, CTRL_WAIT(5, 1)
    S_FADD_R            R25, R25, R33, CTRL_ALU(1)
    S_FADD_R            R26, R26, R34, CTRL_ALU(1)
    S_FADD_R            R27, R27, R35, CTRL_ALU(1)
    S_FADD_R            R28, R28, R36, CTRL_WAIT(10, 1)
    S_FADD_R            R29, R29, R37, CTRL_ALU(1)
    S_FADD_R            R30, R30, R38, CTRL_ALU(1)
    S_FADD_R            R31, R31, R39, CTRL_ALU(6)
    S_BRA               .hier2_res, PRED_PT, CTRL_ALU(5)
.hier2_red_bf16:
    S_LDG_E_128_STRONG_SYS R32, R16, 0, CTRL_WR_RD_WAIT(2, 5, 0, 1)
    S_IADD3_I           R24, R24, 0x7fff, RZ, CTRL_WAIT(1, 1)
    S_IADD3_I           R25, R25, 0x7fff, RZ, CTRL_ALU(1)
    S_IADD3_I           R26, R26, 0x7fff, RZ, CTRL_ALU(1)
    S_IADD3_I           R27, R27, 0x7fff, RZ, CTRL_ALU(1)
    S_IADD3_I           R28, R28, 0x7fff, RZ, CTRL_WAIT(2, 1)
    S_IADD3_I           R29, R29, 0x7fff, RZ, CTRL_ALU(1)
    S_IADD3_I           R30, R30, 0x7fff, RZ, CTRL_ALU(1)
    S_IADD3_I           R31, R31, 0x7fff, RZ, CTRL_ALU(6)
    S_LOP3_I            R24, R24, 0xffff0000, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R25, R25, 0xffff0000, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R26, R26, 0xffff0000, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R27, R27, 0xffff0000, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R28, R28, 0xffff0000, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R29, R29, 0xffff0000, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R30, R30, 0xffff0000, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R31, R31, 0xffff0000, LOP3_AND, CTRL_ALU(6)
    S_PRMT_I            R39, R35, 0x3244, RZ, CTRL_WAIT(4, 1)
    S_PRMT_I            R38, R35, 0x1044, RZ, CTRL_ALU(1)
    S_PRMT_I            R37, R34, 0x3244, RZ, CTRL_ALU(1)
    S_PRMT_I            R36, R34, 0x1044, RZ, CTRL_ALU(1)
    S_PRMT_I            R35, R33, 0x3244, RZ, CTRL_ALU(1)
    S_PRMT_I            R34, R33, 0x1044, RZ, CTRL_ALU(1)
    S_PRMT_I            R33, R32, 0x3244, RZ, CTRL_ALU(1)
    S_PRMT_I            R32, R32, 0x1044, RZ, CTRL_ALU(6)
    S_FADD_R            R24, R24, R32, CTRL_ALU(1)
    S_FADD_R            R25, R25, R33, CTRL_ALU(1)
    S_FADD_R            R26, R26, R34, CTRL_ALU(1)
    S_FADD_R            R27, R27, R35, CTRL_ALU(1)
    S_FADD_R            R28, R28, R36, CTRL_ALU(1)
    S_FADD_R            R29, R29, R37, CTRL_ALU(1)
    S_FADD_R            R30, R30, R38, CTRL_ALU(1)
    S_FADD_R            R31, R31, R39, CTRL_ALU(6)
.hier2_res:
    S_BRA               .hier2_st, PRED_NP5, CTRL_ALU(5)
    S_LDG_E_128         R32, R48, 0,    CTRL_WR(0, 1)
    S_LDG_E_128         R36, R48, 4096, CTRL_WR(1, 4)
    S_FADD_R            R24, R24, R32, CTRL_WAIT(1, 1)
    S_FADD_R            R25, R25, R33, CTRL_ALU(1)
    S_FADD_R            R26, R26, R34, CTRL_ALU(1)
    S_FADD_R            R27, R27, R35, CTRL_ALU(1)
    S_FADD_R            R28, R28, R36, CTRL_WAIT(2, 1)
    S_FADD_R            R29, R29, R37, CTRL_ALU(1)
    S_FADD_R            R30, R30, R38, CTRL_ALU(1)
    S_FADD_R            R31, R31, R39, CTRL_ALU(6)
.hier2_st:
    S_STG_E_128         R48, 0,    R24, CTRL_RD(2, 1)
    S_STG_E_128         R48, 4096, R28, CTRL_RD(3, 6)
    S_IADD3_I           R18, R18, -2048, RZ, CTRL_WAIT(60, 6)
    S_ISETP_U32_I       CMP_NE, P0, R18, 0, CTRL_YLD(13)
    S_IMAD_WIDE_U32_I   R20, R1, 8192, R20, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R48, R1, 8192, R48, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R16, R1, R60,  R16, CTRL_ALU(6)
    S_BRA               .hier2_red, PRED_P0, CTRL_ALU(5)
    S_BRA               .hier_chunk_done, PRED_PT, CTRL_ALU(5)

    ; ==================== TP == 4 / TP == 8: Owner-CTA + 2-Level NUMA ====================
.hier_tp48:
    S_ISETP_U32_R       CMP_EQ, P2, R51, R55, CTRL_YLD(13) ; P2 = (lrank == local_owner)
    S_BRA               .hier_owner, PRED_P2, CTRL_ALU(5)

    ; --- Non-Owner: Poll NUMA-local flag_fin (line 9 = +576), read my_ar.slot_fin ---
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_BRA               .hier_no_sdon, PRED_P0, CTRL_ALU(5)
    S_IADD3_I           R23, R54, 576, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R20, R1, R23, R52, CTRL_ALU(6)
.hier_no_poll:
    S_LDG_E_STRONG_SYS  R23, R20, 0, CTRL_WR(2, 4)
    S_ISETP_U32_R       CMP_LT, P1, R23, R10, CTRL_WAIT_YLD(4, 13)
    S_BRA               .hier_no_poll, PRED_P1, CTRL_ALU(5)
.hier_no_sdon:
    S_WARPSYNC_ALL      CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)

    S_IADD3_I           R23, R57, AR_HIER_FIN_OFF, RZ, CTRL_ALU(6)
    S_IMAD_R            R23, R44, R47, R23, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R16, R1,  R23, R52, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R16, R1,  R46, R16, CTRL_ALU(1) ; my_ar.slot_fin + tid16
    S_IMAD_WIDE_U32_I   R48, R11, 4,   R4,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R48, R1,  R46, R48, CTRL_ALU(1) ; dst_ptr
    S_MOV_R             R18, R12, CTRL_ALU(6)
.hier_no_fin:
    S_BRA               .hier_no_fin_bf16, PRED_P4, CTRL_ALU(5)
    S_LDG_E_128_STRONG_SYS R24, R16, 0,    CTRL_WR_RD_WAIT(0, 4, 0, 6)
    S_LDG_E_128_STRONG_SYS R28, R16, 4096, CTRL_WR_RD_WAIT(1, 4, 0, 6)
    S_NOP               CTRL_WAIT(3, 1)
    S_BRA               .hier_no_res, PRED_PT, CTRL_ALU(5)
.hier_no_fin_bf16:
    S_LDG_E_128_STRONG_SYS R24, R16, 0, CTRL_WR_RD_WAIT(0, 4, 0, 6)
    S_PRMT_I            R31, R27, 0x3244, RZ, CTRL_WAIT(1, 1)
    S_PRMT_I            R30, R27, 0x1044, RZ, CTRL_ALU(1)
    S_PRMT_I            R29, R26, 0x3244, RZ, CTRL_ALU(1)
    S_PRMT_I            R28, R26, 0x1044, RZ, CTRL_ALU(1)
    S_PRMT_I            R27, R25, 0x3244, RZ, CTRL_ALU(1)
    S_PRMT_I            R26, R25, 0x1044, RZ, CTRL_ALU(1)
    S_PRMT_I            R25, R24, 0x3244, RZ, CTRL_ALU(1)
    S_PRMT_I            R24, R24, 0x1044, RZ, CTRL_ALU(6)
.hier_no_res:
    S_BRA               .hier_no_st, PRED_NP5, CTRL_ALU(5)
    S_LDG_E_128         R32, R48, 0,    CTRL_WR(2, 1)
    S_LDG_E_128         R36, R48, 4096, CTRL_WR(3, 4)
    S_FADD_R            R24, R24, R32, CTRL_WAIT(4, 1)
    S_FADD_R            R25, R25, R33, CTRL_ALU(1)
    S_FADD_R            R26, R26, R34, CTRL_ALU(1)
    S_FADD_R            R27, R27, R35, CTRL_ALU(1)
    S_FADD_R            R28, R28, R36, CTRL_WAIT(8, 1)
    S_FADD_R            R29, R29, R37, CTRL_ALU(1)
    S_FADD_R            R30, R30, R38, CTRL_ALU(1)
    S_FADD_R            R31, R31, R39, CTRL_ALU(6)
.hier_no_st:
    S_STG_E_128         R48, 0,    R24, CTRL_RD(2, 1)
    S_STG_E_128         R48, 4096, R28, CTRL_RD(3, 6)
    S_IADD3_I           R18, R18, -2048, RZ, CTRL_WAIT(28, 6)
    S_ISETP_U32_I       CMP_NE, P0, R18, 0, CTRL_YLD(13)
    S_IMAD_WIDE_U32_I   R48, R1, 8192, R48, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R16, R1, R60,  R16, CTRL_ALU(6)
    S_BRA               .hier_no_fin, PRED_P0, CTRL_ALU(5)
    S_BRA               .hier_chunk_done, PRED_PT, CTRL_ALU(5)

    ; --- Socket Owner: Poll 4 NUMA-local flag_up[0..3], reduce local socket ---
.hier_owner:
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_BRA               .hier_ow_sdon, PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_R   R20, R1, R54, R52, CTRL_ALU(6)
    S_MOV_I             R22, 0, CTRL_ALU(6)
.hier_ow_poll:
    S_LDG_E_STRONG_SYS  R23, R20, 0, CTRL_WR(2, 4)
    S_ISETP_U32_R       CMP_LT, P1, R23, R10, CTRL_WAIT_YLD(4, 13)
    S_BRA               .hier_ow_poll, PRED_P1, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R20, R1, 64, R20, CTRL_ALU(1)
    S_IADD3_I           R22, R22, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R22, R56, CTRL_YLD(13)
    S_BRA               .hier_ow_poll, PRED_P1, CTRL_ALU(5)
.hier_ow_sdon:
    S_WARPSYNC_ALL      CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)

    ; Destination in my_ar: TP4 writes slot_fin directly; TP8 writes slot_red first!
    S_MOV_I             R23, AR_HIER_FIN_OFF, CTRL_ALU(6)
    S_MOV_I             R23, AR_HIER_RED_OFF, CTRL_ALU(6), PRED_P6
    S_IADD3_R           R23, R57, R23, RZ, CTRL_ALU(6)
    S_IMAD_R            R61, R44, R47, R23, CTRL_ALU(6) ; out_off in my_ar

    S_MOV_I             R18, 0, CTRL_ALU(6)             ; idx = 0
.hier_ow_red:
    S_IADD3_R           R19, R11, R18, RZ, CTRL_ALU(6)  ; g_idx
    S_MOV_I             R24, 0, CTRL_ALU(1)
    S_MOV_I             R25, 0, CTRL_ALU(1)
    S_MOV_I             R26, 0, CTRL_ALU(1)
    S_MOV_I             R27, 0, CTRL_ALU(1)
    S_MOV_I             R28, 0, CTRL_ALU(1)
    S_MOV_I             R29, 0, CTRL_ALU(1)
    S_MOV_I             R30, 0, CTRL_ALU(1)
    S_MOV_I             R31, 0, CTRL_ALU(1)
    S_MOV_I             R22, 0, CTRL_ALU(6)             ; p = 0..local_tp-1
    S_IMAD_WIDE_U32_I   R20, R19, 4,   R2,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R20, R1,  R46, R20, CTRL_ALU(1) ; local_src_ptr
    S_SHL_I             R23, R18, 2, CTRL_ALU(6)
    S_SHL_I             R23, R18, 1, CTRL_ALU(6), PRED_P4
    S_IMAD_WIDE_U32_R   R16, R1,  R23, R14, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R16, R1,  R46, R16, CTRL_ALU(6) ; my_ar.slot_up + idx

.hier_ow_plp:
    S_ISETP_U32_R       CMP_EQ, P2, R22, R51, CTRL_YLD(13)
    S_BRA               .hier_ow_loc, PRED_P2, CTRL_ALU(5)
    S_BRA               .hier_ow_pbf16, PRED_P4, CTRL_ALU(5)
    S_LDG_E_128_STRONG_SYS R32, R16, 0,    CTRL_WR_RD_WAIT(0, 2, 0, 6)
    S_LDG_E_128_STRONG_SYS R36, R16, 4096, CTRL_WR_RD_WAIT(1, 2, 0, 6)
    S_BRA               .hier_ow_padd, PRED_PT, CTRL_ALU(5)
.hier_ow_pbf16:
    S_LDG_E_128_STRONG_SYS R32, R16, 0, CTRL_WR_RD_WAIT(0, 2, 0, 6)
    S_IMAD_WIDE_U32_R   R16, R1, R13, R16, CTRL_WAIT(4, 1)
    S_IADD3_I           R22, R22, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R22, R56, CTRL_YLD(13)
    S_PRMT_I            R39, R35, 0x3244, RZ, CTRL_WAIT(1, 1)
    S_PRMT_I            R38, R35, 0x1044, RZ, CTRL_ALU(1)
    S_PRMT_I            R37, R34, 0x3244, RZ, CTRL_ALU(1)
    S_PRMT_I            R36, R34, 0x1044, RZ, CTRL_ALU(1)
    S_PRMT_I            R35, R33, 0x3244, RZ, CTRL_ALU(1)
    S_PRMT_I            R34, R33, 0x1044, RZ, CTRL_ALU(1)
    S_PRMT_I            R33, R32, 0x3244, RZ, CTRL_ALU(1)
    S_PRMT_I            R32, R32, 0x1044, RZ, CTRL_ALU(6)
    S_FADD_R            R24, R24, R32, CTRL_ALU(1)
    S_FADD_R            R25, R25, R33, CTRL_ALU(1)
    S_FADD_R            R26, R26, R34, CTRL_ALU(1)
    S_FADD_R            R27, R27, R35, CTRL_ALU(1)
    S_FADD_R            R28, R28, R36, CTRL_ALU(1)
    S_FADD_R            R29, R29, R37, CTRL_ALU(1)
    S_FADD_R            R30, R30, R38, CTRL_ALU(1)
    S_FADD_R            R31, R31, R39, CTRL_ALU(6)
    S_BRA               .hier_ow_plp, PRED_P1, CTRL_ALU(5)
    S_BRA               .hier_ow_wr, PRED_PT, CTRL_ALU(5)
.hier_ow_loc:
    S_LDG_E_128         R32, R20, 0,    CTRL_WR(0, 1)
    S_LDG_E_128         R36, R20, 4096, CTRL_WR(1, 1)
.hier_ow_padd:
    S_IMAD_WIDE_U32_R   R16, R1, R13, R16, CTRL_WAIT(4, 1)
    S_IADD3_I           R22, R22, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R22, R56, CTRL_YLD(13)
    S_FADD_R            R24, R24, R32, CTRL_WAIT(1, 1)
    S_FADD_R            R25, R25, R33, CTRL_ALU(1)
    S_FADD_R            R26, R26, R34, CTRL_ALU(1)
    S_FADD_R            R27, R27, R35, CTRL_ALU(1)
    S_FADD_R            R28, R28, R36, CTRL_WAIT(2, 1)
    S_FADD_R            R29, R29, R37, CTRL_ALU(1)
    S_FADD_R            R30, R30, R38, CTRL_ALU(1)
    S_FADD_R            R31, R31, R39, CTRL_ALU(6)
    S_BRA               .hier_ow_plp, PRED_P1, CTRL_ALU(5)

.hier_ow_wr:
    ; Write reduced result to my_ar + out_off (slot_fin if TP4, slot_red if TP8)
    S_SHL_I             R23, R18, 2, CTRL_ALU(6)
    S_SHL_I             R23, R18, 1, CTRL_ALU(6), PRED_P4
    S_IADD3_R           R23, R61, R23, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R16, R1,  R23, R52, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R16, R1,  R46, R16, CTRL_ALU(6)
    S_BRA               .hier_ow_wr_bf16, PRED_P4, CTRL_ALU(5)
    S_STG_E_128_STRONG_SYS R16, 0,    R24, CTRL_RD(2, 1)
    S_STG_E_128_STRONG_SYS R16, 4096, R28, CTRL_RD(3, 6)
    S_NOP               CTRL_WAIT(12, 1)
    S_BRA               .hier_ow_wr_dst, PRED_PT, CTRL_ALU(5)
.hier_ow_wr_bf16:
    S_IADD3_I           R24, R24, 0x7fff, RZ, CTRL_ALU(1)
    S_IADD3_I           R25, R25, 0x7fff, RZ, CTRL_ALU(1)
    S_IADD3_I           R26, R26, 0x7fff, RZ, CTRL_ALU(1)
    S_IADD3_I           R27, R27, 0x7fff, RZ, CTRL_ALU(1)
    S_IADD3_I           R28, R28, 0x7fff, RZ, CTRL_ALU(1)
    S_IADD3_I           R29, R29, 0x7fff, RZ, CTRL_ALU(1)
    S_IADD3_I           R30, R30, 0x7fff, RZ, CTRL_ALU(1)
    S_IADD3_I           R31, R31, 0x7fff, RZ, CTRL_ALU(6)
    S_PRMT_I            R32, R24, 0x7632, R25, CTRL_ALU(1)
    S_PRMT_I            R33, R26, 0x7632, R27, CTRL_ALU(1)
    S_PRMT_I            R34, R28, 0x7632, R29, CTRL_ALU(1)
    S_PRMT_I            R35, R30, 0x7632, R31, CTRL_ALU(6)
    S_STG_E_128_STRONG_SYS R16, 0, R32, CTRL_RD(2, 6)
    S_NOP               CTRL_WAIT(4, 1)
    S_BRA               .hier_ow_next, PRED_P6, CTRL_ALU(5) ; TP8 skips dst write until cross-NUMA merge
    S_PRMT_I            R24, R32, 0x1044, RZ, CTRL_ALU(1)
    S_PRMT_I            R25, R32, 0x3244, RZ, CTRL_ALU(1)
    S_PRMT_I            R26, R33, 0x1044, RZ, CTRL_ALU(1)
    S_PRMT_I            R27, R33, 0x3244, RZ, CTRL_ALU(1)
    S_PRMT_I            R28, R34, 0x1044, RZ, CTRL_ALU(1)
    S_PRMT_I            R29, R34, 0x3244, RZ, CTRL_ALU(1)
    S_PRMT_I            R30, R35, 0x1044, RZ, CTRL_ALU(1)
    S_PRMT_I            R31, R35, 0x3244, RZ, CTRL_ALU(6)

.hier_ow_wr_dst:
    ; Only TP4 writes dst here; TP8 proceeds to cross-NUMA merge!
    S_BRA               .hier_ow_next, PRED_P6, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R20, R19, 4,   R4,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R20, R1,  R46, R20, CTRL_ALU(6)
    S_BRA               .hier_ow_st4, PRED_NP5, CTRL_ALU(5)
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
.hier_ow_st4:
    S_STG_E_128         R20, 0,    R24, CTRL_RD(2, 1)
    S_STG_E_128         R20, 4096, R28, CTRL_RD(3, 6)
    S_NOP               CTRL_WAIT(12, 1)
.hier_ow_next:
    S_IADD3_I           R18, R18, 2048, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R18, R12, CTRL_YLD(13)
    S_BRA               .hier_ow_red, PRED_P0, CTRL_ALU(5)

    S_MEMBAR_ALL_SYS    CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)

    ; If TP4 (!P6): raise flag_fin (+576) and we are DONE!
    S_BRA               .hier8_xnuma, PRED_P6, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_BRA               .hier4_fdon, PRED_P0, CTRL_ALU(5)
    S_IADD3_I           R23, R54, 576, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R16, R1, R23, R52, CTRL_ALU(6)
    S_STG_E_STRONG_SYS  R16, 0, R10, CTRL_RD(1, 6)
    S_NOP               CTRL_WAIT(2, 1)
.hier4_fdon:
    S_WARPSYNC_ALL      CTRL_ALU(5)
    S_BRA               .hier_chunk_done, PRED_PT, CTRL_ALU(5)

    ; --- TP8 Step 3: Cross-NUMA 2-way merge (ONLY 1 remote read per socket owner!) ---
.hier8_xnuma:
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_BRA               .hier8_sdon, PRED_P0, CTRL_ALU(5)
    ; Raise my_ar flag_sock_red (line 8 = +512)
    S_IADD3_I           R23, R54, 512, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R16, R1, R23, R52, CTRL_ALU(6)
    S_STG_E_STRONG_SYS  R16, 0, R10, CTRL_RD(1, 6)
    ; Poll rem_ar flag_sock_red (+512)
    S_IMAD_WIDE_U32_R   R20, R1, R23, R58, CTRL_WAIT(2, 6)
.hier8_poll:
    S_LDG_E_STRONG_SYS  R23, R20, 0, CTRL_WR(2, 4)
    S_ISETP_U32_R       CMP_LT, P1, R23, R10, CTRL_WAIT_YLD(4, 13)
    S_BRA               .hier8_poll, PRED_P1, CTRL_ALU(5)
.hier8_sdon:
    S_WARPSYNC_ALL      CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)

    ; Stream cnt floats: read my_ar.slot_red (R14) + rem_ar.slot_red (R16), write my_ar.slot_fin (R20) + dst (R48)
    ; R61 currently holds (slot_off + AR_HIER_RED_OFF + cta_x*cta_fin_stride)!
    S_IMAD_WIDE_U32_R   R14, R1, R61, R52, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R14, R1, R46, R14, CTRL_ALU(1)  ; my_red_ptr
    S_IMAD_WIDE_U32_R   R16, R1, R61, R58, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R16, R1, R46, R16, CTRL_ALU(1)  ; rem_red_ptr
    S_IADD3_I           R23, R57, AR_HIER_FIN_OFF, RZ, CTRL_ALU(6)
    S_IMAD_R            R23, R44, R47, R23, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R20, R1, R23, R52, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R20, R1, R46, R20, CTRL_ALU(1)  ; my_fin_ptr
    S_IMAD_WIDE_U32_I   R48, R11, 4,   R4,  CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R48, R1, R46, R48, CTRL_ALU(1)  ; dst_ptr
    S_MOV_R             R18, R12, CTRL_ALU(6)

.hier8_mrg:
    S_BRA               .hier8_mrg_bf16, PRED_P4, CTRL_ALU(5)
    S_LDG_E_128_STRONG_SYS R24, R14, 0,    CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E_128_STRONG_SYS R28, R14, 4096, CTRL_WR_RD_WAIT(1, 4, 0, 1)
    S_LDG_E_128_STRONG_SYS R32, R16, 0,    CTRL_WR_RD_WAIT(2, 5, 0, 6)
    S_LDG_E_128_STRONG_SYS R36, R16, 4096, CTRL_WR_RD_WAIT(3, 5, 0, 1)
    S_FADD_R            R24, R24, R32, CTRL_WAIT(5, 1)
    S_FADD_R            R25, R25, R33, CTRL_ALU(1)
    S_FADD_R            R26, R26, R34, CTRL_ALU(1)
    S_FADD_R            R27, R27, R35, CTRL_ALU(1)
    S_FADD_R            R28, R28, R36, CTRL_WAIT(10, 1)
    S_FADD_R            R29, R29, R37, CTRL_ALU(1)
    S_FADD_R            R30, R30, R38, CTRL_ALU(1)
    S_FADD_R            R31, R31, R39, CTRL_ALU(6)
    S_STG_E_128_STRONG_SYS R20, 0,    R24, CTRL_RD(2, 1)
    S_STG_E_128_STRONG_SYS R20, 4096, R28, CTRL_RD(3, 6)
    S_NOP               CTRL_WAIT(12, 1)
    S_BRA               .hier8_res, PRED_PT, CTRL_ALU(5)
.hier8_mrg_bf16:
    S_LDG_E_128_STRONG_SYS R24, R14, 0, CTRL_WR_RD_WAIT(0, 4, 0, 6)
    S_LDG_E_128_STRONG_SYS R32, R16, 0, CTRL_WR_RD_WAIT(1, 5, 0, 1)
    S_PRMT_I            R31, R27, 0x3244, RZ, CTRL_WAIT(1, 1)
    S_PRMT_I            R30, R27, 0x1044, RZ, CTRL_ALU(1)
    S_PRMT_I            R29, R26, 0x3244, RZ, CTRL_ALU(1)
    S_PRMT_I            R28, R26, 0x1044, RZ, CTRL_ALU(1)
    S_PRMT_I            R27, R25, 0x3244, RZ, CTRL_ALU(1)
    S_PRMT_I            R26, R25, 0x1044, RZ, CTRL_ALU(1)
    S_PRMT_I            R25, R24, 0x3244, RZ, CTRL_ALU(1)
    S_PRMT_I            R24, R24, 0x1044, RZ, CTRL_ALU(6)
    S_PRMT_I            R39, R35, 0x3244, RZ, CTRL_WAIT(2, 1)
    S_PRMT_I            R38, R35, 0x1044, RZ, CTRL_ALU(1)
    S_PRMT_I            R37, R34, 0x3244, RZ, CTRL_ALU(1)
    S_PRMT_I            R36, R34, 0x1044, RZ, CTRL_ALU(1)
    S_PRMT_I            R35, R33, 0x3244, RZ, CTRL_ALU(1)
    S_PRMT_I            R34, R33, 0x1044, RZ, CTRL_ALU(1)
    S_PRMT_I            R33, R32, 0x3244, RZ, CTRL_ALU(1)
    S_PRMT_I            R32, R32, 0x1044, RZ, CTRL_ALU(6)
    S_FADD_R            R24, R24, R32, CTRL_ALU(1)
    S_FADD_R            R25, R25, R33, CTRL_ALU(1)
    S_FADD_R            R26, R26, R34, CTRL_ALU(1)
    S_FADD_R            R27, R27, R35, CTRL_ALU(1)
    S_FADD_R            R28, R28, R36, CTRL_ALU(1)
    S_FADD_R            R29, R29, R37, CTRL_ALU(1)
    S_FADD_R            R30, R30, R38, CTRL_ALU(1)
    S_FADD_R            R31, R31, R39, CTRL_ALU(6)
    S_IADD3_I           R24, R24, 0x7fff, RZ, CTRL_ALU(1)
    S_IADD3_I           R25, R25, 0x7fff, RZ, CTRL_ALU(1)
    S_IADD3_I           R26, R26, 0x7fff, RZ, CTRL_ALU(1)
    S_IADD3_I           R27, R27, 0x7fff, RZ, CTRL_ALU(1)
    S_IADD3_I           R28, R28, 0x7fff, RZ, CTRL_ALU(1)
    S_IADD3_I           R29, R29, 0x7fff, RZ, CTRL_ALU(1)
    S_IADD3_I           R30, R30, 0x7fff, RZ, CTRL_ALU(1)
    S_IADD3_I           R31, R31, 0x7fff, RZ, CTRL_ALU(6)
    S_PRMT_I            R32, R24, 0x7632, R25, CTRL_ALU(1)
    S_PRMT_I            R33, R26, 0x7632, R27, CTRL_ALU(1)
    S_PRMT_I            R34, R28, 0x7632, R29, CTRL_ALU(1)
    S_PRMT_I            R35, R30, 0x7632, R31, CTRL_ALU(6)
    S_STG_E_128_STRONG_SYS R20, 0, R32, CTRL_RD(2, 6)
    S_NOP               CTRL_WAIT(4, 1)
    S_PRMT_I            R24, R32, 0x1044, RZ, CTRL_ALU(1)
    S_PRMT_I            R25, R32, 0x3244, RZ, CTRL_ALU(1)
    S_PRMT_I            R26, R33, 0x1044, RZ, CTRL_ALU(1)
    S_PRMT_I            R27, R33, 0x3244, RZ, CTRL_ALU(1)
    S_PRMT_I            R28, R34, 0x1044, RZ, CTRL_ALU(1)
    S_PRMT_I            R29, R34, 0x3244, RZ, CTRL_ALU(1)
    S_PRMT_I            R30, R35, 0x1044, RZ, CTRL_ALU(1)
    S_PRMT_I            R31, R35, 0x3244, RZ, CTRL_ALU(6)
.hier8_res:
    S_BRA               .hier8_st, PRED_NP5, CTRL_ALU(5)
    S_LDG_E_128         R32, R48, 0,    CTRL_WR(0, 1)
    S_LDG_E_128         R36, R48, 4096, CTRL_WR(1, 4)
    S_FADD_R            R24, R24, R32, CTRL_WAIT(1, 1)
    S_FADD_R            R25, R25, R33, CTRL_ALU(1)
    S_FADD_R            R26, R26, R34, CTRL_ALU(1)
    S_FADD_R            R27, R27, R35, CTRL_ALU(1)
    S_FADD_R            R28, R28, R36, CTRL_WAIT(2, 1)
    S_FADD_R            R29, R29, R37, CTRL_ALU(1)
    S_FADD_R            R30, R30, R38, CTRL_ALU(1)
    S_FADD_R            R31, R31, R39, CTRL_ALU(6)
.hier8_st:
    S_STG_E_128         R48, 0,    R24, CTRL_RD(2, 1)
    S_STG_E_128         R48, 4096, R28, CTRL_RD(3, 6)
    S_IADD3_I           R18, R18, -2048, RZ, CTRL_WAIT(60, 6)
    S_ISETP_U32_I       CMP_NE, P0, R18, 0, CTRL_YLD(13)
    S_IMAD_WIDE_U32_R   R14, R1, R60,  R14, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R16, R1, R60,  R16, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R20, R1, R60,  R20, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R48, R1, 8192, R48, CTRL_ALU(6)
    S_BRA               .hier8_mrg, PRED_P0, CTRL_ALU(5)

    ; Release my_ar.slot_fin + raise NUMA-local flag_fin (+576) for the 3 local non-owners
    S_MEMBAR_ALL_SYS    CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_BRA               .hier8_fdon, PRED_P0, CTRL_ALU(5)
    S_IADD3_I           R23, R54, 576, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R16, R1, R23, R52, CTRL_ALU(6)
    S_STG_E_STRONG_SYS  R16, 0, R10, CTRL_RD(1, 6)
    S_NOP               CTRL_WAIT(2, 1)
.hier8_fdon:
    S_WARPSYNC_ALL      CTRL_ALU(5)

.hier_chunk_done:
    S_BAR_SYNC          CTRL_ALU(6)
    S_IADD3_R           R11, R11, R12, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R11, R40, CTRL_YLD(13)
    S_BRA               .hier_chunk, PRED_P0, CTRL_ALU(5)

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_STG_E             R8, 0, R10, CTRL_ALU(6)
    FINISH
