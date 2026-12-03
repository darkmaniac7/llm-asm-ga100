bits 64
%include "sass_sm86.inc"
%include "sass_qwen35_ext.inc"
section .rodata align=256
global sass_begin,sass_end
sass_begin:
; One warp computes one output row. X/Y/Z select row, token and active expert.
; W, X, Y, ids, K, packed row bytes, N, active ranks, input ranks, indexed.
; A separate entry for embeddings copies the selected packed row to FP32.
; Mode 1 computes both expert projections with a common row layout. Mode 2
; iterates active ranks and writes their weighted sum directly to the output.
%macro MATVEC 3-4 0
KERNEL %1
    SPECIAL R0,SR_LANEID
    SPECIAL R1,SR_CTAID_X
    SPECIAL R2,SR_CTAID_Y
    SPECIAL R3,SR_CTAID_Z
    %if %4 = 2
        S_MOV_I R3,0,ALU
        S_MOV_I R56,0,ALU
    %endif
%%projection:
    PTR R4,0
    PTR R6,1
    PTR R8,2
    PTR R10,3
    ARG32 R12,4
    ARG32 R13,5
    ARG32 R14,6
    ARG32 R15,7
    ARG32 R16,8
    %if %3
        ADDR R10,R10,R2,4
        LOAD R17,R10,0
        S_IMAD_WIDE_U32_R R4,R17,R13,R4,ALU
        S_IMAD_R R18,R2,R12,R0,ALU
        ADDR R8,R8,R18,4
    %else
        ARG32 R18,9
        S_IMAD_R R17,R2,R15,R3,ALU
        S_ISETP_U32_I CMP_EQ,P0,R18,0,CTRL_YLD(13)
        S_BRA %%direct,PRED_P0
        ADDR R10,R10,R17,4
        LOAD R18,R10,0
        S_IMAD_R R1,R18,R14,R1,ALU
%%direct:
        %if %4 = 1
            PTR R50,10
            S_IMAD_WIDE_U32_R R50,R1,R13,R50,ALU
        %elif %4 = 2
            PTR R50,10
            ADDR R50,R50,R17,4
            LOAD R55,R50,0
        %endif
        S_IMAD_WIDE_U32_R R4,R1,R13,R4,ALU
        SPECIAL R1,SR_CTAID_X
        %if %4 = 2
            S_IMAD_R R17,R2,R14,R1,ALU
        %else
            S_IMAD_R R17,R17,R14,R1,ALU
        %endif
        ADDR R8,R8,R17,4
        S_IMAD_R R18,R2,R16,RZ,ALU
        S_ISETP_U32_I CMP_GT,P0,R16,1,CTRL_YLD(13)
        S_IADD3_R R18,R18,R3,RZ,ALU,PRED_P0
        S_IMAD_R R18,R18,R12,R0,ALU
        ADDR R6,R6,R18,4
    %endif
    %if %4 = 1
        S_MOV_R R52,R6,ALU
        S_MOV_R R53,R7,ALU
        S_MOV_I R57,0,ALU
    %endif
%%dot:
    S_MOV_I R19,0,ALU              ; block start in elements
    S_MOV_I R20,0,ALU              ; dot product
%%block:
    %if %2 = 8
        LOAD R24,R4,0,S_LDG_E_U16
        HALF R24,R24
        ADDR R22,R4,R0,1
        LOAD R25,R22,2,S_LDG_E_S8
        TOFLOAT R25,R25
        S_FMUL_R R25,R25,R24,ALU
        %define GROUPS 1
        %define PACK_SIZE 34
    %elif %2 = 0 || %2 = 1
        %if %2 = 0
            ADDR R22,R4,R0,4
            LOAD R25,R22,0
            %define PACK_SIZE 128
        %else
            ADDR R22,R4,R0,2
            LOAD R25,R22,0,S_LDG_E_U16
            HALF R25,R25
            %define PACK_SIZE 64
        %endif
        %define GROUPS 1
    %else
        %define GROUPS 8
        ADDR R22,R4,R0,1
        %if %2 = 14
            LOAD R24,R4,208,S_LDG_E_U16
            HALF R24,R24
            S_SHF_R_U32_I R30,R0,4,ALU
            ADDR R30,R4,R30,1
            %define PACK_SIZE 210
        %else
            LOAD R24,R4,0
            S_F16_TO_F32_H1 R26,R24,ALU
            HALF R24,R24
            %if %2 = 13
                LOAD R35,R22,16,S_LDG_E_S8
                %define PACK_SIZE 176
                %define QS 48
            %else
                %define PACK_SIZE 144
                %define QS 16
            %endif
        %endif
    %endif
    %assign grp 0
    %rep GROUPS
        %if %2 = 12 || %2 = 13
            %if grp < 4
                LOAD R27,R4,4+grp,S_LDG_E_S8
                LOAD R28,R4,8+grp,S_LDG_E_S8
                S_LOP3_I R27,R27,63,LOP3_AND,ALU
                S_LOP3_I R28,R28,63,LOP3_AND,ALU
            %else
                LOAD R27,R4,grp,S_LDG_E_S8
                LOAD R28,R4,grp+4,S_LDG_E_S8
                LOAD R29,R4,grp+8,S_LDG_E_S8
                S_LOP3_I R27,R27,192,LOP3_AND,ALU
                S_LOP3_I R28,R28,192,LOP3_AND,ALU
                S_SHF_R_U32_I R27,R27,2,ALU
                S_SHF_R_U32_I R28,R28,2,ALU
                S_LOP3_I R32,R29,15,LOP3_AND,ALU
                S_LOP3_I R29,R29,240,LOP3_AND,ALU
                S_SHF_R_U32_I R29,R29,4,ALU
                S_IADD3_R R27,R27,R32,RZ,ALU
                S_IADD3_R R28,R28,R29,RZ,ALU
            %endif
            LOAD R25,R22,QS+32*(grp/2),S_LDG_E_S8
            %if grp & 1
                S_SHF_R_U32_I R25,R25,4,ALU
            %endif
            S_LOP3_I R25,R25,15,LOP3_AND,ALU
            %if %2 = 13
                S_SHF_R_U32_I R36,R35,grp,ALU
                S_LOP3_I R36,R36,1,LOP3_AND,ALU
                S_IMAD_I R25,R36,16,R25,ALU
            %endif
            TOFLOAT R27,R27
            TOFLOAT R28,R28
            TOFLOAT R25,R25
            S_FMUL_R R27,R27,R24,ALU
            S_FMUL_R R28,R28,R26,ALU
            S_FMUL_R R25,R25,R27,ALU
            S_FSUB_R R25,R25,R28,ALU
        %elif %2 = 14
            LOAD R25,R22,(grp/4)*64+(grp&1)*32,S_LDG_E_S8
            %if grp & 2
                S_SHF_R_U32_I R25,R25,4,ALU
            %endif
            S_LOP3_I R25,R25,15,LOP3_AND,ALU
            LOAD R27,R22,128+(grp/4)*32,S_LDG_E_S8
            S_SHF_R_U32_I R27,R27,2*(grp&3),ALU
            S_LOP3_I R27,R27,3,LOP3_AND,ALU
            S_IMAD_I R25,R27,16,R25,ALU
            S_IADD3_I R25,R25,-32,RZ,ALU
            LOAD R28,R30,192+2*grp,S_LDG_E_S8
            TOFLOAT R25,R25
            TOFLOAT R28,R28
            S_FMUL_R R28,R28,R24,ALU
            S_FMUL_R R25,R25,R28,ALU
        %endif
        %if %3
            PUT R8,grp*128,R25
        %else
            LOAD R29,R6,grp*128
            S_FFMA_R R20,R25,R29,R20,ALU
        %endif
        %assign grp grp+1
    %endrep
    S_IADD3_I R19,R19,GROUPS*32,RZ,ALU
    ; Widen address increments because the physical model exceeds 4 GiB.
    S_MOV_I R32,1,ALU
    ADDR R4,R4,R32,PACK_SIZE
    %if %3
        ADDR R8,R8,R32,GROUPS*128
    %else
        ADDR R6,R6,R32,GROUPS*128
    %endif
    S_ISETP_U32_R CMP_LT,P0,R19,R12,CTRL_YLD(13)
    S_BRA %%block,PRED_P0
    %if !%3
        REDUCE R20,R21,S_FADD_R
        %if %4 = 1
            S_ISETP_U32_I CMP_NE,P0,R57,0,CTRL_YLD(13)
            S_BRA %%combine,PRED_P0
            S_MOV_R R54,R20,ALU
            S_MOV_R R4,R50,ALU
            S_MOV_R R5,R51,ALU
            S_MOV_R R6,R52,ALU
            S_MOV_R R7,R53,ALU
            S_MOV_I R57,1,ALU
            S_BRA %%dot
%%combine:
            SIGMOID R54,R55
            S_FMUL_R R54,R54,R55,ALU
            S_FMUL_R R20,R20,R54,ALU
        %elif %4 = 2
            S_FFMA_R R56,R20,R55,R56,ALU
            S_IADD3_I R3,R3,1,RZ,ALU
            S_ISETP_U32_R CMP_LT,P0,R3,R15,CTRL_YLD(13)
            S_BRA %%projection,PRED_P0
            S_MOV_R R20,R56,ALU
        %endif
        S_ISETP_U32_I CMP_NE,P0,R0,0,CTRL_YLD(13)
        S_EXIT PRED_P0,ALU
        PUT R8,0,R20
    %endif
    FINISH
%endmacro
%macro TYPES 2-3 0
    MATVEC %1 %+ _f32,0,%2,%3
    MATVEC %1 %+ _f16,1,%2,%3
    MATVEC %1 %+ _q8,8,%2,%3
    MATVEC %1 %+ _q4k,12,%2,%3
    MATVEC %1 %+ _q5k,13,%2,%3
    MATVEC %1 %+ _q6k,14,%2,%3
%endmacro
TYPES k_gemv,0
TYPES k_embed,1
TYPES k_moe_expert_gate_up_swiglu,0,1
TYPES k_moe_expert_down_accum,0,2
; Normalize each head independently. Input and output strides are in elements.
; x, learned scale, y, width, input head stride, input token stride,
; output token stride, epsilon, denominator multiplier (1 for L2, 1/D for RMS).
KERNEL k_norm
    SPECIAL R0,SR_LANEID
    SPECIAL R1,SR_CTAID_X
    SPECIAL R2,SR_CTAID_Y
    PTR R4,0
    PTR R6,1
    PTR R8,2
    ARG32 R10,3
    ARG32 R11,4
    ARG32 R12,5
    ARG32 R13,6
    ARG32 R14,7
    ARG32 R15,8
    S_IMAD_R R16,R2,R12,R0,ALU
    S_IMAD_R R16,R1,R11,R16,ALU
    ADDR R4,R4,R16,4
    S_IMAD_R R16,R2,R13,R0,ALU
    S_IMAD_R R16,R1,R10,R16,ALU
    ADDR R8,R8,R16,4
    ADDR R6,R6,R0,4
    S_MOV_I R16,0,ALU
    S_MOV_I R17,0,ALU
.sum:
    ADDR R18,R4,R16,4
    LOAD R20,R18,0
    S_FFMA_R R17,R20,R20,R17,ALU
    S_IADD3_I R16,R16,32,RZ,ALU
    S_ISETP_U32_R CMP_LT,P0,R16,R10,CTRL_YLD(13)
    S_BRA .sum,PRED_P0
    S_FFMA_R R17,R17,R15,RZ,ALU
    REDUCE R17,R21,S_FADD_R
    S_FADD_R R17,R17,R14,ALU
    XU MUFU_RSQ,R17,R17
    S_MOV_I R16,0,ALU
.apply:
    ADDR R18,R4,R16,4
    LOAD R20,R18,0
    S_FMUL_R R20,R20,R17,ALU
    ADDR R18,R6,R16,4
    LOAD R21,R18,0
    S_FMUL_R R20,R20,R21,ALU
.store:
    ADDR R18,R8,R16,4
    PUT R18,0,R20
    S_IADD3_I R16,R16,32,RZ,ALU
    S_ISETP_U32_R CMP_LT,P0,R16,R10,CTRL_YLD(13)
    S_BRA .apply,PRED_P0
    FINISH
; One warp normalizes a 128-element Q or K head after depthwise convolution.
KERNEL k_l2_128
    SPECIAL R0,SR_LANEID
    SPECIAL R1,SR_CTAID_X
    SPECIAL R2,SR_CTAID_Y
    PTR R4,0
    PTR R6,2
    ARG32 R10,5
    ARG32 R11,6
    ARG32 R12,7
    S_IMAD_I R13,R1,128,R0,ALU
    S_IMAD_R R14,R2,R10,R13,ALU
    S_IMAD_R R15,R2,R11,R13,ALU
    ADDR R4,R4,R14,4
    ADDR R6,R6,R15,4
    S_MOV_I R16,0,ALU
    %assign i 0
    %rep 4
        LOAD (R20+i),R4,128*i
        S_FFMA_R R16,(R20+i),(R20+i),R16,ALU
        %assign i i+1
    %endrep
    REDUCE R16,R17,S_FADD_R
    S_FADD_R R16,R16,R12,ALU
    XU MUFU_RSQ,R16,R16
    %assign i 0
    %rep 4
        S_FMUL_R (R20+i),(R20+i),R16,ALU
        PUT R6,128*i,(R20+i)
        %assign i i+1
    %endrep
    FINISH
; Elementwise kernels: left, right, dst, token stride, right token stride,
; reserved, right head mask. Grid X = vectors of 32 elements, Y = tokens.
%macro VEC 2
KERNEL %1
    SPECIAL R0,SR_LANEID
    SPECIAL R1,SR_CTAID_X
    SPECIAL R2,SR_CTAID_Y
    PTR R4,0
    PTR R6,1
    PTR R8,2
    ARG32 R10,3
    ARG32 R11,4
    S_IMAD_I R1,R1,32,R0,ALU
    S_ISETP_U32_R CMP_GE,P0,R1,R10,CTRL_YLD(13)
    S_EXIT PRED_P0,ALU
    S_IMAD_R R12,R2,R10,R1,ALU
    ADDR R4,R4,R12,4
    ADDR R8,R8,R12,4
    %if %2 = 2
        ; Q and gate are interleaved per head. The caller offsets gate by D.
        ARG32 R14,6                    ; head width minus one
        S_LOP3_R R15,R1,R14,LOP3_AND,ALU
        S_ISUB_R R14,R1,R15,ALU
        S_IADD3_R R1,R1,R14,RZ,ALU
    %elif %2 = 3
        S_MOV_I R1,0,ALU
    %endif
    S_IMAD_R R12,R2,R11,R1,ALU
    ADDR R6,R6,R12,4
    LOAD R16,R4,0
    LOAD R17,R6,0
    %if %2 = 0
        S_FADD_R R16,R16,R17,ALU
    %else
        SIGMOID R17,R18
        %if %2 = 1
            S_FMUL_R R18,R17,R18,ALU
        %endif
        S_FMUL_R R16,R16,R18,ALU
    %endif
    PUT R8,0,R16
    FINISH
%endmacro
VEC k_add,0
VEC k_swiglu,1
VEC k_attn_gate,2
VEC k_shared_gate,3

; Causal four-tap depthwise convolution. Each lane owns one channel throughout
; the input chunk and writes its last three raw input values back to VRAM.
; x, taps, history, y, channels, tokens.
KERNEL k_conv4
    SPECIAL R0,SR_LANEID
    SPECIAL R1,SR_CTAID_X
    S_IMAD_I R0,R1,32,R0,ALU
    PTR R4,0
    PTR R6,1
    PTR R8,2
    PTR R10,3
    ARG32 R12,4
    ARG32 R13,5
    ADDR R4,R4,R0,4
    ADDR R6,R6,R0,16
    ADDR R8,R8,R0,12
    ADDR R10,R10,R0,4
    LOAD R16,R6,0,S_LDG_E_128
    LOAD R20,R8,0
    LOAD R21,R8,4
    LOAD R22,R8,8
.loop:
    LOAD R23,R4,0
    S_FMUL_R R24,R16,R20,ALU
    S_FFMA_R R24,R17,R21,R24,ALU
    S_FFMA_R R24,R18,R22,R24,ALU
    S_FFMA_R R24,R19,R23,R24,ALU
    SIGMOID R24,R25
    S_FMUL_R R24,R24,R25,ALU
    PUT R10,0,R24
    S_MOV_R R20,R21,ALU
    S_MOV_R R21,R22,ALU
    S_MOV_R R22,R23,ALU
    ADDR R4,R4,R12,4
    ADDR R10,R10,R12,4
    S_IADD3_I R13,R13,-1,RZ,ALU
    S_ISETP_U32_I CMP_NE,P0,R13,0,CTRL_YLD(13)
    S_BRA .loop,PRED_P0
    PUT R8,0,R20
    PUT R8,4,R21
    PUT R8,8,R22
    FINISH

; A warp owns one contiguous state column. The CUDA reference repeats Q/K
; heads modulo their count and applies decay to both prediction and old state.
; q, k, v, alpha, beta, A, bias, state, out, Hk, Hv, V token stride, T.
KERNEL k_delta128
    SPECIAL R0,SR_LANEID
    SPECIAL R1,SR_CTAID_X              ; head * 128 + value column
    S_SHF_R_U32_I R2,R1,7,ALU
    PTR R4,0
    PTR R6,1
    PTR R8,2
    PTR R10,3
    PTR R12,4
    PTR R14,5
    PTR R16,6
    PTR R18,7
    PTR R20,8
    ARG32 R22,9
    ARG32 R23,10
    ARG32 R24,11
    ARG32 R25,12
    S_IADD3_I R26,R22,-1,RZ,ALU
    S_LOP3_R R26,R2,R26,LOP3_AND,ALU
    S_IMAD_I R26,R26,128,R0,ALU
    ADDR R4,R4,R26,4
    ADDR R6,R6,R26,4
    ADDR R8,R8,R1,4
    ADDR R10,R10,R2,4
    ADDR R12,R12,R2,4
    ADDR R14,R14,R2,4
    ADDR R16,R16,R2,4
    S_IMAD_I R26,R1,128,R0,ALU
    ADDR R18,R18,R26,4
    ADDR R20,R20,R1,4
    LOAD R26,R14,0
    LOAD R27,R16,0
    %assign i 0
    %rep 4
        LOAD (R32+i),R18,i*128
        %assign i i+1
    %endrep
.loop:
    LOAD R28,R10,0
    LOAD R29,R12,0
    S_FADD_R R28,R28,R27,ALU
    ; softplus(x) = max(x,0) + log(1+exp(-abs(x))).
    S_FMAX_ABS_R R30,RZ,R28,ALU
    S_FMUL_I R30,R30,0xbfb8aa3b,ALU
    XU MUFU_EX2,R30,R30
    S_FADD_I R43,R30,0x3f800000,ALU
    ; Recover the low part lost in 1+u before converting log2 back to ln.
    S_FADD_I R44,R43,0xbf800000,ALU
    S_FSUB_R R44,R30,R44,ALU
    XU MUFU_RCP,R45,R43
    S_FMUL_R R44,R44,R45,ALU
    XU MUFU_LG2,R30,R43
    S_FFMA_I R30,R30,0x3f317218,R44,ALU
    S_FMAX_R R28,R28,RZ,ALU
    S_FADD_R R28,R28,R30,ALU
    S_FMUL_R R28,R28,R26,ALU
    S_FMUL_I R28,R28,0x3fb8aa3b,ALU
    XU MUFU_EX2,R28,R28
    SIGMOID R29,R30
    S_MOV_I R31,0,ALU
    %assign i 0
    %rep 4
        LOAD (R36+i),R6,i*128
        S_FFMA_R R31,(R36+i),(R32+i),R31,ALU
        %assign i i+1
    %endrep
    REDUCE R31,R40,S_FADD_R
    LOAD R41,R8,0
    S_FMUL_R R31,R31,R28,ALU
    S_FSUB_R R31,R41,R31,ALU
    S_FMUL_R R31,R31,R30,ALU
    S_MOV_I R42,0,ALU
    %assign i 0
    %rep 4
        S_FMUL_R (R32+i),(R32+i),R28,ALU
        S_FFMA_R (R32+i),(R36+i),R31,(R32+i),ALU
        LOAD R41,R4,i*128
        S_FFMA_R R42,R41,(R32+i),R42,ALU
        %assign i i+1
    %endrep
    REDUCE R42,R41,S_FADD_R
    S_FMUL_I R42,R42,0x3db504f3,ALU
    S_ISETP_U32_I CMP_EQ,P0,R0,0,CTRL_YLD(13)
    S_STG_E R20,0,R42,STORE,PRED_P0
    S_NOP READY
    ADDR R4,R4,R22,512
    ADDR R6,R6,R22,512
    ADDR R8,R8,R24,4
    ADDR R10,R10,R23,4
    ADDR R12,R12,R23,4
    ADDR R20,R20,R23,512
    S_IADD3_I R25,R25,-1,RZ,ALU
    S_ISETP_U32_I CMP_NE,P0,R25,0,CTRL_YLD(13)
    S_BRA .loop,PRED_P0
    %assign i 0
    %rep 4
        PUT R18,i*128,(R32+i)
        %assign i i+1
    %endrep
    FINISH
; Softmax top-k with deterministic lower-index tie breaking. The preceding
; batched GEMV produces all router logits on device. Selected logits alone
; determine the renormalized probabilities since the common denominator cancels.
; logits, ids, weights, expert count, selected count, weight scale.
KERNEL k_moe_router_topk_sm86
    SPECIAL R0,SR_LANEID
    SPECIAL R2,SR_CTAID_Y
    PTR R4,0
    PTR R6,1
    PTR R8,2
    ARG32 R10,3
    ARG32 R11,4
    ARG32 R12,5
    S_IMAD_R R14,R2,R10,R0,ALU
    ADDR R4,R4,R14,4
    S_IMAD_R R14,R2,R11,R0,ALU
    ADDR R6,R6,R14,4
    ADDR R8,R8,R14,4
    ; One warp retains up to 512 logits throughout routing. Each register
    ; covers 32 consecutive expert IDs, distributed across the lanes.
    %assign i 0
    %rep 16
        S_IADD3_I R14,R0,32*i,RZ,ALU
        S_ISETP_U32_R CMP_LT,P0,R14,R10,CTRL_YLD(13)
        S_MOV_I (R32+i),0xff800000,ALU
        S_LDG_E (R32+i),R4,128*i,WRITE0,PRED_P0
        S_NOP READY
        %assign i i+1
    %endrep
    S_MOV_I R14,0,ALU
    S_MOV_I R23,0,ALU
.rank:
    S_MOV_I R16,0xff800000,ALU
    %assign i 0
    %rep 16
        S_FMAX_R R16,R16,(R32+i),ALU
        %assign i i+1
    %endrep
    REDUCE R16,R20,S_FMAX_R
    S_MOV_I R17,0x7fffffff,ALU
    ; Reverse the scan so each lane keeps its first equal logit.
    %assign i 15
    %rep 16
        S_FSETP_R CMP_EQ,P0,(R32+i),R16,CTRL_YLD(13)
        S_IADD3_I R17,R0,32*i,RZ,ALU,PRED_P0
        %assign i i-1
    %endrep
    %assign mask 16
    %rep 5
        S_SHFL_BFLY R20,R17,mask,WRITE0
        S_ISETP_U32_R CMP_LT,P0,R20,R17,CTRL_WAIT_YLD(1,13)
        S_MOV_R R17,R20,ALU,PRED_P0
        %assign mask mask/2
    %endrep
    %assign i 0
    %rep 16
        S_IADD3_I R20,R0,32*i,RZ,ALU
        S_ISETP_U32_R CMP_EQ,P0,R20,R17,CTRL_YLD(13)
        S_MOV_I (R32+i),0xff800000,ALU,PRED_P0
        %assign i i+1
    %endrep
    S_ISETP_U32_I CMP_EQ,P0,R14,0,CTRL_YLD(13)
    S_MOV_R R22,R16,ALU,PRED_P0
    S_FSUB_R R16,R16,R22,ALU
    S_FMUL_I R16,R16,0x3fb8aa3b,ALU
    XU MUFU_EX2,R16,R16
    S_FADD_R R23,R23,R16,ALU
    S_ISETP_U32_R CMP_EQ,P0,R14,R0,CTRL_YLD(13)
    S_MOV_R R24,R16,ALU,PRED_P0
    S_MOV_R R25,R17,ALU,PRED_P0
    S_IADD3_I R14,R14,1,RZ,ALU
    S_ISETP_U32_R CMP_LT,P0,R14,R11,CTRL_YLD(13)
    S_BRA .rank,PRED_P0
    S_ISETP_U32_R CMP_GE,P0,R0,R11,CTRL_YLD(13)
    S_EXIT PRED_P0,ALU
    XU MUFU_RCP,R23,R23
    S_FMUL_R R23,R23,R12,ALU
    S_FMUL_R R24,R24,R23,ALU
    PUT R6,0,R25
    PUT R8,0,R24
    FINISH

; Partial split-half RoPE with identical text positions in each MRoPE section.
; x, y, cosine+sine table, width, heads, rotary width, destination start pos.
KERNEL k_rope
    SPECIAL R0,SR_LANEID
    SPECIAL R1,SR_CTAID_X
    SPECIAL R2,SR_CTAID_Y
    PTR R4,0
    PTR R6,1
    PTR R8,2
    ARG32 R10,3
    ARG32 R11,4
    ARG32 R12,5
    ARG32 R13,6
    S_IMAD_R R14,R2,R11,R1,ALU
    S_IMAD_R R14,R14,R10,R0,ALU
    ADDR R4,R4,R14,4
    S_IMAD_R R15,R13,R11,RZ,ALU
    S_IMAD_R R15,R15,R10,R14,ALU
    ADDR R6,R6,R15,4
    S_IMAD_R R14,R2,R12,R0,ALU
    ADDR R8,R8,R14,4
    S_SHF_R_U32_I R13,R12,1,ALU
    S_MOV_R R14,R0,ALU
.rotate:
    S_ISETP_U32_R CMP_GE,P0,R14,R13,CTRL_YLD(13)
    S_BRA .rest,PRED_P0
    ADDR R16,R4,R13,4
    LOAD R20,R4,0
    LOAD R21,R16,0
    LOAD R22,R8,0
    ADDR R18,R8,R13,4
    LOAD R23,R18,0
    S_FMUL_R R24,R21,R23,ALU
    S_FMUL_R R25,R20,R22,ALU
    S_FSUB_R R25,R25,R24,ALU
    S_FMUL_R R24,R21,R22,ALU
    S_FFMA_R R24,R20,R23,R24,ALU
    PUT R6,0,R25
    ADDR R16,R6,R13,4
    PUT R16,0,R24
    S_MOV_I R15,32,ALU
    ADDR R4,R4,R15,4
    ADDR R6,R6,R15,4
    ADDR R8,R8,R15,4
    S_IADD3_I R14,R14,32,RZ,ALU
    S_BRA .rotate
.rest:
    ; Tail starts at the rotary width. Rebase from the current tile.
    S_IADD3_R R15,R12,R0,RZ,ALU
    S_ISUB_R R15,R15,R14,ALU
    ADDR R4,R4,R15,4
    ADDR R6,R6,R15,4
    S_IADD3_R R14,R12,R0,RZ,ALU
.copy:
    S_ISETP_U32_R CMP_GE,P0,R14,R10,CTRL_YLD(13)
    S_EXIT PRED_P0,ALU
    LOAD R20,R4,0
    PUT R6,0,R20
    S_MOV_I R15,32,ALU
    ADDR R4,R4,R15,4
    ADDR R6,R6,R15,4
    S_IADD3_I R14,R14,32,RZ,ALU
    S_BRA .copy
    FINISH

; One warp per query head. Online softmax over the persistent K/V prefix.
; q,k,v,y,Hq,Hkv,log2(Hq/Hkv),start_pos,scale.
%macro ATTENTION 2
KERNEL %1
    SPECIAL R0,SR_LANEID
    SPECIAL R1,SR_CTAID_X
    SPECIAL R2,SR_CTAID_Y
    PTR R4,0
    PTR R6,1
    PTR R8,2
    PTR R10,3
    ARG32 R12,4
    ARG32 R13,5
    ARG32 R14,6                      ; ratio
    ARG32 R15,7
    ARG32 R16,8
    S_IMAD_R R17,R2,R12,R1,ALU
    S_IMAD_I R17,R17,%2,R0,ALU
    ADDR R4,R4,R17,4
    ADDR R10,R10,R17,4
    ; Supported GQA ratios are powers of two.
    S_MOV_R R18,R1,ALU
%%group:
    S_ISETP_U32_I CMP_EQ,P0,R14,1,CTRL_YLD(13)
    S_BRA %%kv,PRED_P0
    S_SHF_R_U32_I R14,R14,1,ALU
    S_SHF_R_U32_I R18,R18,1,ALU
    S_BRA %%group
%%kv:
    S_IMAD_I R18,R18,%2,R0,ALU
    ADDR R6,R6,R18,4
    ADDR R8,R8,R18,4
    S_IADD3_R R15,R15,R2,RZ,ALU
    S_MOV_I R19,0,ALU
    S_MOV_I R20,0xff800000,ALU
    S_MOV_I R21,0,ALU
    %assign i 0
    %rep %2/32
        LOAD (R32+i),R4,128*i
        S_MOV_I (R40+i),0,ALU
        %assign i i+1
    %endrep
%%time:
    S_MOV_I R22,0,ALU
    %assign i 0
    %rep %2/32
        LOAD R23,R6,128*i
        S_FFMA_R R22,R23,(R32+i),R22,ALU
        %assign i i+1
    %endrep
    REDUCE R22,R23,S_FADD_R
    S_FMUL_R R22,R22,R16,ALU
    S_FMAX_R R24,R22,R20,ALU
    S_FSUB_R R20,R20,R24,ALU
    S_FSUB_R R22,R22,R24,ALU
    S_FMUL_I R20,R20,0x3fb8aa3b,ALU
    S_FMUL_I R22,R22,0x3fb8aa3b,ALU
    XU MUFU_EX2,R20,R20
    XU MUFU_EX2,R22,R22
    S_FFMA_R R21,R21,R20,R22,ALU
    %assign i 0
    %rep %2/32
        LOAD R23,R8,128*i
        S_FMUL_R (R40+i),(R40+i),R20,ALU
        S_FFMA_R (R40+i),R23,R22,(R40+i),ALU
        %assign i i+1
    %endrep
    S_MOV_R R20,R24,ALU
    ADDR R6,R6,R13,%2*4
    ADDR R8,R8,R13,%2*4
    S_IADD3_I R19,R19,1,RZ,ALU
    S_ISETP_U32_R CMP_LE,P0,R19,R15,CTRL_YLD(13)
    S_BRA %%time,PRED_P0
    XU MUFU_RCP,R21,R21
    %assign i 0
    %rep %2/32
        S_FMUL_R (R40+i),(R40+i),R21,ALU
        PUT R10,128*i,(R40+i)
        %assign i i+1
    %endrep
    FINISH
%endmacro
ATTENTION k_attn128,128
ATTENTION k_attn256,256
; First reduce 256 logits per warp, then reduce the winning value/id pairs.
; Strict comparisons and explicit ID comparisons resolve equal values.
%macro ARGMAX 2
KERNEL %1
    SPECIAL R0,SR_LANEID
    SPECIAL R1,SR_CTAID_X
    PTR R4,0
    PTR R6,1
    ARG32 R8,2
    S_MOV_I R10,0xff800000,ALU
    S_MOV_I R11,0x7fffffff,ALU
    %if %2
        S_MOV_R R12,R0,ALU
        S_MOV_R R13,R8,ALU
    %else
        S_IMAD_I R12,R1,256,R0,ALU
        S_IMAD_I R13,R1,256,RZ,ALU
        S_IADD3_I R13,R13,256,RZ,ALU
    %endif
%%scan:
    S_ISETP_U32_R CMP_LT,P0,R12,R8,CTRL_YLD(13)
    %if %2
        ADDR R14,R4,R12,8
        S_LDG_E_64 R16,R14,0,WRITE0,PRED_P0
    %else
        ADDR R14,R4,R12,4
        S_MOV_R R17,R12,ALU
        S_LDG_E R16,R14,0,WRITE0,PRED_P0
    %endif
    S_NOP READY
    S_MOV_I R16,0xff800000,ALU,PRED_NP0
    S_MOV_I R17,0x7fffffff,ALU,PRED_NP0
    ; In each lane candidate groups appear in increasing ID order.
    S_FSETP_R CMP_GT,P1,R16,R10,CTRL_YLD(13)
    S_MOV_R R10,R16,ALU,PRED_P1
    S_MOV_R R11,R17,ALU,PRED_P1
    S_IADD3_I R12,R12,32,RZ,ALU
    ; Compare a uniform loop bound so every lane reaches the reduction.
    S_ISUB_R R18,R12,R0,ALU
    S_ISETP_U32_R CMP_LT,P1,R18,R13,CTRL_YLD(13)
    S_BRA %%scan,PRED_P1
    %assign i 16
    %rep 5
        S_SHFL_BFLY R16,R10,i,WRITE0
        S_NOP READY
        S_SHFL_BFLY R17,R11,i,WRITE0
        S_NOP READY
        S_FSETP_R CMP_EQ,P0,R16,R10,CTRL_YLD(13)
        S_ISETP_U32_R CMP_LT,P1,R17,R11,CTRL_YLD(13)
        S_MOV_R R18,R11,ALU
        S_MOV_R R18,R17,ALU,PRED_P1
        S_MOV_R R11,R18,ALU,PRED_P0
        S_FSETP_R CMP_GT,P0,R16,R10,CTRL_YLD(13)
        S_MOV_R R11,R17,ALU,PRED_P0
        S_MOV_R R10,R16,ALU,PRED_P0
        %assign i i/2
    %endrep
    S_ISETP_U32_I CMP_NE,P0,R0,0,CTRL_YLD(13)
    S_EXIT PRED_P0,ALU
    %if %2
        PUT R6,0,R11
    %else
        ADDR R6,R6,R1,8
        PUT R6,0,R10
        PUT R6,4,R11
    %endif
    FINISH
%endmacro
ARGMAX k_argmax_tiles,0
ARGMAX k_argmax_token,1
%define F32_127 0x42fe0000
%define F32_INV_127 0x3c010204
%define F32_EIGHTH 0x3e000000
%include "kernels_decode.asm"
%include "kernels_prefill.asm"
%include "kernels_attention.asm"

; Read-only phase 07 kernels share the quantization and IMMA parameter layout.
%macro KERNEL_ALIGN 0
    %rep ((256-(($-$$) % 256)) % 256)/16
        S_NOP CTRL_YLD(0)
    %endrep
%endmacro
%define S_PAD_256
global k_gemm_imma_16x16_sk4_q8_0
global k_quant_q8_batch,k_gemm_imma_q8_0,k_gemm_imma_64x128_q8_0
%include "q8_imma.inc"
%undef S_PAD_256
%define S_Q4K_PAD_256
%define LOP3_NOTA_AND_B 0x0c
global k_quant_q8_1_vec,k_matvec_q6_k_q8_1
%include "decode_quant.inc"
%include "kernels_dp4a.asm"
%undef S_Q4K_PAD_256
%ifdef PROFILE_QMD
KERNEL k_profile_marker
    FINISH
%endif
%define AR_PREFILL_FLAGS_OFF 0x00180000
%define AR_SLOT0_OFF 0x00200000
%define AR_SLOT1_OFF 0x00800000
%include "kernels_tp.asm"
sass_end:
