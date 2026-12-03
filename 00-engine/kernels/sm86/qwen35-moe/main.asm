bits 64
default rel
%define CHUNK 512
%include "nvrm_consts.inc"
extern gpu_init,gpu_init_multi,gpu_set_rank,gpu_enable_p2p
extern gpu_alloc,gpu_fill_qmd_base,gpu_submit_compute,gpu_wait_u64,gpu_dma_copy
extern g_ar_cpu,g_ar_va,g_ar_sys_va,g_ar_sys_s0,g_ar_sys_s1,g_ar_p2p_va,g_ar_p2p_active
extern k_allreduce_f32_sm80,k_moe_slice_slots_sm80,k_moe_scatter_sum_sm80,k_argmax_p2_tp_sm80
extern k_allreduce_prefill_sm80,k_allreduce_norm_quant256_sm80,k_moe_gate_up_dp4a_topk_tp,k_allreduce_norm_quant256_p2p_sm80,k_allreduce_prefill_p2p_sm80,k_allreduce_prefill_hier_sm80
extern sys_openat_ro,sys_close,sys_fstat,sys_mmap_file,sys_write_all
extern write_f64_2dp,parse_f32,exp_f64
extern sys_write_str,sys_print_u64,str_eq,str_len,parse_u64,sys_clock_ns
extern sass_begin,sass_end
%ifdef PROFILE_QMD
extern k_profile_marker
%endif
%macro DECLARE_TYPES 1
extern %1 %+ _f32,%1 %+ _f16,%1 %+ _q8,%1 %+ _q4k,%1 %+ _q5k,%1 %+ _q6k
%endmacro
DECLARE_TYPES k_gemv
DECLARE_TYPES k_embed
DECLARE_TYPES k_moe_expert_gate_up_swiglu
DECLARE_TYPES k_moe_expert_down_accum
extern k_argmax_tiles,k_argmax_token,k_l2_128,k_norm,k_add,k_swiglu,k_attn_gate,k_shared_gate,k_conv4,k_delta128
extern k_moe_router_topk_sm86,k_rope,k_attn128,k_attn256
extern k_embed_q8_fast,k_gemv_q8_1w,k_gemv_q8_4w,k_gemv_q8_swiglu_1w,k_gemv_q8_swiglu_4w
extern k_gemv_q4k_1w,k_moe_gate_up_swiglu_q4k,k_moe_down_q5k_accum,k_moe_down_q4k_accum,k_gemv_q6k_1w,k_gemv_f32_4w
extern k_rmsnorm_256,k_conv4_l2_fused,k_delta128_fast,k_rmsnorm_swiglu_heads
extern k_quant_q8_1_vec,k_matvec_q6_k_q8_1,k_moe_gate_up_dp4a,k_moe_gate_up_dp4a_softmax
extern k_flash256_half
extern k_gemv_q8_planar
extern k_shared_gu_q8_dp4a
extern k_router_rank256,k_router_gemv2048
%ifdef GA100_FUSE_DECODE
extern k_rmsnorm_swiglu_heads_q8,k_attn_gate_256_half_q8
extern k_router_shared_gu_2048,k_moe_gate_up_dp4a_topk,k_moe_down_q5k_shared512,k_moe_down_q5k_shared512_tp
%endif
extern k_gemv_q8_dp4a,k_norm_quant256
extern k_qk_norm_rope_kv_half,k_attn_gate_128_half,k_attn_gate_256_half,k_attn_gate_256_prefill_half
extern k_qk_norm_rope_kv,k_attn_gate_128,k_attn_gate_256
extern k_argmax_fast_p1,k_argmax_fast_p2,k_vec_add_128,k_moe_router_topk_256
extern k_gemm_imma_16x16_sk4_q8_0
extern k_q8_planar
extern k_quant_q8_batch,k_gemm_imma_q8_0,k_gemm_imma_64x128_q8_0
extern k_gemm_q8_0_hmma_sm86,k_gemm_f32_hmma_sm86
extern k_attn_gate_256_stripes,k_attn_merge_stripes
extern k_moe_bucket_512,k_moe_grouped_q4k_hmma,k_moe_grouped_q5k_hmma,k_moe_grouped_q4k_down_hmma,k_moe_scatter_add
extern k_moe_bucket_p1_cnt,k_moe_bucket_p2_scan,k_moe_bucket_p3_scatter
extern k_delta_gates_precompute,k_delta128_prefill,k_attn_gate_256_prefill
section .rodata
usage: db 'qwen35 -m MODEL (--gpu N | --gpus A,B,... [--p2p] [--ar-bf16]) [-p TEXT | --chat | --token ID | --input-ids FILE] [-n COUNT]',10
    db '  [--raw] [--no-think] [--tokens] [--max-seq N] [--kv-fp16 | --kv-fp32]',10
    db '  [--prefill-chunk N] [--prefill-imma | --prefill-hmma]',10
    db '  [--temp T] [--top-k K] [--top-p P] [--seed N] [--repeat-penalty R]',10
    db '  [--inspect | --upload | --tokenize | --detokenize | --dump-logits | --bench]',10,0
hmma_opt: db '--prefill-hmma',0
imma_opt: db '--prefill-imma',0
temp_opt: db '--temp',0
topk_opt: db '--top-k',0
topp_opt: db '--top-p',0
seed_opt: db '--seed',0
repeat_opt: db '--repeat-penalty',0
half_opt: db '--kv-fp16',0
single_opt: db '--kv-fp32',0
m_opt: db '-m',0
model_opt: db '--model',0
serve_abi_opt: db '--serve-abi',0
gpu_opt: db '--gpu',0
gpus_opt: db '--gpus',0
p2p_opt: db '--p2p',0
ar_fp16_opt: db '--ar-fp16',0
ar_bf16_opt: db '--ar-bf16',0
inspect_opt: db '--inspect',0
upload_opt: db '--upload',0
uploaded: db 'VRAM upload complete',10,0
tensor_msg: db 'tensor count = ',0
token_opt: db '--token',0
chunk_opt: db '--prefill-chunk',0
max_opt: db '--max-seq',0
count_opt: db '-n',0
chat_opt: db '--chat',0
raw_opt: db '--raw',0
prompt_opt: db '-p',0
nothink_opt: db '--no-think',0
detok_opt: db '--detokenize',0
tokenize_opt: db '--tokenize',0
input_ids_opt: db '--input-ids',0
dump_opt: db '--dump-logits',0
bench_opt: db '--bench',0
ids_opt: db '--tokens',0
newline: db 10,0
section .bss
model_path: resq 1
inspect: resb 1
device: resd 1
gpu_indices: resd MAX_TP
tp_count: resd 1
tp_shift: resd 1
cur_rank: resd 1
want_p2p: resb 1
ar_fp16: resb 1
kv_half: resb 1
use_imma: resb 1
first_id: resd 1
token_mode: resb 1
serve_abi_mode: resb 1
gen_count: resq 1
section .text
global _start
_start:
    mov byte [use_imma],1
    mov byte [kv_half],1
    mov dword [device],-1
    mov dword [tp_count],1
    mov dword [tp_shift],0
    mov dword [cur_rank],0
    mov byte [want_p2p],0
    mov byte [ar_fp16],0
    mov qword [max_seq],4096
    mov qword [gen_count],32
    mov qword [prompt_text],prompt_default
    pop r15
    dec r15
    lea r14,[rsp+8]
.options:
    test r15,r15
    jz .run
    mov r13,[r14]
    add r14,8
    dec r15
%macro OPTION 2
    mov rdi,r13
    lea rsi,[%1]
    call str_eq
    test eax,eax
    jnz %2
%endmacro
    OPTION hmma_opt,.hmma
    OPTION imma_opt,.imma
    OPTION temp_opt,.temp
    OPTION topk_opt,.topk
    OPTION topp_opt,.topp
    OPTION seed_opt,.seed
    OPTION repeat_opt,.penalty
    OPTION half_opt,.half
    OPTION single_opt,.single
    OPTION m_opt,.model
    OPTION model_opt,.model
    OPTION serve_abi_opt,.serve_abi
    OPTION gpu_opt,.gpu
    OPTION gpus_opt,.gpus
    OPTION p2p_opt,.p2p
    OPTION ar_fp16_opt,.ar_fp16
    OPTION ar_bf16_opt,.ar_fp16
    OPTION inspect_opt,.inspect
    OPTION upload_opt,.upload
    OPTION token_opt,.token
    OPTION max_opt,.max
    OPTION chunk_opt,.chunk
    OPTION count_opt,.count
    OPTION prompt_opt,.prompt
    OPTION chat_opt,.chat
    OPTION raw_opt,.raw
    OPTION nothink_opt,.nothink
    OPTION tokenize_opt,.tokenize
    OPTION detok_opt,.detokenize
    OPTION ids_opt,.ids
    OPTION bench_opt,.bench
    OPTION dump_opt,.dump
    OPTION input_ids_opt,.input_ids
    jmp usage_error
.hmma:
    mov byte [use_imma],0
    jmp .options
.imma:
    mov byte [use_imma],1
    jmp .options
.temp:
    call sampling_decimal
    movss [temperature],xmm0
    jmp .options
.topk:
    call next_option
    call number
    mov [sample_k],eax
    jmp .options
.topp:
    call sampling_decimal
    ucomiss xmm0,[one]
    ja usage_error
    movss [sample_p],xmm0
    jmp .options
.penalty:
    call sampling_decimal
    movd eax,xmm0
    test eax,eax
    jz usage_error
    movss [repeat_penalty],xmm0
    jmp .options
.seed:
    call next_option
    mov r8d,0xffffffff
    call number_limited
    inc rax
    mov [rng_state],rax
    jmp .options
.half:
    mov byte [kv_half],1
    jmp .options
.single:
    mov byte [kv_half],0
    jmp .options
.input_ids:
    call next_option
    mov [ids_file],rdi
    jmp .options
.dump:
    mov byte [dump_mode],1
    jmp .options
.bench:
    mov byte [bench_mode],1
    jmp .options
.prompt:
    call next_option
    mov [prompt_text],rdi
    jmp .options
.chat:
    mov byte [chat_mode],1
    jmp .options
.raw:
    mov byte [raw_mode],1
    jmp .options
.nothink:
    mov byte [no_think],1
    jmp .options
.detokenize:
    mov byte [encode_mode],2
    jmp .options
.tokenize:
    mov byte [encode_mode],1
    jmp .options
.ids:
    mov byte [show_ids],1
    jmp .options
.token:
    call next_option
    call number
    mov [first_id],eax
    mov byte [token_mode],1
    jmp .options
.chunk:
    call next_option
    call number
    test eax,eax
    jz usage_error
    cmp eax,CHUNK
    ja usage_error
    mov [prefill_limit],rax
    jmp .options
.max:
    call next_option
    call number
    mov [max_seq],rax
    jmp .options
.count:
    call next_option
    call number
    mov [gen_count],rax
    jmp .options
.model:
    call next_option
    mov [model_path],rdi
    jmp .options
.serve_abi:
    mov byte [serve_abi_mode],1
    jmp .options
.gpu:
    call next_option
    call number
    mov [device],eax
    mov [gpu_indices],eax
    mov dword [tp_count],1
    mov dword [tp_shift],0
    jmp .options
.p2p:
    mov byte [want_p2p],1
    jmp .options
.ar_fp16:
    mov byte [ar_fp16],1
    jmp .options
.gpus:
    call next_option
    mov rsi,rdi
    xor ecx,ecx
.gpus_tok:
    cmp ecx,MAX_TP
    jae usage_error
    xor eax,eax
    xor edx,edx
.gpus_dig:
    movzx r8d,byte [rsi]
    cmp r8b,'0'
    jb .gpus_sep
    cmp r8b,'9'
    ja .gpus_sep
    sub r8d,'0'
    imul eax,eax,10
    add eax,r8d
    mov edx,1
    inc rsi
    jmp .gpus_dig
.gpus_sep:
    test edx,edx
    jz usage_error
    cmp eax,64
    jae usage_error
    mov [gpu_indices+rcx*4],eax
    inc ecx
    cmp byte [rsi],','
    jne .gpus_end
    inc rsi
    jmp .gpus_tok
.gpus_end:
    cmp byte [rsi],0
    jne usage_error
    test ecx,ecx
    jz usage_error
    lea edx,[rcx-1]
    test ecx,edx
    jnz usage_error                 ; TP must be power of 2 (1, 2, 4, 8)
    mov [tp_count],ecx
    bsf eax,ecx
    mov [tp_shift],eax
    mov eax,[gpu_indices]
    mov [device],eax
    jmp .options
.inspect:
    mov byte [inspect],1
    jmp .options
.upload:
    mov byte [inspect],2
    jmp .options
.run:
    mov rdi,[model_path]
    test rdi,rdi
    jz usage_error
    call gg_open
    cmp byte [inspect],1
    jne .configure
    call graph_init
    lea rdi,[tensor_msg]
    call sys_write_str
    mov rdi,[tensor_count]
    call sys_print_u64
    lea rdi,[newline]
    call sys_write_str
    jmp success
.configure:
    cmp byte [encode_mode],0
    je .inference
    call tokenizer_init
    cmp byte [encode_mode],2
    je detokenize_only
    jmp tokenize_only
.inference:
    call graph_init
    call tokenizer_init
    mov edi,[device]
    cmp edi,-1
    jne .dev_ok
    cmp byte [serve_abi_mode],0
    je usage_error
    xor edi,edi
    mov [device],edi
    mov [gpu_indices],edi
    mov dword [tp_count],1
    mov dword [tp_shift],0
.dev_ok:
    cmp edi,64
    jae usage_error
    call device_init
    cmp byte [inspect],2
    jne .allocate
    lea rdi,[uploaded]
    call sys_write_str
    jmp success
.allocate:
    call init_sampling
    call graph_alloc
    cmp byte [dump_mode],1
    je dump_logits
    cmp byte [bench_mode],1
    je benchmark
    cmp byte [serve_abi_mode],1
    je serve_abi_loop
    cmp byte [chat_mode],1
    je chat_loop
    cmp byte [token_mode],1
    je .numbers
    call run_turn
    jmp success
.numbers:
    cmp dword [temperature],0
    jne sample_numbers
    mov r15,[gen_count]
.generate:
    test r15,r15
    jz success
    mov edi,[first_id]
    call decode_step_and_head
    mov [first_id],eax
    mov edi,eax
    call sys_print_u64
    lea rdi,[newline]
    call sys_write_str
    dec r15
    jmp .generate
success:
    xor edi,edi
    mov eax,231
    syscall
next_option:
    test r15,r15
    jz usage_error
    mov rdi,[r14]
    add r14,8
    dec r15
    ret
number:
    mov r8d,0x7fffffff
number_limited:
    xor eax,eax
    cmp byte [rdi],0
    je usage_error
.digit:
    movzx ecx,byte [rdi]
    test ecx,ecx
    jz .done
    sub ecx,'0'
    cmp ecx,9
    ja usage_error
    imul rax,rax,10
    add rax,rcx
    cmp rax,r8
    ja usage_error
    inc rdi
    jmp .digit
.done:
    ret
usage_error:
    lea rdi,[usage]
fatal:
    call sys_write_str
    mov edi,1
    mov eax,231
    syscall
%include "gguf_qwen35.asm"
%include "host_device.asm"
%include "host_graph.asm"
%include "host_tokenizer.asm"
%include "host_chat.asm"
%include "host_sampling.asm"
%include "serve_abi.inc"
