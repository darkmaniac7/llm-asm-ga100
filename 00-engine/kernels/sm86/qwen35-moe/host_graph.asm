%define MAX_WIDTH 32768
section .rodata
recurrent_key: db 'attention.recurrent_layers',0
one: dd 1.0
state_err: db 'Unsupported model geometry or tensor',10,0
seq_err: db 'Maximum sequence length exceeded',10,0
emb_name: db 'token_embd.weight',0
lm_name: db 'output.weight',0
final_norm_name: db 'output_norm.weight',0
%macro TABLE 1
    dq %1 %+ _f32,%1 %+ _f16,0,0,0,0,0,0,%1 %+ _q8,0,0,0
    dq %1 %+ _q4k,%1 %+ _q5k,%1 %+ _q6k
%endmacro
gemv_types: TABLE k_gemv
embed_types: TABLE k_embed
expert_gate_up_types: TABLE k_moe_expert_gate_up_swiglu
expert_down_types: TABLE k_moe_expert_down_accum
section .bss
nlayer: resq 1
nlinear: resq 1
interval: resq 1
recurrent_flags: resq 1
dim: resq 1
nhead: resq 1
nkv: resq 1
gqa_shift: resq 1
hdim: resq 1
rope_dim: resq 1
theta: resq 1
epsilon: resq 1
hkey: resq 1
hvalue: resq 1
experts: resq 1
topk: resq 1
qwidth: resq 1
kvwidth: resq 1
keywidth: resq 1
valuewidth: resq 1
convwidth: resq 1
vocab: resq 1
ffwidth: resq 1
sharedwidth: resq 1
expert_scale: resq 1
embed: resq 1
lm_head: resq 1
final_norm: resq 1
max_seq: resq 1
position: resq 1
batch: resq 1
keybuf: resb 128
layers: resq 64*40
ssm_bytes: resq 1
conv_bytes: resq 1
kv_bytes: resq 1
temp: resq 1
; Multi-GPU Tensor-Parallel + Slot-Parallel MoE geometry
full_hkey: resq 1
full_hvalue: resq 1
full_nhead: resq 1
full_nkv: resq 1
full_qwidth: resq 1
full_kvwidth: resq 1
full_keywidth: resq 1
full_valuewidth: resq 1
full_convwidth: resq 1
full_vocab: resq 1
full_topk: resq 1
dn_groups: resq 1
vocab_local: resq 1
topk_local: resq 1
topk_local_shift: resd 1
alignb 8
imma_total_bytes: resq 1
sharded_weight_bytes: resq 1
active_sids: resq 1
active_sprob: resq 1
active_topk: resq 1
lm_head_tied: resb 1
attn_norm_fused: resb 1
final_norm_fused: resb 1
alignb 8
lm_head_copy: resb tensor_size
route_deferred: resd 1
%ifdef GA100_FUSE_DECODE
shared_gu_done: resd 1
%endif
alignb 8
decode_q_input: resq 1
imma_input: resq 1
kv_at: resq 1
rope_freq: resd 256
alignb 64
rope_host: resd CHUNK*256
section .text
bad_shape:
    lea rdi,[state_err]
    jmp fatal
; Append a null-terminated string. Leave RDI on the terminating byte.
append_str:
    lodsb
    stosb
    test al,al
    jnz append_str
    dec rdi
    ret
; Read architecture-specific U32 or F32 scalar metadata, default zero.
parameter_address:
    push rdi
    lea rdi,[key_arch]
    call gg_meta
    mov rcx,[rax+4]
    lea rsi,[rax+12]
    lea rdi,[keybuf]
    rep movsb
    mov al,'.'
    stosb
    pop rsi
    call append_str
    lea rdi,[keybuf]
    jmp gg_meta
parameter:
    call parameter_address
    test rax,rax
    jz .done
    mov ecx,[rax]
    cmp ecx,4
    je .load
    cmp ecx,6
    jne bad_shape
.load:
    mov eax,[rax+4]
.done:
    ret
%macro PARAM 2
section .rodata
%%key: db %2,0
section .text
    lea rdi,[%%key]
    call parameter
    mov [%1],rax
%endmacro
%macro RANGE 3
    cmp qword [%1],%2
    jb bad_shape
    cmp qword [%1],%3
    ja bad_shape
%endmacro
%macro REQUIRED 2
    lea rdi,[%2]
    call gg_tensor
    test rax,rax
    jz bad_shape
    mov [%1],rax
%endmacro
graph_init:
    PARAM nlayer,'block_count'
    PARAM interval,'full_attention_interval'
    cmp qword [interval],0
    jne .interval
    mov qword [interval],4
.interval:
    lea rdi,[recurrent_key]
    call parameter_address
    mov [recurrent_flags],rax
    test rax,rax
    jz .schedule
    cmp dword [rax],9
    jne bad_shape
    cmp dword [rax+4],7
    jne bad_shape
    mov rcx,[rax+8]
    cmp rcx,[nlayer]
    jb bad_shape
.schedule:
    PARAM dim,'embedding_length'
    PARAM nhead,'attention.head_count'
    PARAM nkv,'attention.head_count_kv'
    PARAM hdim,'attention.key_length'
    PARAM rope_dim,'rope.dimension_count'
    PARAM theta,'rope.freq_base'
    PARAM epsilon,'attention.layer_norm_rms_epsilon'
    PARAM hkey,'ssm.group_count'
    PARAM hvalue,'ssm.time_step_rank'
    PARAM experts,'expert_count'
    PARAM topk,'expert_used_count'
    PARAM expert_scale,'expert_weights_scale'
    cmp dword [expert_scale],0
    jne .scale
    mov dword [expert_scale],0x3f800000
.scale:
    cmp qword [experts],0
    jne .expert_width
    PARAM ffwidth,'feed_forward_length'
    jmp .ff_size
.expert_width:
    PARAM ffwidth,'expert_feed_forward_length'
    PARAM sharedwidth,'expert_shared_feed_forward_length'
    RANGE sharedwidth,32,MAX_WIDTH
    test byte [sharedwidth],31
    jnz bad_shape
.ff_size:
    RANGE ffwidth,32,MAX_WIDTH
    test byte [ffwidth],31
    jnz bad_shape
    PARAM temp,'ssm.state_size'
    RANGE temp,128,128
    PARAM temp,'ssm.conv_kernel'
    RANGE temp,4,4
    RANGE nlayer,1,64
    RANGE dim,32,4096
    RANGE nhead,1,64
    RANGE nkv,1,64
    RANGE hkey,1,32
    RANGE hvalue,1,64
    RANGE rope_dim,2,256
    RANGE max_seq,1,65536
    test byte [dim],31
    jnz bad_shape
    test byte [rope_dim],1
    jnz bad_shape
    RANGE experts,0,512
    RANGE topk,0,16
    mov rax,[experts]
    cmp rax,[topk]
    jb bad_shape
    test rax,rax
    jnz .has_experts
    cmp qword [topk],0
    jne bad_shape
    jmp .dense
.has_experts:
    mov rax,[topk]
    imul rax,[dim]
    cmp rax,MAX_WIDTH
    ja bad_shape
    mov rax,[topk]
    imul rax,[ffwidth]
    cmp rax,MAX_WIDTH
    ja bad_shape
    cmp qword [topk],0
    je bad_shape
.dense:
    cmp qword [hdim],128
    je .hdim
    cmp qword [hdim],256
    jne bad_shape
.hdim:
    mov rax,[hdim]
    cmp rax,[rope_dim]
    jb bad_shape
    imul rax,[nhead]
    cmp rax,MAX_WIDTH/2
    ja bad_shape
    mov [qwidth],rax
    mov rax,[hdim]
    imul rax,[nkv]
    mov [kvwidth],rax
    imul rax,[max_seq]
    shl rax,2
    mov cl,[kv_half]
    shr rax,cl
    mov [kv_bytes],rax
    mov rax,[hkey]
    lea rcx,[rax-1]
    test rax,rcx
    jnz bad_shape
    shl rax,7
    mov [keywidth],rax
    mov rcx,[hvalue]
    shl rcx,7
    mov [valuewidth],rcx
    lea rax,[rcx+rax*2]
    mov [convwidth],rax
    imul rax,12
    mov [conv_bytes],rax
    shl rcx,9
    mov [ssm_bytes],rcx
    mov rax,[nhead]
    xor edx,edx
    div qword [nkv]
    test rdx,rdx
    jnz bad_shape
    lea rcx,[rax-1]
    test rax,rcx
    jnz bad_shape
    bsf rax,rax
    mov [gqa_shift],rax
    REQUIRED embed,emb_name
    mov ecx,[rax+tensor.n]
    mov [vocab],rcx
    cmp ecx,262144
    ja bad_shape
    mov byte [lm_head_tied],0
    lea rdi,[lm_name]
    call gg_tensor
    test rax,rax
    jnz .lm_own
    mov rsi,[embed]
    lea rdi,[lm_head_copy]
    mov ecx,tensor_size
    rep movsb
    lea rax,[lm_head_copy]
    mov byte [lm_head_tied],1
.lm_own:
    mov [lm_head],rax
    REQUIRED final_norm,final_norm_name
%macro SHAPE 4-5 0
    mov rdi,%1
    test rdi,rdi
    jz bad_shape
    mov rax,%2
    cmp [rdi+tensor.k],eax
    jne bad_shape
    mov rax,%3
    cmp [rdi+tensor.n],eax
    jne bad_shape
    mov rax,%4
    cmp [rdi+tensor.experts],eax
    jne bad_shape
    mov eax,[rdi+tensor.type]
    %if %5
        test eax,eax
        jnz bad_shape
    %else
        cmp qword [gemv_types+rax*8],0
        je bad_shape
    %endif
%endmacro
    SHAPE [embed],[dim],[vocab],1
    SHAPE [lm_head],[dim],[vocab],1
    SHAPE [final_norm],[dim],1,1,1
    xor r12d,r12d
    lea r13,[layers]
.layer:
    lea rdi,[keybuf]
    mov dword [rdi],'blk.'
    add rdi,4
    mov eax,r12d
    cmp eax,10
    jb .digit
    xor edx,edx
    mov ecx,10
    div ecx
    add al,'0'
    stosb
    mov eax,edx
.digit:
    add al,'0'
    stosb
    mov al,'.'
    stosb
    mov r14,rdi
    %assign field 0
%macro FIELD 2
    %xdefine %1 (8*field)
    %assign field field+1
section .rodata
%%name: db %2,0
section .text
    mov rdi,r14
    lea rsi,[%%name]
    call append_str
    lea rdi,[keybuf]
    call gg_tensor
    mov [r13+%1],rax
%endmacro
    FIELD AN,'attn_norm.weight'
    FIELD PN,'post_attention_norm.weight'
    FIELD QKV,'attn_qkv.weight'
    FIELD Z,'attn_gate.weight'
    FIELD ALPHA,'ssm_alpha.weight'
    FIELD BETA,'ssm_beta.weight'
    FIELD CONV,'ssm_conv1d.weight'
    FIELD ACOEF,'ssm_a'
    FIELD DT,'ssm_dt.bias'
    FIELD SN,'ssm_norm.weight'
    FIELD SO,'ssm_out.weight'
    FIELD WQ,'attn_q.weight'
    FIELD WK,'attn_k.weight'
    FIELD WV,'attn_v.weight'
    FIELD WO,'attn_output.weight'
    FIELD QN,'attn_q_norm.weight'
    FIELD KN,'attn_k_norm.weight'
    FIELD DG,'ffn_gate.weight'
    FIELD DU,'ffn_up.weight'
    FIELD DDW,'ffn_down.weight'
    FIELD ROUTER,'ffn_gate_inp.weight'
    FIELD EG,'ffn_gate_exps.weight'
    FIELD EU,'ffn_up_exps.weight'
    FIELD ED,'ffn_down_exps.weight'
    FIELD SG,'ffn_gate_shexp.weight'
    FIELD SU,'ffn_up_shexp.weight'
    FIELD SD,'ffn_down_shexp.weight'
    FIELD SROUTER,'ffn_gate_inp_shexp.weight'
    mov rcx,[recurrent_flags]
    test rcx,rcx
    jz .interval_flag
    movzx edx,byte [rcx+r12+16]
    jmp .validate_flag
.interval_flag:
    lea rax,[r12+1]
    xor edx,edx
    div qword [interval]
.validate_flag:
    test edx,edx
    setnz al
    cmp qword [r13+QKV],0
    setne cl
    cmp al,cl
    jne bad_shape
    movzx eax,al
    add [nlinear],rax
    SHAPE [r13+AN],[dim],1,1,1
    SHAPE [r13+PN],[dim],1,1,1
    cmp qword [r13+QKV],0
    je .full_shapes
    SHAPE [r13+QKV],[dim],[convwidth],1
    SHAPE [r13+Z],[dim],[valuewidth],1
    SHAPE [r13+ALPHA],[dim],[hvalue],1
    SHAPE [r13+BETA],[dim],[hvalue],1
    SHAPE [r13+CONV],4,[convwidth],1,1
    SHAPE [r13+ACOEF],[hvalue],1,1,1
    SHAPE [r13+DT],[hvalue],1,1,1
    SHAPE [r13+SN],128,1,1,1
    SHAPE [r13+SO],[valuewidth],[dim],1
    jmp .ff_shapes
.full_shapes:
    mov rcx,[qwidth]
    add rcx,rcx
    SHAPE [r13+WQ],[dim],rcx,1
    SHAPE [r13+WK],[dim],[kvwidth],1
    SHAPE [r13+WV],[dim],[kvwidth],1
    SHAPE [r13+WO],[qwidth],[dim],1
    SHAPE [r13+QN],[hdim],1,1,1
    SHAPE [r13+KN],[hdim],1,1,1
.ff_shapes:
    cmp qword [experts],0
    je .ff_dense
    SHAPE [r13+ROUTER],[dim],[experts],1
    SHAPE [r13+EG],[dim],[ffwidth],[experts]
    SHAPE [r13+EU],[dim],[ffwidth],[experts]
    SHAPE [r13+ED],[ffwidth],[dim],[experts]
    SHAPE [r13+SG],[dim],[sharedwidth],1
    SHAPE [r13+SU],[dim],[sharedwidth],1
    SHAPE [r13+SD],[sharedwidth],[dim],1
    SHAPE [r13+SROUTER],[dim],1,1
    jmp .checked
.ff_dense:
    SHAPE [r13+DG],[dim],[ffwidth],1
    SHAPE [r13+DU],[dim],[ffwidth],1
    SHAPE [r13+DDW],[ffwidth],[dim],1
.checked:
    add r13,320
    inc r12
    cmp r12,[nlayer]
    jb .layer
    jmp tp_plan_sharding

; Compute per-rank sharded dimensions, tensor shard kinds, and packed offsets for TP > 1.
tp_plan_sharding:
    mov rax,[hkey]
    mov [full_hkey],rax
    mov rax,[hvalue]
    mov [full_hvalue],rax
    mov rax,[nhead]
    mov [full_nhead],rax
    mov rax,[nkv]
    mov [full_nkv],rax
    mov rax,[qwidth]
    mov [full_qwidth],rax
    mov rax,[kvwidth]
    mov [full_kvwidth],rax
    mov rax,[keywidth]
    mov [full_keywidth],rax
    mov rax,[valuewidth]
    mov [full_valuewidth],rax
    mov rax,[convwidth]
    mov [full_convwidth],rax
    mov rax,[vocab]
    mov [full_vocab],rax
    mov [vocab_local],rax
    mov rax,[topk]
    mov [full_topk],rax
    mov [topk_local],rax
    mov qword [dn_groups],1
    mov qword [imma_total_bytes],0
    mov ecx,[tp_count]
    cmp ecx,1
    jbe .done

    ; Validate divisibility for TP = 2, 4, 8
    mov rax,[full_hkey]
    xor edx,edx
    div rcx
    test rax,rax
    jz bad_shape
    test rdx,rdx
    jnz bad_shape
    mov [hkey],rax

    mov rax,[full_hvalue]
    xor edx,edx
    div qword [full_hkey]
    test rax,rax
    jz bad_shape
    test rdx,rdx
    jnz bad_shape
    mov [dn_groups],rax             ; G = full_hvalue / full_hkey (e.g. 2)

    mov rax,[full_hvalue]
    xor edx,edx
    div rcx
    test rax,rax
    jz bad_shape
    test rdx,rdx
    jnz bad_shape
    mov [hvalue],rax

    ; Local DeltaNet widths & state sizes
    mov rax,[hkey]
    shl rax,7
    mov [keywidth],rax
    mov rdx,[hvalue]
    shl rdx,7
    mov [valuewidth],rdx
    lea rax,[rdx+rax*2]
    mov [convwidth],rax
    imul rax,12
    mov [conv_bytes],rax
    shl rdx,9
    mov [ssm_bytes],rdx

    ; Local Full-Attention widths, nkv, gqa_shift, kv_bytes
    mov rax,[full_nhead]
    xor edx,edx
    div rcx
    test rax,rax
    jz bad_shape
    test rdx,rdx
    jnz bad_shape
    mov [nhead],rax
    imul rax,[hdim]
    mov [qwidth],rax

    mov rax,[full_nkv]
    cmp rax,rcx
    jb .nkv_one
    xor edx,edx
    div rcx
    test rdx,rdx
    jnz bad_shape
    jmp .nkv_set
.nkv_one:
    mov eax,1
.nkv_set:
    mov [nkv],rax
    imul rax,[hdim]
    mov [kvwidth],rax
    imul rax,[max_seq]
    shl rax,2
    push rcx
    mov cl,[kv_half]
    shr rax,cl
    pop rcx
    mov [kv_bytes],rax

    mov rax,[nhead]
    xor edx,edx
    div qword [nkv]
    test rdx,rdx
    jnz bad_shape
    lea rdx,[rax-1]
    test rax,rdx
    jnz bad_shape
    bsf rax,rax
    mov [gqa_shift],rax

    ; Vocab sharding
    mov rax,[full_vocab]
    xor edx,edx
    div rcx
    test rax,rax
    jz bad_shape
    test rdx,rdx
    jnz bad_shape
    mov [vocab_local],rax

    ; Slot-parallel MoE sharding (if MoE)
    cmp qword [experts],0
    je .tag_tensors
    mov rax,[full_topk]
    xor edx,edx
    div rcx
    test rax,rax
    jz bad_shape
    test rdx,rdx
    jnz bad_shape
    mov [topk_local],rax
    bsf rdx,rax
    mov [topk_local_shift],edx

.tag_tensors:
    ; Tag LM head (Kind 5: contiguous row slice)
    mov rdi,[lm_head]
    mov dword [rdi+tensor.shard_kind],5
    mov eax,[vocab_local]
    mov [rdi+tensor.n],eax
    imul rax,[rdi+tensor.row]
    mov [rdi+tensor.bytes],rax

    ; Tag every layer's sharded tensors
    xor r12d,r12d
    lea r13,[layers]
.tag_layer:
    cmp qword [r13+QKV],0
    je .tag_full

    ; DeltaNet QKV & CONV (Kind 1)
    mov rdi,[r13+QKV]
    mov dword [rdi+tensor.shard_kind],1
    mov eax,[convwidth]
    mov [rdi+tensor.n],eax
    imul rax,[rdi+tensor.row]
    mov [rdi+tensor.bytes],rax

    mov rdi,[r13+CONV]
    mov dword [rdi+tensor.shard_kind],1
    mov eax,[convwidth]
    mov [rdi+tensor.n],eax
    imul rax,[rdi+tensor.row]
    mov [rdi+tensor.bytes],rax

    ; Z, ALPHA, BETA (Kind 2: V-group row slice)
    mov rdi,[r13+Z]
    mov dword [rdi+tensor.shard_kind],2
    mov eax,[valuewidth]
    mov [rdi+tensor.n],eax
    imul rax,[rdi+tensor.row]
    mov [rdi+tensor.bytes],rax

    mov rdi,[r13+ALPHA]
    mov dword [rdi+tensor.shard_kind],2
    mov eax,[hvalue]
    mov [rdi+tensor.n],eax
    imul rax,[rdi+tensor.row]
    mov [rdi+tensor.bytes],rax

    mov rdi,[r13+BETA]
    mov dword [rdi+tensor.shard_kind],2
    mov eax,[hvalue]
    mov [rdi+tensor.n],eax
    imul rax,[rdi+tensor.row]
    mov [rdi+tensor.bytes],rax

    ; ACOEF, DT (Kind 3: V-group 1D F32 slice)
    mov rdi,[r13+ACOEF]
    mov dword [rdi+tensor.shard_kind],3
    mov eax,[hvalue]
    mov [rdi+tensor.k],eax
    shl rax,2
    mov [rdi+tensor.row],rax
    mov [rdi+tensor.bytes],rax

    mov rdi,[r13+DT]
    mov dword [rdi+tensor.shard_kind],3
    mov eax,[hvalue]
    mov [rdi+tensor.k],eax
    shl rax,2
    mov [rdi+tensor.row],rax
    mov [rdi+tensor.bytes],rax

    ; SO (Kind 4: V-group column-sliced repack, superblock-aligned check!)
    mov rdi,[r13+SO]
    mov dword [rdi+tensor.shard_kind],4
    mov r8,[dn_groups]
    mov ecx,[tp_count]
    imul r8,rcx
    mov rax,[rdi+tensor.full_row]
    xor edx,edx
    div r8
    test rdx,rdx
    jnz bad_shape
    mov rax,[rdi+tensor.full_row]
    xor edx,edx
    div rcx
    mov [rdi+tensor.row],rax
    mov edx,[valuewidth]
    mov [rdi+tensor.k],edx
    mov edx,[rdi+tensor.n]
    imul rax,rdx
    mov [rdi+tensor.bytes],rax
    jmp .tag_next

.tag_full:
    ; WQ (Kind 5: contiguous row slice [r*2*qwidth .. +2*qwidth))
    mov rdi,[r13+WQ]
    mov dword [rdi+tensor.shard_kind],5
    mov eax,[qwidth]
    add eax,eax
    mov [rdi+tensor.n],eax
    imul rax,[rdi+tensor.row]
    mov [rdi+tensor.bytes],rax

    ; WK, WV (Kind 6: KV-head row slice)
    mov rdi,[r13+WK]
    mov dword [rdi+tensor.shard_kind],6
    mov eax,[kvwidth]
    mov [rdi+tensor.n],eax
    imul rax,[rdi+tensor.row]
    mov [rdi+tensor.bytes],rax

    mov rdi,[r13+WV]
    mov dword [rdi+tensor.shard_kind],6
    mov eax,[kvwidth]
    mov [rdi+tensor.n],eax
    imul rax,[rdi+tensor.row]
    mov [rdi+tensor.bytes],rax

    ; WO (Kind 7: contiguous column-sliced repack)
    mov rdi,[r13+WO]
    mov dword [rdi+tensor.shard_kind],7
    mov ecx,[tp_count]
    mov rax,[rdi+tensor.full_row]
    xor edx,edx
    div rcx
    test rdx,rdx
    jnz bad_shape
    mov [rdi+tensor.row],rax
    mov edx,[qwidth]
    mov [rdi+tensor.k],edx
    mov edx,[rdi+tensor.n]
    imul rax,rdx
    mov [rdi+tensor.bytes],rax

.tag_next:
    add r13,320
    inc r12
    cmp r12,[nlayer]
    jb .tag_layer

    ; Assign packed 256B-aligned offsets in per-rank VRAM weight slab
    xor r14d,r14d                   ; cur_off
    xor r12d,r12d
    lea r13,[tensor_index]
.pack_off:
    cmp r12,[tensor_count]
    jae .pack_tied
    add r14,255
    and r14,~255
    mov [r13+tensor.offset],r14
    add r14,[r13+tensor.bytes]
    add r13,tensor_size
    inc r12
    jmp .pack_off
.pack_tied:
    cmp byte [lm_head_tied],0
    je .pack_done
    add r14,255
    and r14,~255
    mov [lm_head_copy+tensor.offset],r14
    add r14,[lm_head_copy+tensor.bytes]
.pack_done:
    add r14,255
    and r14,~255
    mov [sharded_weight_bytes],r14
.done:
    ret

; Allocate compact exact-sized token-major activation buffers for CHUNK=512
; (~141 MiB on 35B, ~72 MiB on 0.8B -> keeps peak VRAM < 22.2 GiB at 32K!)
; and exact per-layer persistent hybrid state.
%macro ACT_SLOT_BYTES 2
    ; Computes 256B-aligned bytes = ((CHUNK * (%2) * 4) + 255) & ~255, adds to R12
    mov rax,%2
    imul rax,CHUNK*4
    add rax,255
    and rax,~255
    mov [%1],r12
    add r12,rax
%endmacro

graph_alloc:
    ; Cache inverse frequencies for partial RoPE ONCE on host.
    xor ecx,ecx
.freq_top:
    cvtsi2ss xmm0,ecx
    addss xmm0,xmm0
    cvtsi2ss xmm1,qword [rope_dim]
    divss xmm0,xmm1
    movss [temp],xmm0
    fld dword [temp]
    fchs
    fld dword [theta]
    fyl2x
    fld st0
    frndint
    fxch st1
    fsub st0,st1
    f2xm1
    fld1
    faddp
    fscale
    fstp st1
    fstp dword [rope_freq+rcx*4]
    inc ecx
    lea eax,[rcx*2]
    cmp rax,[rope_dim]
    jb .freq_top

    push rbx
    xor ebx,ebx
.ga_rank_lp:
    cmp ebx,[tp_count]
    jae .ga_ranks_done
    mov edi,ebx
    call select_rank
    call graph_alloc_rank
    inc ebx
    jmp .ga_rank_lp
.ga_ranks_done:
    xor edi,edi
    call select_rank
    pop rbx
    call clear_state
    jmp build_decode_graph

graph_alloc_rank:
    push r12
    push r13
    push r14
    push r15
    ; Compute exact per-token max widths across DeltaNet, Full-Attn, and MoE
    mov r8,[convwidth]
    mov rax,[qwidth]
    add rax,rax
    cmp r8,rax
    cmovb r8,rax                    ; r8 = w_qkv = max(convwidth, 2*qwidth)
    test r8,r8
    jnz .w_qkv_ok
    mov r8d,1
.w_qkv_ok:
    mov r9,[valuewidth]
    cmp r9,[qwidth]
    cmovb r9,[qwidth]
    cmp r9,[keywidth]
    cmovb r9,[keywidth]
    cmp r9,[kvwidth]
    cmovb r9,[kvwidth]              ; r9 = w_val = max(valuewidth, qwidth, keywidth, kvwidth)
    test r9,r9
    jnz .w_val_ok
    mov r9d,1
.w_val_ok:
    mov r10,[keywidth]
    cmp r10,[kvwidth]
    cmovb r10,[kvwidth]             ; r10 = w_key = max(keywidth, kvwidth)
    test r10,r10
    jnz .w_key_ok
    mov r10d,1
.w_key_ok:
    mov r11,[topk]
    test r11,r11
    jnz .w_tk_ok
    mov r11d,1                      ; r11 = w_tk = max(topk, 1)
.w_tk_ok:
    mov rcx,[ffwidth]
    imul rcx,r11
    cmp rcx,[sharedwidth]
    cmovb rcx,[sharedwidth]
    cmp rcx,256
    jae .w_ff_ok
    mov ecx,256                     ; >= 1024B for argmax scratch in sgate
.w_ff_ok:                           ; rcx = w_ff
    mov rdx,[experts]
    cmp rdx,256
    jae .w_exp_ok
    mov edx,256                     ; rdx = w_exp = max(experts, 256)
.w_exp_ok:
    mov rsi,[hvalue]
    test rsi,rsi
    jnz .w_hv_ok
    mov esi,1                       ; rsi = w_hv = max(hvalue, 1)
.w_hv_ok:
    ; Pass 1: compute offsets relative to 0 in R12 (stored temporarily in slot vars)
    xor r12d,r12d
    ACT_SLOT_BYTES sx,[dim]
    ACT_SLOT_BYTES sx_norm,[dim]
    ACT_SLOT_BYTES sdn,[dim]
    ACT_SLOT_BYTES srouted,[dim]
    ACT_SLOT_BYTES sqkv,r8
    ACT_SLOT_BYTES sconv,r8
    ACT_SLOT_BYTES sz,r9
    ACT_SLOT_BYTES sout,r9
    ACT_SLOT_BYTES snorm,r9
    ACT_SLOT_BYTES sq,r9
    ACT_SLOT_BYTES sv,r9
    ACT_SLOT_BYTES sk,r10
    ACT_SLOT_BYTES sa,rsi
    ACT_SLOT_BYTES sb,rsi
    ACT_SLOT_BYTES sgate,rcx
    ACT_SLOT_BYTES sup,rcx
    ACT_SLOT_BYTES sroute,rdx
    ACT_SLOT_BYTES ssroute,1
    ACT_SLOT_BYTES sids,r11
    ACT_SLOT_BYTES sprob,r11
    ACT_SLOT_BYTES s_sorted_tok,r11
    ACT_SLOT_BYTES s_sorted_slot,r11
    ACT_SLOT_BYTES s_sorted_prob,r11
    ACT_SLOT_BYTES sids_tp,r11
    ACT_SLOT_BYTES sprob_tp,r11
    ; Small fixed-size bucketing arrays (s_exp_cnt, s_exp_off: 4096 B each)
    mov [s_exp_cnt],r12
    add r12,4096
    mov [s_exp_off],r12
    add r12,10240                   ; offsets plus up to 512 four-word tile descriptors
    ; Deterministic routed MoE prefill output buffer: [CHUNK * topk * dim] f32 (only if MoE!)
    mov [s_moe_out],r12
    cmp qword [experts],0
    je .act_alloc_now
    mov rax,[dim]
    imul rax,r11
    imul rax,CHUNK*4
    add rax,255
    and rax,~255
    add r12,rax
.act_alloc_now:
    mov rdi,r12
    xor esi,esi
    call alloc_checked
    ; Rebase all 28 activation/MoE pointers by base VA in RAX
    lea rdi,[sx]
    mov ecx,28
.rebase_act:
    add [rdi],rax
    add rdi,8
    loop .rebase_act
    pop r15
    pop r14
    pop r13
    pop r12

    cmp byte [use_imma],0
    je .have_imma
    mov rdi,MAX_WIDTH*CHUNK*9/8
    xor esi,esi
    call alloc_checked
    mov [imma_q],rax
    add rax,MAX_WIDTH*CHUNK
    mov [imma_sc],rax
    call prepare_imma_weights
.have_imma:
    mov edi,1<<20
    xor esi,esi
    call alloc_checked
    mov [logits],rax
    mov rax,[ctrl]
    add rax,0x3000
    mov [state_va],rax
    add rax,0x100
    mov [token_ids_va],rax
    mov edi,CHUNK*1024
    mov esi,2|16                    ; BAR-mapped WC VRAM for fast GPU RoPE reads + NT burst writes
    call alloc_checked
    mov [rope_va],rax
    xor r12d,r12d
    lea r13,[layers]
    lea r14,[state_ptrs]
.layer:
    mov rdi,[kv_bytes]
    mov r15,rdi
    cmp qword [r13+QKV],0
    je .alloc
    mov rdi,[conv_bytes]
    mov r15,[ssm_bytes]
.alloc:
    xor esi,esi
    call alloc_checked
    mov [r14],rax
    mov rdi,r15
    xor esi,esi
    call alloc_checked
    mov [r14+8],rax
    inc r12
    add r13,320
    add r14,16
    cmp r12,[nlayer]
    jb .layer
    ret

clear_state:
    push rbx
    mov qword [position],0
    xor ebx,ebx
.cs_rank:
    cmp ebx,[tp_count]
    jae .cs_done
    mov edi,ebx
    call select_rank
    mov rdi,[stage]
    xor eax,eax
    mov rcx,[ssm_bytes]
    cmp rcx,[conv_bytes]
    cmovb rcx,[conv_bytes]
    shr rcx,3
    rep stosq
    sfence
    xor r12d,r12d
    lea r13,[layers]
    lea r14,[state_ptrs]
.zero:
    cmp qword [r13+QKV],0
    je .skip
    mov rdi,[r14]
    mov rsi,[stage]
    mov rdx,[conv_bytes]
    call gpu_dma_copy
    mov rdi,[r14+8]
    mov rsi,[stage]
    mov rdx,[ssm_bytes]
    call gpu_dma_copy
.skip:
    inc r12
    add r13,320
    add r14,16
    cmp r12,[nlayer]
    jb .zero
    inc ebx
    jmp .cs_rank
.cs_done:
    xor edi,edi
    call select_rank
    pop rbx
    ret

%macro Q8_DECODE_WEIGHT 2
    mov %1,[%2+tensor.offset]
    add %1,[weights]
    cmp qword [%2+tensor.imma],0
    je %%no_imma
    mov %1,[%2+tensor.imma]
    add %1,[imma_base]
%%no_imma:
%endmacro

; --- Graph Construction Helpers ---
%macro ARG 2
    mov rax,%2
    mov [args+8*%1],rax
%endmacro
%macro ARG32_AT 2
    mov eax,%2
    mov [args+%1],eax
%endmacro
%macro ARG64_AT 2
    mov rax,%2
    mov [args+%1],rax
%endmacro
%macro WEIGHT_VA 2
    mov rax,%2
    mov rax,[rax+tensor.offset]
    add rax,[weights]
    mov [args+%1],rax
%endmacro
%macro WEIGHT 2
    mov rax,%2
    test rax,rax
    jz bad_shape
    cmp dword [rax+tensor.type],0
    jne bad_shape
    mov rax,[rax+tensor.offset]
    add rax,[weights]
    mov [args+8*%1],rax
%endmacro
%macro OP 2
    mov edi,%1
    mov rsi,%2
    call launch
%endmacro
%macro OP_EX 5
    ; %1=sym, %2=grid_x, %3=block_x, %4=regs, %5=shmem
    mov dword [k_block_x],%3
    mov dword [k_regs],%4
    mov dword [k_shmem],%5
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov edi,%1
    mov rsi,%2
    call launch_ex
%endmacro

; Legacy fallback GEMV macro (used for cold synthetic formats like F16 MoE)
%macro GEMV 3-7 1,1,0,gemv_types
    mov rdx,%1
    test rdx,rdx
    jz bad_shape
    ARG 0,[rdx+tensor.offset]
    mov rax,[weights]
    add [args],rax
    ARG 1,%2
    ARG 2,%3
    ARG 3,[active_sids]
    mov eax,[rdx+tensor.k]
    mov [args+32],rax
    mov rcx,[rdx+tensor.row]
    mov [args+40],rcx
    mov esi,[rdx+tensor.n]
    mov [args+48],rsi
    ARG 7,%4
    %ifnidn %7,expert_down_types
        mov [grid_z],eax
    %endif
    ARG 8,%5
    ARG 9,%6
    mov ecx,[rdx+tensor.type]
    mov edi,[%7+rcx*8]
    test edi,edi
    jz bad_shape
    call launch
    mov dword [grid_z],1
%endmacro

%macro VECTOR 6
    ARG 0,%2
    ARG 1,%3
    ARG 2,%4
    ARG 3,%5
    ARG 4,%6
    mov rsi,[args+24]
    add rsi,31
    shr rsi,5
    OP %1,rsi
%endmacro

; Vectorized RMSNorm using k_rmsnorm_256 (works for any dim % 4 == 0, any batch!)
; RDI=x_va, RSI=w_tensor, RDX=y_va, RCX=batch
emit_rmsnorm:
    mov qword [imma_input],0
    mov qword [decode_q_input],0
    mov [args+0x00],rdi
    mov rax,[rsi+tensor.offset]
    add rax,[weights]
    mov [args+0x08],rax
    mov [args+0x10],rdx
    mov eax,[dim]
    mov [args+0x18],eax
    mov eax,[epsilon]
    mov [args+0x1c],eax
    movss xmm0,[one]
    cvtsi2ss xmm1,qword [dim]
    divss xmm0,xmm1
    movss [args+0x20],xmm0
    mov dword [grid_y],1
    mov dword [grid_z],1
    cmp ecx,1
    jne .float
    cmp byte [use_imma],0
    je .float
    cmp dword [dim],2048
    je .packed
    cmp dword [dim],1024
    jne .float
.packed:
    ; The decode quantizer and normalized FP32 view share the same reduction.
    mov [decode_q_input],rdx
    ARG64_AT 0x28,[imma_q]
    ARG64_AT 0x30,[imma_sc]
    OP_EX k_norm_quant256,1,256,56,1024
    ret
.float:
    OP_EX k_rmsnorm_256,rcx,256,48,1024
    mov eax,[batch]
    mov [grid_y],eax
    ret

; Vectorized residual add: dst = a + b for total_elems floats (multiple of 4)
; RDI=a_va, RSI=b_va, RDX=dst_va, RCX=total_elems
emit_vec_add:
    mov [args+0x00],rdi
    mov [args+0x08],rsi
    mov [args+0x10],rdx
    mov [args+0x18],ecx
    mov dword [grid_y],1
    mov dword [grid_z],1
    lea rsi,[rcx+511]
    shr rsi,9
    OP_EX k_vec_add_128,rsi,128,24,1024
    mov eax,[batch]
    mov [grid_y],eax
    ret

; GPU-side multi-rank FP32 AllReduce (+ optional residual add into dst):
; RDI = src_va (local partial), RSI = dst_va (output/residual), EDX = add_res (0/1).
; Uses multi-CTA pipelined k_allreduce_prefill_sm80 for batch > 1 (dim % 2048 == 0).
emit_allreduce:
    mov qword [imma_input],0
    mov qword [decode_q_input],0
    mov [args+0x00],rdi
    mov [args+0x08],rsi
    cmp qword [batch],1
    jbe .ar_single
    test dword [dim],2047
    jnz .ar_single
    mov eax,[tp_count]
    cmp eax,2
    je .ar_fast_tp
    cmp eax,4
    je .ar_fast_tp
    cmp eax,8
    jne .ar_single
.ar_fast_tp:
    mov r8d,[batch]
    mov r9d,64
    cmp r8d,r9d
    cmova r8d,r9d                   ; r8d = N_CTA = min(64, batch)
    movzx r10d,byte [ar_fp16]       ; r10d = ar_bf16 (0=FP32 4B, 1=BF16 2B)
    mov ecx,2
    sub ecx,r10d                    ; ecx = elem_shift (2 for FP32, 1 for BF16)

    cmp dword [g_ar_p2p_active],0
    jne .ar_prefill_p2p

    ; === Dual-NUMA 64 MiB Coherent Sysmem Hierarchical Prefill ===
    mov eax,r8d
    imul eax,[dim]
    shl eax,cl
    mov r11d,eax
    mov eax,0x00500000              ; 5 MiB (guarantees up <= 20M AND red/fin <= 5M!)
    push rdx
    xor edx,edx
    div r11d
    pop rdx
    test eax,eax
    jz .ar_single
    imul eax,[dim]
    mov [args+0x34],eax             ; c0[0x194] chunk_floats
    mov r11d,eax
    shl r11d,cl                     ; chunk_wire_bytes
    mov [args+0x3c],r11d            ; c0[0x19c] cta_fin_stride
    mov eax,[tp_count]
    cmp eax,4
    jbe .hier_ltp_ok
    mov eax,4
.hier_ltp_ok:
    imul eax,r11d
    mov [args+0x38],eax             ; c0[0x198] cta_up_stride = local_tp * chunk_wire_bytes
    mov rax,[g_ar_sys_s0]
    mov [args+0x10],rax             ; c0[0x170] ar_s0_va
    mov rax,[g_ar_sys_s1]
    mov [args+0x18],rax             ; c0[0x178] ar_s1_va
    ARG64_AT 0x20,[ar_seq_va]       ; c0[0x180] ar_seq_va
    mov eax,[dim]
    mov [args+0x28],eax             ; c0[0x188] dim
    mov eax,[batch]
    cmp eax,64
    ja .hier_gt64
    mov dword [args+0x2c],1         ; c0[0x18c] q_toks
    mov dword [args+0x30],0         ; c0[0x190] r_toks
    jmp .hier_go
.hier_gt64:
    mov r11d,eax
    shr eax,6
    and r11d,63
    mov [args+0x2c],eax
    mov [args+0x30],r11d
.hier_go:
    mov eax,[cur_rank]
    mov [args+0x40],eax             ; c0[0x1a0] rank
    mov eax,[tp_count]
    mov [args+0x44],eax             ; c0[0x1a4] tp
    mov [args+0x48],edx             ; c0[0x1a8] add_res
    mov [args+0x4c],r10d            ; c0[0x1ac] ar_bf16
    mov dword [grid_y],1
    mov dword [grid_z],1
    OP_EX k_allreduce_prefill_hier_sm80,r8,256,64,1024
    mov eax,[batch]
    mov [grid_y],eax
    ret

.ar_prefill_p2p:
    ; === Push-Only Full BAR1 P2P Mesh Prefill ===
    mov eax,r8d
    imul eax,[dim]
    shl eax,cl
    mov r11d,eax
    mov eax,0x00400000              ; 4 MiB (guarantees fin <= 4M AND up <= 10M!)
    push rdx
    xor edx,edx
    div r11d
    pop rdx
    test eax,eax
    jz .ar_single
    imul eax,[dim]
    mov [args+0x2c],eax             ; c0[0x18c] chunk_floats
    mov r11d,eax
    shl r11d,cl                     ; chunk_wire_bytes
    mov [args+0x34],r11d            ; c0[0x194] cta_fin_stride
    mov eax,[tp_count]
    imul eax,r11d
    mov [args+0x30],eax             ; c0[0x190] cta_up_stride = tp * chunk_wire_bytes
    mov rax,[g_ar_p2p_va]
    mov [args+0x10],rax             ; c0[0x170] p2p_base
    ARG64_AT 0x18,[ar_seq_va]       ; c0[0x178] ar_seq_va
    mov eax,[dim]
    mov [args+0x20],eax             ; c0[0x180] dim
    mov eax,[batch]
    cmp eax,64
    ja .p2pp_gt64
    mov dword [args+0x24],1         ; c0[0x184] q_toks
    mov dword [args+0x28],0         ; c0[0x188] r_toks
    jmp .p2pp_go
.p2pp_gt64:
    mov r11d,eax
    shr eax,6
    and r11d,63
    mov [args+0x24],eax
    mov [args+0x28],r11d
.p2pp_go:
    mov eax,[cur_rank]
    mov [args+0x38],eax             ; c0[0x198] rank
    mov eax,[tp_count]
    mov [args+0x3c],eax             ; c0[0x19c] tp
    mov [args+0x40],edx             ; c0[0x1a0] add_res
    mov [args+0x44],r10d            ; c0[0x1a4] ar_bf16
    mov dword [grid_y],1
    mov dword [grid_z],1
    OP_EX k_allreduce_prefill_p2p_sm80,r8,256,64,1024
    mov eax,[batch]
    mov [grid_y],eax
    ret

.ar_single:
    mov rax,[g_ar_sys_s0]
    mov [args+0x10],rax
    ARG64_AT 0x18,[ar_seq_va]
    mov r8,[batch]
    imul r8,[dim]
    mov [args+0x20],r8d             ; total_floats = batch * dim
    mov eax,(AR_SLOT_BYTES >> 2)
    mov ecx,[tp_count]
    push rdx
    xor edx,edx
    div ecx
    pop rdx
    and eax,~1023
    mov [args+0x24],eax             ; chunk_floats
    mov eax,[cur_rank]
    mov [args+0x28],eax
    mov eax,[tp_count]
    mov [args+0x2c],eax
    mov [args+0x30],edx             ; add_res
    mov dword [grid_y],1
    mov dword [grid_z],1
    OP_EX k_allreduce_f32_sm80,1,256,48,1024
    mov eax,[batch]
    mov [grid_y],eax
    ret

; Fused 1-shot Decode AllReduce (dim == 2048) + Residual into sx + RMSNorm + Q8_1 Quant!
; RDI = src_va (sdn or srouted), RSI = norm_w_tensor (or 0), RDX = out_norm_va (sx_norm or snorm).
emit_allreduce_fused_norm:
    mov qword [imma_input],0
    mov qword [decode_q_input],0
    mov [args+0x00],rdi             ; src_va
    mov rax,[sx]
    mov [args+0x08],rax             ; sx_va
    mov rcx,[g_ar_sys_s0]
    cmp dword [g_ar_p2p_active],0
    je .efn_sys
    mov rcx,[g_ar_p2p_va]
.efn_sys:
    mov [args+0x10],rcx             ; ar_s0_va (or p2p_base)
    mov rax,[g_ar_sys_s1]
    mov [args+0x50],rax             ; c0[0x1b0] ar_s1_va (Dual-NUMA sysmem)
    ARG64_AT 0x18,[ar_seq_va]       ; ar_seq_va
    xor eax,eax
    test rsi,rsi
    jz .afn_w_ok
    mov rax,[rsi+tensor.offset]
    add rax,[weights]
.afn_w_ok:
    mov [args+0x20],rax             ; norm_w_va
    mov [args+0x28],rdx             ; out_norm_va
    xor eax,eax
    xor ecx,ecx
    cmp byte [use_imma],0
    je .afn_q_ok
    test rsi,rsi
    jz .afn_q_ok
    mov rax,[imma_q]
    mov rcx,[imma_sc]
    mov [decode_q_input],rdx        ; next projection reuses imma_q/imma_sc!
.afn_q_ok:
    mov [args+0x30],rax             ; imma_q_va
    mov [args+0x38],rcx             ; imma_sc_va
    mov eax,[cur_rank]
    mov [args+0x40],eax             ; rank
    mov eax,[tp_count]
    mov [args+0x44],eax             ; tp
    mov eax,[epsilon]
    mov [args+0x48],eax             ; eps
    movzx eax,byte [ar_fp16]
    mov [args+0x4c],eax             ; ar_fp16
    mov dword [grid_y],1
    mov dword [grid_z],1
    cmp dword [g_ar_p2p_active],0
    jne .efn_p2p_op
    OP_EX k_allreduce_norm_quant256_sm80,1,256,64,1024
    jmp .efn_op_done
.efn_p2p_op:
    OP_EX k_allreduce_norm_quant256_p2p_sm80,1,256,64,1024
.efn_op_done:
    ret

; Fast single-matrix GEMV dispatcher:
;   RDI = tensor ptr, RSI = x_va, RDX = y_va, ECX = flags (bit0=add_res, bit1=mul_sig),
;   R8  = scale_va (for bit1), R9D = prefer_4w (1 = use 4w when K>=1024 & Q8_0)
; Uses turbo 128-thread Zero-I2FP kernels for Q8_0, Q4_K, Q6_K, F32; fallback otherwise.
emit_fast_gemv:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rbx,rdi                     ; tensor
    mov r12,rsi                     ; x_va
    mov r13,rdx                     ; y_va
    mov r14d,ecx                    ; flags
    mov r15,r8                      ; scale_va
    mov eax,[rbx+tensor.type]
    mov ecx,[rbx+tensor.k]
    cmp eax,8
    je .try_q8
    cmp eax,12
    je .try_q4k
    cmp eax,14
    je .try_q6k
    test r14d,r14d
    jnz .fallback                   ; F32/F16/Q5K with add_res -> fallback
    cmp eax,0
    je .try_f32
    jmp .fallback

.try_q8:
    ; Use 4-step 8B-aligned LDG.E.64 HMMA.16816.F32.F16 when batch >= 16, M % 64 == 0, K % 128 == 0, W_va % 8 == 0!
    cmp qword [batch],16
    jb .try_q8_gemv
    mov eax,[rbx+tensor.n]
    test eax,63
    jnz .try_q8_gemv
    test ecx,127
    jnz .try_q8_gemv
    mov rdx,[rbx+tensor.offset]
    add rdx,[weights]
    test edx,7
    jnz .try_q8_gemv
    cmp qword [batch],64
    jb .hmma
    cmp byte [use_imma],0
    je .hmma
    cmp qword [rbx+tensor.imma],0
    je .hmma
    test r14d,2                     ; scaled residual uses the HMMA epilogue
    jnz .hmma
    test ecx,255
    jnz .hmma
    cmp ecx,MAX_WIDTH
    ja .hmma
    cmp r12,[imma_input]
    je .quantized
    mov [imma_input],r12
    ; The shared quantizer and GEMMs read B at state + 16.
    ARG64_AT 0x00,[imma_q]
    ARG64_AT 0x08,[imma_sc]
    mov [args+0x10],r12
    mov rax,[state_va]
    sub rax,8
    mov [args+0x18],rax
    mov [args+0x20],ecx
    mov esi,[batch]
    add esi,127
    and esi,-128
    mov dword [grid_y],1
    mov dword [grid_z],1
    OP_EX k_quant_q8_batch,rsi,256,32,1024
.quantized:
    mov [args+0x00],r13
    mov rax,[rbx+tensor.imma]
    add rax,[imma_base]
    mov [args+0x08],rax
    ARG64_AT 0x10,[imma_q]
    ARG64_AT 0x18,[imma_sc]
    mov rax,[state_va]
    sub rax,8
    mov [args+0x20],rax
    mov eax,[rbx+tensor.n]
    mov [args+0x28],eax
    shr eax,6
    mov [grid_y],eax
    ARG32_AT 0x2c,[rbx+tensor.k]
    ARG32_AT 0x30,[rbx+tensor.row]
    mov [args+0x34],r14d
    mov esi,[batch]
    add esi,127
    shr esi,7
    mov eax,[grid_y]
    imul eax,esi
    mov edi,k_gemm_imma_64x128_q8_0
    mov dword [k_block_x],256
    mov dword [k_regs],128
    mov dword [k_shmem],0x7800
    mov dword [k_smem_cfg],17
    mov dword [k_prefetch],8192
    cmp eax,40
    jae .imma_launch
    cmp qword [batch],192
    ja .imma64
    mov eax,[rbx+tensor.n]
    cmp eax,1024
    ja .imma64
    mov edi,k_gemm_imma_16x16_sk4_q8_0
    mov esi,eax
    shr esi,4
    mov eax,[batch]
    add eax,15
    shr eax,4
    mov [grid_y],eax
    mov dword [k_block_x],128
    mov dword [k_regs],64
    mov dword [k_shmem],0x2400
    jmp .imma_launch
.imma64:
    mov edi,k_gemm_imma_q8_0
    mov esi,[batch]
    add esi,63
    shr esi,6
    mov dword [k_regs],80
    mov dword [k_shmem],0x4800
.imma_launch:
    call launch_ex
    jmp .done
.hmma:
    mov eax,[rbx+tensor.n]
    mov [args+0x00],r13             ; Y_va
    mov [args+0x08],rdx             ; W_va
    mov [args+0x10],r12             ; X_va
    mov [args+0x18],r15             ; scale_va
    mov [args+0x20],eax             ; M
    mov [args+0x24],ecx             ; K
    mov rdx,[rbx+tensor.row]
    mov [args+0x28],edx             ; W_row_stride
    mov [args+0x2c],r14d            ; flags (bit0=add_res, bit1=mul_sigmoid)
    mov edx,[batch]
    mov [args+0x30],edx             ; B
    lea r8d,[edx+63]
    shr r8d,6
    mov [grid_y],r8d                ; ceil(B / 64)
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],128
    mov dword [k_shmem],0x4000
    mov dword [k_smem_cfg],17       ; 64 KB SMEM -> 4 CTAs/SM!
    mov dword [k_prefetch],4096
    mov esi,eax
    shr esi,6                       ; M / 64
    mov edi,k_gemm_q8_0_hmma_sm86
    call launch_ex
    jmp .done

.try_q8_gemv:
    test ecx,255
    jnz .fallback
    mov rax,[rbx+tensor.offset]
    add rax,[weights]
    mov [args+0x00],rax
    mov [args+0x08],r12
    mov [args+0x10],r13
    mov eax,[rbx+tensor.n]
    mov [args+0x18],eax             ; M
    mov [args+0x1c],ecx             ; K
    mov rax,[rbx+tensor.row]
    mov [args+0x20],eax             ; row_stride
    mov [args+0x24],r14d            ; flags
    mov [args+0x28],r15             ; scale_va
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    test r9d,r9d
    jz .q8_1w
    cmp ecx,1024
    jb .q8_1w
    mov esi,[rbx+tensor.n]
    OP_EX k_gemv_q8_4w,rsi,128,48,1024
    jmp .done
.q8_1w:
    mov edi,k_gemv_q8_1w
    cmp qword [rbx+tensor.imma],0
    je .q8_layout
    mov rax,[rbx+tensor.imma]
    add rax,[imma_base]
    mov [args+0x00],rax
    mov edi,k_gemv_q8_planar
    cmp qword [batch],1
    jne .q8_layout
    test ecx,1023
    jnz .q8_layout
    ; Preserve the matrix arguments while the quantizer uses the common cbuf.
    mov rsi,args
    sub rsp,48
    mov rdi,rsp
    mov ecx,6
    rep movsq
    mov rdi,r12
    mov ecx,[rbx+tensor.k]
    call emit_decode_quant
    mov rsi,rsp
    mov rdi,args
    mov ecx,6
    rep movsq
    add rsp,48
    ARG64_AT 0x70,[imma_q]
    ARG64_AT 0x78,[imma_sc]
    mov edi,k_gemv_q8_dp4a
.q8_layout:
    mov esi,[rbx+tensor.n]
    add esi,3
    shr esi,2
    OP_EX edi,rsi,128,64,1024
    jmp .done

.try_q4k:
    test r14d,2
    jnz .fallback
    mov rax,[rbx+tensor.offset]
    add rax,[weights]
    mov [args+0x00],rax
    mov [args+0x08],r12
    mov [args+0x10],r13
    mov eax,[rbx+tensor.n]
    mov [args+0x18],eax
    mov [args+0x1c],ecx
    mov rax,[rbx+tensor.row]
    mov [args+0x20],eax
    mov [args+0x24],r14d
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov esi,[rbx+tensor.n]
    add esi,3
    shr esi,2
    OP_EX k_gemv_q4k_1w,rsi,128,48,1024
    jmp .done

.try_q6k:
    cmp byte [use_imma],0
    je .q6_f32
    cmp qword [batch],1
    jne .q6_f32
    test ecx,255
    jnz .q6_f32
    test r14d,2
    jnz .fallback
    mov rdi,r12
    call emit_decode_quant
    mov [args],r13
    WEIGHT_VA 0x08,rbx
    ARG64_AT 0x10,[imma_q]
    ARG32_AT 0x18,[rbx+tensor.n]
    ARG32_AT 0x1c,[rbx+tensor.k]
    ARG32_AT 0x20,[rbx+tensor.row]
    mov [args+0x24],r14d
    ARG64_AT 0x28,[imma_sc]
    mov esi,[rbx+tensor.n]
    add esi,3
    shr esi,2
    OP_EX k_matvec_q6_k_q8_1,rsi,128,48,1024
    jmp .done
.q6_f32:
    test r14d,2
    jnz .fallback
    mov rax,[rbx+tensor.offset]
    add rax,[weights]
    mov [args+0x00],rax
    mov [args+0x08],r12
    mov [args+0x10],r13
    mov eax,[rbx+tensor.n]
    mov [args+0x18],eax
    mov [args+0x1c],ecx
    mov rax,[rbx+tensor.row]
    mov [args+0x20],eax
    mov [args+0x24],r14d
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov esi,[rbx+tensor.n]
    add esi,3
    shr esi,2
    OP_EX k_gemv_q6k_1w,rsi,128,48,1024
    jmp .done

.try_f32:
    ; Use Tensor Core HMMA.16816.F32.F16 when batch >= 16, M % 64 == 0, K % 32 == 0!
    cmp qword [batch],16
    jb .try_f32_gemv
    mov eax,[rbx+tensor.n]
    test eax,63
    jnz .try_f32_gemv
    test ecx,31
    jnz .try_f32_gemv
    mov [args+0x00],r13             ; Y_va
    mov rdx,[rbx+tensor.offset]
    add rdx,[weights]
    mov [args+0x08],rdx             ; W_va
    mov [args+0x10],r12             ; X_va
    mov [args+0x18],r15             ; scale_va
    mov [args+0x20],eax             ; M
    mov [args+0x24],ecx             ; K
    mov rdx,[rbx+tensor.row]
    mov [args+0x28],edx             ; W_row_stride
    mov [args+0x2c],r14d            ; flags
    mov edx,[batch]
    mov [args+0x30],edx             ; B
    lea r8d,[edx+63]
    shr r8d,6
    mov [grid_y],r8d
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],128
    mov dword [k_shmem],0x4000
    mov dword [k_smem_cfg],17
    mov dword [k_prefetch],4096
    mov esi,eax
    shr esi,6
    mov edi,k_gemm_f32_hmma_sm86
    call launch_ex
    jmp .done

.try_f32_gemv:
    test ecx,31
    jnz .fallback
    mov rax,[rbx+tensor.offset]
    add rax,[weights]
    mov [args+0x00],rax
    mov [args+0x08],r12
    mov [args+0x10],r13
    mov eax,[rbx+tensor.n]
    mov [args+0x18],eax
    mov [args+0x1c],ecx
    mov rax,[rbx+tensor.row]
    mov [args+0x20],eax
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov esi,[rbx+tensor.n]
    OP_EX k_gemv_f32_4w,rsi,128,48,1024
    jmp .done

.fallback:
    ; Legacy 32-thread fallback (handles F16/F32 with flags cleanly)
    mov r10,r13
    test r14d,r14d
    jz .fb_run
    mov r10,[sdn]                   ; temp output before scale/add
.fb_run:
    push r10
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    GEMV rbx,r12,r10
    pop r10
    test r14d,2
    jz .fb_add
    mov eax,[rbx+tensor.n]
    mov [temp],rax
    push r10
    VECTOR k_shared_gate,r10,r15,r10,[temp],1
    pop r10
.fb_add:
    test r14d,1
    jz .done
    mov ecx,[rbx+tensor.n]
    imul rcx,[batch]
    mov rdi,r13
    mov rsi,r10
    mov rdx,r13
    call emit_vec_add
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; Compute RoPE cos/sin table in cached host RAM, then burst-stream to WC VRAM [rope_va].
compute_rope_angles_host:
    push rbx
    xor ebx,ebx
    mov rdi,rope_host
.angle_token:
    mov rax,[position]
    add rax,rbx
    cvtsi2ss xmm0,rax
    xor ecx,ecx
    mov rdx,[rope_dim]
    shr rdx,1
.angle_pair:
    movss xmm1,[rope_freq+rcx*4]
    mulss xmm1,xmm0
    movss [temp],xmm1
    fld dword [temp]
    fsincos
    fstp dword [rdi+rcx*4]
    lea r8,[rdi+rdx*4]
    fstp dword [r8+rcx*4]
    inc rcx
    cmp rcx,rdx
    jb .angle_pair
    lea rdi,[rdi+rdx*8]
    inc rbx
    cmp rbx,[batch]
    jb .angle_token
    mov rax,rdi
    sub rax,rope_host
    pop rbx
    ret

compute_rope_angles:
    call compute_rope_angles_host
    mov rdx,rax
    mov rsi,rope_host
    mov rdi,[rope_va]
    jmp stream_to_gpu

; ============================================================================
; Emit the complete 40-layer forward pass QMDs for current [batch] and
; [ids_va_arg] (state_va for persistent decode, token_ids_va for dynamic).
; ============================================================================
emit_forward_layers:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r15,rdi                     ; ids_va (state_va or token_ids_va)
    mov qword [imma_input],0
    mov qword [decode_q_input],0
    mov byte [attn_norm_fused],0
    mov byte [final_norm_fused],0
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1

    ; 1. Embedding lookup
    mov rdx,[embed]
    cmp dword [rdx+tensor.type],8
    jne .emb_legacy
    test dword [dim],255
    jnz .emb_legacy
    mov rax,[rdx+tensor.offset]
    add rax,[weights]
    mov [args+0x00],rax
    mov rax,[sx]
    mov [args+0x08],rax
    mov [args+0x10],r15
    mov eax,[dim]
    mov [args+0x18],eax
    mov rax,[rdx+tensor.row]
    mov [args+0x1c],eax
    mov rsi,[dim]
    shr rsi,8
    OP_EX k_embed_q8_fast,rsi,256,32,1024
    jmp .emb_done
.emb_legacy:
    mov rax,[rdx+tensor.offset]
    add rax,[weights]
    mov [args],rax
    ARG 2,[sx]
    ARG 3,r15
    ARG 4,[dim]
    ARG 5,[rdx+tensor.row]
    mov eax,[rdx+tensor.type]
    mov edi,[embed_types+rax*8]
    test edi,edi
    jz bad_shape
    mov esi,1
    call launch
.emb_done:

    ; 2. Layer loop
    xor r12d,r12d
    lea r13,[layers]
    lea r14,[state_ptrs]
.layer:
    ; Attention RMSNorm: sx -> sx_norm (skipped when fused into prev layer AllReduce #2!)
    cmp byte [attn_norm_fused],0
    je .layer_an
    mov byte [attn_norm_fused],0
    jmp .layer_an_done
.layer_an:
    mov rdi,[sx]
    mov rsi,[r13+AN]
    mov rdx,[sx_norm]
    mov rcx,[batch]
    call emit_rmsnorm
.layer_an_done:

    cmp qword [r13+QKV],0
    je .attention

    ; --- Gated DeltaNet Layer ---
    ; Try 4-projection fused Q8_0 multi-GEMV when batch == 1!
    cmp qword [batch],1
    jne .dn_sep_proj
    test dword [dim],255
    jnz .dn_sep_proj
    mov rax,[r13+QKV]
    cmp dword [rax+tensor.type],8
    jne .dn_sep_proj
    mov rbx,[r13+Z]
    cmp dword [rbx+tensor.type],8
    jne .dn_sep_proj
    mov rcx,[r13+ALPHA]
    cmp dword [rcx+tensor.type],8
    jne .dn_sep_proj
    mov rdx,[r13+BETA]
    cmp dword [rdx+tensor.type],8
    jne .dn_sep_proj

    call quant_multi_input
    ; Fused QKV + Z + ALPHA + BETA in ONE QMD!
    Q8_DECODE_WEIGHT r9,rax
    mov [args+0x00],r9              ; w0 = QKV
    mov r9,[sx_norm]
    mov [args+0x08],r9              ; x
    mov r9,[sqkv]
    mov [args+0x10],r9              ; y0 = sqkv
    mov r9d,[convwidth]
    mov [args+0x18],r9d             ; M0
    mov r10d,[dim]
    mov [args+0x1c],r10d            ; K
    mov r10,[rax+tensor.row]
    mov [args+0x20],r10d            ; row_stride
    mov dword [args+0x24],4         ; flags = multi_proj!
    mov qword [args+0x28],0
    Q8_DECODE_WEIGHT r10,rbx
    mov [args+0x30],r10             ; w1 = Z
    mov r10,[sz]
    mov [args+0x38],r10             ; y1 = sz
    add r9d,[valuewidth]
    mov [args+0x40],r9d             ; M01
    Q8_DECODE_WEIGHT r10,rcx
    mov [args+0x48],r10             ; w2 = ALPHA
    mov r10,[sa]
    mov [args+0x50],r10             ; y2 = sa
    add r9d,[hvalue]
    mov [args+0x58],r9d             ; M012
    Q8_DECODE_WEIGHT r10,rdx
    mov [args+0x60],r10             ; w3 = BETA
    mov r10,[sb]
    mov [args+0x68],r10             ; y3 = sb
    add r9d,[hvalue]
    mov [args+0x44],r9d             ; total_M
    mov dword [grid_y],1
    mov dword [grid_z],1
    lea esi,[r9d+3]
    shr esi,2
    mov edi,k_gemv_q8_1w
    mov eax,k_gemv_q8_planar
    mov edx,k_gemv_q8_dp4a
    test dword [dim],1023
    cmovz eax,edx
    cmp byte [use_imma],0
    cmovne edi,eax
    OP_EX edi,rsi,128,64,1024
    jmp .dn_conv

.dn_sep_proj:
    mov rdi,[r13+QKV]
    mov rsi,[sx_norm]
    mov rdx,[sqkv]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    mov rdi,[r13+Z]
    mov rsi,[sx_norm]
    mov rdx,[sz]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    mov rdi,[r13+ALPHA]
    mov rsi,[sx_norm]
    mov rdx,[sa]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    mov rdi,[r13+BETA]
    mov rsi,[sx_norm]
    mov rdx,[sb]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv

.dn_conv:
    ; Fused Conv4 + SiLU + Q/K head L2-norm -> sq, sk, sv!
    ARG64_AT 0x00,[sqkv]
    WEIGHT_VA 0x08,[r13+CONV]
    ARG64_AT 0x10,[r14]             ; conv_state
    ARG64_AT 0x18,[sq]
    ARG64_AT 0x20,[sk]
    ARG64_AT 0x28,[sv]
    ARG32_AT 0x30,[convwidth]
    ARG32_AT 0x34,[keywidth]
    ARG32_AT 0x38,[valuewidth]
    ARG32_AT 0x3c,[hkey]
    ARG32_AT 0x40,[batch]
    ARG32_AT 0x44,[epsilon]
    mov eax,[batch]
    add eax,15
    shr eax,4
    mov [grid_y],eax
    mov dword [grid_z],1
    mov rsi,[convwidth]
    shr rsi,7
    OP_EX k_conv4_l2_fused,rsi,128,48,1024

    ; Turbo DeltaNet recurrence:
    ; For prefill (batch >= 16, valuewidth % 16 == 0, hvalue pow2):
    ;   precompute the gates once and update eight state columns per warp.
    cmp qword [batch],16
    jb .dn_delta_fast
    test dword [valuewidth],31
    jnz .dn_delta_fast
    mov rax,[hvalue]
    lea rcx,[rax-1]
    test rax,rcx
    jnz .dn_delta_fast

    ARG64_AT 0x00,[sa]
    ARG64_AT 0x08,[sb]
    WEIGHT_VA 0x10,[r13+ACOEF]
    WEIGHT_VA 0x18,[r13+DT]
    mov rax,[batch]
    imul rax,[hvalue]
    mov [args+0x20],eax             ; total_elems = batch * hvalue
    mov rcx,[hvalue]
    dec rcx
    mov [args+0x24],ecx             ; hv_mask = hvalue - 1
    mov dword [grid_y],1
    mov dword [grid_z],1
    lea rsi,[rax+127]
    shr rsi,7
    OP_EX k_delta_gates_precompute,rsi,128,32,1024

    ARG64_AT 0x00,[sq]
    ARG64_AT 0x08,[sk]
    ARG64_AT 0x10,[sv]
    ARG64_AT 0x18,[sa]
    ARG64_AT 0x20,[sb]
    ARG64_AT 0x28,[r14+8]           ; ssm_state
    ARG64_AT 0x30,[sout]
    ARG32_AT 0x38,[hkey]
    ARG32_AT 0x3c,[hvalue]
    ARG32_AT 0x40,[valuewidth]
    ARG32_AT 0x44,[batch]
    mov dword [grid_y],1
    mov dword [grid_z],1
%ifdef GA100_DELTA_1W
    mov rsi,[valuewidth]
    shr rsi,2
    OP_EX k_delta128_prefill,rsi,32,128,1024
%else
    mov rsi,[valuewidth]
    shr rsi,5
    OP_EX k_delta128_prefill,rsi,128,128,1024
%endif
    jmp .dn_after_delta

.dn_delta_fast:
    ; Turbo 4-warp/CTA LDG.E.128 DeltaNet recurrence (decode & fallback!)
    ARG64_AT 0x00,[sq]
    ARG64_AT 0x08,[sk]
    ARG64_AT 0x10,[sv]
    ARG64_AT 0x18,[sa]
    ARG64_AT 0x20,[sb]
    WEIGHT_VA 0x28,[r13+ACOEF]
    WEIGHT_VA 0x30,[r13+DT]
    ARG64_AT 0x38,[r14+8]           ; ssm_state
    ARG64_AT 0x40,[sout]
    ARG32_AT 0x48,[hkey]
    ARG32_AT 0x4c,[hvalue]
    ARG32_AT 0x50,[valuewidth]      ; contiguous sv stride!
    ARG32_AT 0x54,[batch]
    mov dword [grid_y],1
    mov dword [grid_z],1
    mov rsi,[valuewidth]
    shr rsi,2
    OP_EX k_delta128_fast,rsi,128,48,1024

.dn_after_delta:

    ; Fused ssm_norm + SiLU(sz) gate -> snorm
    ARG64_AT 0x00,[sout]
    WEIGHT_VA 0x08,[r13+SN]
    ARG64_AT 0x10,[sz]
    ARG64_AT 0x18,[snorm]
    ARG32_AT 0x20,[valuewidth]
    ARG32_AT 0x24,[epsilon]
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
%ifdef GA100_FUSE_DECODE
    cmp qword [batch],1
    jne .dn_norm_plain
    cmp byte [use_imma],0
    je .dn_norm_plain
    test dword [valuewidth],1023
    jnz .dn_norm_plain
    mov rax,[r13+SO]
    cmp dword [rax+tensor.type],8
    jne .dn_norm_plain
    cmp qword [rax+tensor.imma],0
    je .dn_norm_plain
    ARG64_AT 0x28,[imma_q]
    ARG64_AT 0x30,[imma_sc]
    OP_EX k_rmsnorm_swiglu_heads_q8,[hvalue],128,32,1024
    mov rax,[snorm]
    mov [decode_q_input],rax
    jmp .dn_so
.dn_norm_plain:
%endif
    OP_EX k_rmsnorm_swiglu_heads,[hvalue],128,32,1024
%ifdef GA100_FUSE_DECODE
.dn_so:
%endif

    ; ssm_out: TP=1 adds directly into sx; TP>1 writes sdn + AllReduce #1 into sx!
    mov rdi,[r13+SO]
    mov rsi,[snorm]
    mov rdx,[sx]
    mov ecx,1
    cmp dword [tp_count],1
    jbe .so_emit
    mov rdx,[sdn]
    xor ecx,ecx
.so_emit:
    xor r8d,r8d
    xor r9d,r9d                     ; 1-warp/row (zero BAR.SYNC, 512 CTAs)
    call emit_fast_gemv
    cmp dword [tp_count],1
    jbe .ffn
    cmp qword [batch],1
    jne .so_ar_plain
    cmp dword [dim],2048
    jne .so_ar_plain
    mov rdi,[sdn]
    mov rsi,[r13+PN]
    mov rdx,[sx_norm]
    call emit_allreduce_fused_norm
    jmp .ffn_norm_done
.so_ar_plain:
    mov rdi,[sdn]
    mov rsi,[sx]
    mov edx,1
    call emit_allreduce
    jmp .ffn

.attention:
    ; --- Full Gated Attention Layer ---
    ; Try 3-projection fused Q8_0 multi-GEMV when batch == 1!
    cmp qword [batch],1
    jne .fa_sep_proj
    test dword [dim],255
    jnz .fa_sep_proj
    mov rax,[r13+WQ]
    cmp dword [rax+tensor.type],8
    jne .fa_sep_proj
    mov rbx,[r13+WK]
    cmp dword [rbx+tensor.type],8
    jne .fa_sep_proj
    mov rcx,[r13+WV]
    cmp dword [rcx+tensor.type],8
    jne .fa_sep_proj

    call quant_multi_input
    Q8_DECODE_WEIGHT r9,rax
    mov [args+0x00],r9              ; w0 = WQ
    mov r9,[sx_norm]
    mov [args+0x08],r9              ; x
    mov r9,[sqkv]
    mov [args+0x10],r9              ; y0 = sqkv
    mov r9d,[qwidth]
    add r9d,r9d                     ; 2 * qwidth
    mov [args+0x18],r9d             ; M0
    mov r10d,[dim]
    mov [args+0x1c],r10d            ; K
    mov r10,[rax+tensor.row]
    mov [args+0x20],r10d            ; row_stride
    mov dword [args+0x24],4         ; flags = multi_proj!
    mov qword [args+0x28],0
    Q8_DECODE_WEIGHT r10,rbx
    mov [args+0x30],r10             ; w1 = WK
    mov r10,[sk]
    mov [args+0x38],r10             ; y1 = sk
    add r9d,[kvwidth]
    mov [args+0x40],r9d             ; M01
    Q8_DECODE_WEIGHT r10,rcx
    mov [args+0x48],r10             ; w2 = WV
    mov r10,[sv]
    mov [args+0x50],r10             ; y2 = sv
    add r9d,[kvwidth]
    mov [args+0x58],r9d             ; M012
    mov [args+0x44],r9d             ; total_M == M012 (3 matrices!)
    mov dword [grid_y],1
    mov dword [grid_z],1
    lea esi,[r9d+3]
    shr esi,2
    mov edi,k_gemv_q8_1w
    mov eax,k_gemv_q8_planar
    mov edx,k_gemv_q8_dp4a
    test dword [dim],1023
    cmovz eax,edx
    cmp byte [use_imma],0
    cmovne edi,eax
    OP_EX edi,rsi,128,64,1024
    jmp .fa_qk_rope

.fa_sep_proj:
    mov rdi,[r13+WQ]
    mov rsi,[sx_norm]
    mov rdx,[sqkv]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    mov rdi,[r13+WK]
    mov rsi,[sx_norm]
    mov rdx,[sk]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    mov rdi,[r13+WV]
    mov rsi,[sx_norm]
    mov rdx,[sv]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv

.fa_qk_rope:
    ; Fused Q-norm + K-norm + Partial RoPE + V-cache store (reads start_pos from state_va+4!)
    ARG64_AT 0x00,[sqkv]
    ARG64_AT 0x08,[sk]
    ARG64_AT 0x10,[sv]
    ARG64_AT 0x18,[sq]
    ARG64_AT 0x20,[r14]             ; k_cache
    ARG64_AT 0x28,[r14+8]           ; v_cache
    WEIGHT_VA 0x30,[r13+QN]
    WEIGHT_VA 0x38,[r13+KN]
    ARG64_AT 0x40,[rope_va]
    ARG64_AT 0x48,[state_va]
    ARG32_AT 0x50,[nhead]
    ARG32_AT 0x54,[nkv]
    ARG32_AT 0x58,[hdim]
    ARG32_AT 0x5c,[rope_dim]
    ARG32_AT 0x60,[epsilon]
    movss xmm0,[one]
    cvtsi2ss xmm1,qword [hdim]
    divss xmm0,xmm1
    movss [args+0x64],xmm0
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov rsi,[nkv]
    add rsi,rsi
    add rsi,[nhead]
    mov edi,k_qk_norm_rope_kv
    mov eax,k_qk_norm_rope_kv_half
    cmp byte [kv_half],0
    cmovne edi,eax
    OP_EX edi,rsi,128,40,1024

    ; 4-Warp FlashDecoding (decode) OR 4-Query Shared-KV Prefill (batch >= 16, hdim == 256)
    ARG64_AT 0x00,[sq]
    ARG64_AT 0x08,[r14]             ; k_cache
    ARG64_AT 0x10,[r14+8]           ; v_cache
    ARG64_AT 0x18,[sqkv]            ; interleaved gate
    ARG64_AT 0x20,[snorm]
    ARG64_AT 0x28,[state_va]
    ARG32_AT 0x30,[nhead]
    ARG32_AT 0x34,[nkv]
    ARG32_AT 0x38,[gqa_shift]
    cvtsi2ss xmm0,qword [hdim]
    sqrtss xmm0,xmm0
    movss xmm1,[one]
    divss xmm1,xmm0
    movss [args+0x3c],xmm1
    cmp qword [hdim],256
    jne .fa_attn_dec
    cmp qword [batch],16
    jb .fa_attn_dec
    ARG32_AT 0x40,[batch]
    mov eax,[batch]
    add eax,15
    shr eax,4
    mov [grid_y],eax                ; ceil(B / 16)
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],128
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],12288
    mov rsi,[nhead]
    cmp byte [kv_half],0
    je .fa_simt
    mov eax,[position]
    or eax,[batch]
    test eax,15
    jnz .fa_simt
    ARG32_AT 0x44,[qwidth]
    ARG32_AT 0x48,[kvwidth]
    ARG32_AT 0x4c,[position]
    mov dword [grid_z],4
    mov dword [k_block_x],32
    mov dword [k_regs],224
    mov dword [k_shmem],2048
    mov edi,k_flash256_half
    call launch_ex
    jmp .fa_wo
.fa_simt:
    mov edi,k_attn_gate_256_prefill
    mov eax,k_attn_gate_256_prefill_half
    cmp byte [kv_half],0
    cmovne edi,eax
    call launch_ex
    jmp .fa_wo

.fa_attn_dec:
    cmp qword [batch],1
    jne .fa_vector
    cmp qword [position],1024
    jb .fa_vector
    cmp qword [hdim],256
    jne .fa_vector
    cmp byte [kv_half],0
    je .fa_vector
    ; The V projection is already cached. Reuse its CHUNK-row arena for stripes.
    ARG64_AT 0x40,[sv]
    mov dword [grid_y],1
    mov dword [grid_z],8
    OP_EX k_attn_gate_256_stripes,[nhead],128,56,1024
    mov dword [grid_z],1
    OP_EX k_attn_merge_stripes,[nhead],256,40,1024
    jmp .fa_wo
.fa_vector:
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov edi,k_attn_gate_128
    mov eax,k_attn_gate_128_half
    cmp qword [hdim],128
    je .fa_launch_attn
    mov edi,k_attn_gate_256
    mov eax,k_attn_gate_256_half
.fa_launch_attn:
    cmp byte [kv_half],0
    cmovne edi,eax
%ifdef GA100_FUSE_DECODE
    cmp edi,k_attn_gate_256_half
    jne .fa_launch_go
    cmp qword [batch],1
    jne .fa_launch_go
    cmp byte [use_imma],0
    je .fa_launch_go
    test dword [qwidth],1023
    jnz .fa_launch_go
    mov rax,[r13+WO]
    cmp dword [rax+tensor.type],8
    jne .fa_launch_go
    cmp qword [rax+tensor.imma],0
    je .fa_launch_go
    ARG64_AT 0x40,[imma_q]
    ARG64_AT 0x48,[imma_sc]
    mov edi,k_attn_gate_256_half_q8
    mov rax,[snorm]
    mov [decode_q_input],rax
.fa_launch_go:
%endif
    mov dword [k_block_x],128
    mov dword [k_regs],64
    mov dword [k_shmem],0x1400
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov rsi,[nhead]
    call launch_ex

.fa_wo:

    ; WO: TP=1 adds directly into sx; TP>1 writes sdn + AllReduce #1 into sx!
    mov rdi,[r13+WO]
    mov rsi,[snorm]
    mov rdx,[sx]
    mov ecx,1
    cmp dword [tp_count],1
    jbe .wo_emit
    mov rdx,[sdn]
    xor ecx,ecx
.wo_emit:
    xor r8d,r8d
    xor r9d,r9d                     ; 1-warp/row (zero BAR.SYNC)
    call emit_fast_gemv
    cmp dword [tp_count],1
    jbe .ffn
    cmp qword [batch],1
    jne .wo_ar_plain
    cmp dword [dim],2048
    jne .wo_ar_plain
    mov rdi,[sdn]
    mov rsi,[r13+PN]
    mov rdx,[sx_norm]
    call emit_allreduce_fused_norm
    jmp .ffn_norm_done
.wo_ar_plain:
    mov rdi,[sdn]
    mov rsi,[sx]
    mov edx,1
    call emit_allreduce

.ffn:
    ; Post-attention RMSNorm: sx -> sx_norm
    mov rdi,[sx]
    mov rsi,[r13+PN]
    mov rdx,[sx_norm]
    mov rcx,[batch]
    call emit_rmsnorm
.ffn_norm_done:

    cmp qword [experts],0
    jne .moe

    ; --- Dense FFN (e.g. Qwen3.5-0.8B-Q8_0) ---
    cmp qword [batch],16
    jae .dense_sep                  ; Use HMMA Tensor Core GEMM for prefill!
    mov rax,[r13+DG]
    mov rbx,[r13+DU]
    cmp dword [rax+tensor.type],8
    jne .dense_sep
    cmp dword [rbx+tensor.type],8
    jne .dense_sep
    test dword [dim],255
    jnz .dense_sep
    ; Fused Q8_0 Gate+Up+SwiGLU reading sx_norm ONCE!
    mov r8,[weights]
    mov r9,[rax+tensor.offset]
    add r9,r8
    mov [args+0x00],r9              ; w_gate
    mov r9,[sx_norm]
    mov [args+0x08],r9              ; x
    mov r9,[sup]
    mov [args+0x10],r9              ; y
    mov r9d,[ffwidth]
    mov [args+0x18],r9d             ; M
    mov r10d,[dim]
    mov [args+0x1c],r10d            ; K
    mov r10,[rax+tensor.row]
    mov [args+0x20],r10d            ; row_stride
    mov r10,[rbx+tensor.offset]
    add r10,r8
    mov [args+0x28],r10             ; w_up
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov esi,[ffwidth]
    add esi,3
    shr esi,2
    OP_EX k_gemv_q8_swiglu_1w,rsi,128,64,1024
    jmp .dense_down

.dense_sep:
    mov rdi,[r13+DG]
    mov rsi,[sx_norm]
    mov rdx,[sgate]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    mov rdi,[r13+DU]
    mov rsi,[sx_norm]
    mov rdx,[sup]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    mov rax,[ffwidth]
    mov [temp],rax
    mov eax,[batch]
    mov [grid_y],eax
    VECTOR k_swiglu,[sup],[sgate],[sup],[temp],[temp]

.dense_down:
    ; Down + fused residual add directly into sx!
    mov rdi,[r13+DDW]
    mov rsi,[sup]
    mov rdx,[sx]
    mov ecx,1                       ; flags = add_res
    xor r8d,r8d
    xor r9d,r9d                     ; 1-warp/row (zero BAR.SYNC)
    call emit_fast_gemv
    jmp .next_layer

.moe:
%ifdef GA100_FUSE_DECODE
    mov dword [shared_gu_done],0
%endif
    ; --- Sparse MoE FFN (e.g. Qwen3.5-35B-A3B & test_model.py) ---
    ; 1. Fused Router (256 rows) + Shared-Expert Gate (1 row) in ONE QMD for decode;
    ;    for prefill (batch >= 16), dispatch HMMA F32 GEMM for ROUTER!
%ifdef GA100_FUSE_DECODE
    cmp dword [tp_count],1
    jbe .moe_rsgu_rank_ok
    cmp dword [cur_rank],0
    jne .moe_not_rsgu
.moe_rsgu_rank_ok:
    cmp qword [batch],1
    jne .moe_not_rsgu
    cmp dword [dim],2048
    jne .moe_not_rsgu
    mov rax,[sx_norm]
    cmp rax,[decode_q_input]
    jne .moe_not_rsgu
    mov rax,[r13+ROUTER]
    cmp dword [rax+tensor.type],0
    jne .moe_not_rsgu
    mov rbx,[r13+SROUTER]
    cmp dword [rbx+tensor.type],0
    jne .moe_not_rsgu
    mov rcx,[r13+SG]
    cmp dword [rcx+tensor.type],8
    jne .moe_not_rsgu
    cmp qword [rcx+tensor.imma],0
    je .moe_not_rsgu
    mov rdx,[r13+SU]
    cmp dword [rdx+tensor.type],8
    jne .moe_not_rsgu
    cmp qword [rdx+tensor.imma],0
    je .moe_not_rsgu
    mov r8,[weights]
    mov r9,[rax+tensor.offset]
    add r9,r8
    mov [args+0x00],r9              ; w_router
    ARG64_AT 0x08,[sx_norm]
    ARG64_AT 0x10,[sroute]
    ARG32_AT 0x18,[experts]
    mov r9,[rbx+tensor.offset]
    add r9,r8
    mov [args+0x20],r9              ; w_srouter
    ARG64_AT 0x28,[ssroute]
    mov r9,[rcx+tensor.imma]
    add r9,[imma_base]
    mov [args+0x30],r9              ; w_sg_imma
    mov r9,[rdx+tensor.imma]
    add r9,[imma_base]
    mov [args+0x38],r9              ; w_su_imma
    ARG64_AT 0x40,[sgate]
    ARG64_AT 0x48,[imma_q]
    ARG64_AT 0x50,[imma_sc]
    mov dword [grid_y],1
    mov dword [grid_z],1
    mov rsi,[experts]
    inc rsi
    add rsi,[sharedwidth]
    OP_EX k_router_shared_gu_2048,rsi,128,48,1024
    mov dword [shared_gu_done],1
    jmp .moe_topk
.moe_not_rsgu:
%endif
    cmp qword [batch],16
    jae .moe_sep_router
    mov rax,[r13+ROUTER]
    mov rbx,[r13+SROUTER]
    cmp dword [rax+tensor.type],0
    jne .moe_sep_router
    cmp dword [rbx+tensor.type],0
    jne .moe_sep_router
    mov r8,[weights]
    mov r9,[rax+tensor.offset]
    add r9,r8
    mov [args+0x00],r9              ; w0 = ROUTER
    mov r9,[sx_norm]
    mov [args+0x08],r9              ; x
    mov r9,[sroute]
    mov [args+0x10],r9              ; y0 = sroute
    mov r9d,[experts]
    mov [args+0x18],r9d             ; M0
    mov r10d,[dim]
    mov [args+0x1c],r10d            ; K
    mov r10,[rax+tensor.row]
    mov [args+0x20],r10d            ; row_stride
    mov r10,[rbx+tensor.offset]
    add r10,r8
    mov [args+0x28],r10             ; w1 = SROUTER
    mov r10,[ssroute]
    mov [args+0x30],r10             ; y1 = ssroute
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov rsi,[experts]
    inc rsi
    cmp qword [dim],2048
    jne .router_gemv
    cmp qword [batch],1
    jne .router_gemv
    OP_EX k_router_gemv2048,rsi,256,40,1024
    jmp .moe_topk
.router_gemv:
    OP_EX k_gemv_f32_4w,rsi,128,48,1024
    jmp .moe_topk

.moe_sep_router:
    mov rdi,[r13+ROUTER]
    mov rsi,[sx_norm]
    mov rdx,[sroute]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    mov rdi,[r13+SROUTER]
    mov rsi,[sx_norm]
    mov rdx,[ssroute]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv

.moe_topk:
    mov dword [route_deferred],0
    cmp qword [experts],256
    ja .moe_topk_legacy
    cmp qword [topk],32
    ja .moe_topk_legacy
    ARG64_AT 0x00,[sroute]
    ARG64_AT 0x08,[sids]
    ARG64_AT 0x10,[sprob]
    ARG32_AT 0x18,[experts]
    ARG32_AT 0x1c,[topk]
    ARG32_AT 0x20,[expert_scale]
    mov dword [grid_y],1
    mov dword [grid_z],1
%ifndef GA100_FUSE_DECODE
    cmp dword [tp_count],1
    ja .router_general
%endif
    cmp qword [batch],1
    jne .router_general
    cmp qword [experts],256
    jne .router_general
    cmp qword [topk],8
    jne .router_general
    cmp byte [use_imma],0
    je .router_general
    cmp dword [dim],1024
    jb .router_general
    test dword [dim],255
    jnz .router_general
    mov rax,[r13+EG]
    cmp dword [rax+tensor.type],12
    jne .router_general
    mov rax,[r13+EU]
    cmp dword [rax+tensor.type],12
    jne .router_general
%ifdef GA100_FUSE_DECODE
    mov eax,2
    mov ecx,3
    cmp dword [tp_count],1
    cmova eax,ecx
    mov [route_deferred],eax
    jmp .moe_gu
%else
    mov dword [route_deferred],1
    OP_EX k_router_rank256,32,256,40,1024
    jmp .moe_gu
%endif
.router_general:
    OP_EX k_moe_router_topk_256,[batch],256,32,1024
    jmp .moe_gu
.moe_topk_legacy:
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    ARG 0,[sroute]
    ARG 1,[sids]
    ARG 2,[sprob]
    ARG 3,[experts]
    ARG 4,[topk]
    ARG 5,[expert_scale]
    OP k_moe_router_topk_sm86,1
.moe_gu:
    mov rax,[sids]
    mov [active_sids],rax
    mov rax,[sprob]
    mov [active_sprob],rax
    mov rax,[topk]
    mov [active_topk],rax
    cmp dword [tp_count],1
    jbe .moe_slots_ready
%ifdef GA100_FUSE_DECODE
    cmp dword [route_deferred],3
    je .moe_tp_deferred
%endif
    ; Slot-parallel MoE compaction: select ONLY slots s % TP == cur_rank
    ARG64_AT 0x00,[sids]
    ARG64_AT 0x08,[sprob]
    ARG64_AT 0x10,[sids_tp]
    ARG64_AT 0x18,[sprob_tp]
    mov rax,[batch]
    imul rax,[topk_local]
    mov [args+0x20],eax             ; total_local
    ARG32_AT 0x24,[full_topk]
    ARG32_AT 0x28,[topk_local_shift]
    ARG32_AT 0x2c,[tp_shift]
    ARG32_AT 0x30,[cur_rank]
    mov dword [grid_y],1
    mov dword [grid_z],1
    mov esi,[args+0x20]
    add esi,127
    shr esi,7
    OP_EX k_moe_slice_slots_sm80,rsi,128,32,1024
.moe_tp_deferred:
    mov rax,[sids_tp]
    mov [active_sids],rax
    mov rax,[sprob_tp]
    mov [active_sprob],rax
    mov rax,[topk_local]
    mov [active_topk],rax
.moe_slots_ready:
    ; Check if Grouped MoE Tensor Core HMMA Prefill applies!
    ; Conditions: batch >= 16, experts <= 256, topk in [1..32],
    ;             EG & EU are Q4_K (12), ED is Q5_K (13), ffwidth % 256 == 0, dim % 256 == 0.
    cmp qword [batch],16
    jb .moe_decode_gu
    cmp qword [experts],256
    ja .moe_decode_gu
    cmp qword [topk],1
    jb .moe_decode_gu
    cmp qword [topk],32
    ja .moe_decode_gu
    test dword [ffwidth],255
    jnz .moe_decode_gu
    test dword [dim],255
    jnz .moe_decode_gu
    mov rax,[r13+EG]
    mov rbx,[r13+EU]
    mov rcx,[r13+ED]
    cmp dword [rax+tensor.type],12
    jne .moe_decode_gu
    cmp dword [rbx+tensor.type],12
    jne .moe_decode_gu
    cmp dword [rcx+tensor.type],13
    je .moe_hmma_down_ok
    cmp dword [rcx+tensor.type],12
    jne .moe_decode_gu
.moe_hmma_down_ok:

    ; === MILESTONE B2: Parallel 64-CTA VOTE+POPC Bucketing + Grouped MoE HMMA Prefill ===
    ; 2a-1. Parallel 1-warp/expert histogram -> s_exp_cnt
    mov rbx,[batch]
    imul rbx,[active_topk]          ; rbx = total_slots (preserved across OP_EX!)
    ARG64_AT 0x00,[active_sids]
    ARG64_AT 0x08,[s_exp_cnt]
    mov [args+0x10],ebx             ; total_slots
    ARG32_AT 0x14,[experts]
    mov dword [grid_y],1
    mov dword [grid_z],1
    mov rsi,[experts]
    add rsi,3
    shr rsi,2                       ; ceil(experts / 4) CTAs (64 on 35B!)
    OP_EX k_moe_bucket_p1_cnt,rsi,128,32,1024

    ; 2a-2. 256-thread ping-pong Kogge-Stone exclusive prefix sum -> s_exp_off
    ARG64_AT 0x00,[s_exp_cnt]
    ARG64_AT 0x08,[s_exp_off]
    ARG32_AT 0x10,[experts]
    OP_EX k_moe_bucket_p2_scan,1,256,32,2048

    ; 2a-3. Parallel 1-warp/expert deterministic VOTE+POPC scatter
    ARG64_AT 0x00,[active_sids]
    ARG64_AT 0x08,[active_sprob]
    ARG64_AT 0x10,[s_exp_cnt]
    ARG64_AT 0x18,[s_exp_off]
    ARG64_AT 0x20,[s_sorted_tok]
    ARG64_AT 0x28,[s_sorted_slot]
    ARG64_AT 0x30,[s_sorted_prob]
    mov [args+0x38],ebx             ; total_slots
    ARG32_AT 0x3c,[experts]
    ARG32_AT 0x40,[active_topk]
    mov rcx,[active_topk]
    xor eax,eax
    cmp rcx,2
    jb .bk_magic_ok
    mov rax,0x100000000
    lea rax,[rax+rcx-1]
    xor edx,edx
    div rcx
.bk_magic_ok:
    mov [args+0x44],eax             ; topk_magic
    mov rsi,[experts]
    add rsi,3
    shr rsi,2
    OP_EX k_moe_bucket_p3_scatter,rsi,128,48,1024

    ; Grouped Gate and Up share one CTA and a 16 KiB FP32 gate tile.
    mov r8,[weights]
    mov rbx,[r13+EG]
    ARG64_AT 0x00,[sup]
    mov r9,[rbx+tensor.offset]
    add r9,r8
    mov [args+0x08],r9
    ARG64_AT 0x10,[sx_norm]
    WEIGHT_VA 0x18,[r13+EU]
    ARG64_AT 0x20,[s_exp_cnt]
    ARG64_AT 0x28,[s_exp_off]
    ARG64_AT 0x30,[s_sorted_tok]
    ARG32_AT 0x38,[ffwidth]
    ARG32_AT 0x3c,[dim]
    mov r9,[rbx+tensor.row]
    mov [args+0x40],r9d
    mov eax,[batch]
    imul eax,[active_topk]
    shr eax,6
    add eax,[experts]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov dword [k_block_x],256
    mov dword [k_regs],128
    mov dword [k_shmem],0x8000
    mov dword [k_smem_cfg],17
    mov dword [k_prefetch],12288
    mov rsi,[ffwidth]
    shr rsi,6
    mov edi,k_moe_grouped_q4k_hmma
    call launch_ex

    ; 2d. Grouped Down Q5_K HMMA + Prob + Scatter -> s_moe_out
    mov r8,[weights]
    mov rcx,[r13+ED]
    ARG64_AT 0x00,[s_moe_out]
    mov r9,[rcx+tensor.offset]
    add r9,r8
    mov [args+0x08],r9
    ARG64_AT 0x10,[sup]
    ARG64_AT 0x18,[s_sorted_slot]
    ARG64_AT 0x20,[s_exp_cnt]
    ARG64_AT 0x28,[s_exp_off]
    ARG64_AT 0x30,[s_sorted_prob]
    ARG32_AT 0x38,[dim]
    ARG32_AT 0x3c,[ffwidth]
    mov r9,[rcx+tensor.row]
    mov [args+0x40],r9d
    mov eax,[batch]
    imul eax,[active_topk]
    shr eax,6
    add eax,[experts]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],128
    mov dword [k_shmem],0x4000
    mov dword [k_smem_cfg],17
    mov dword [k_prefetch],12288
    mov rsi,[dim]
    shr rsi,6
    mov edi,k_moe_grouped_q5k_hmma
    mov eax,k_moe_grouped_q4k_down_hmma
    cmp dword [rcx+tensor.type],12
    cmove edi,eax
    call launch_ex

    ; 2e. Deterministic 128-bit Scatter-Add (TP=1 -> sx) or Scatter-Sum (TP>1 -> srouted)
    mov rax,[sx]
    mov edi,k_moe_scatter_add
    cmp dword [tp_count],1
    jbe .msa_go
    mov rax,[srouted]
    mov edi,k_moe_scatter_sum_sm80
.msa_go:
    mov [args+0x00],rax
    ARG64_AT 0x08,[s_moe_out]
    ARG32_AT 0x10,[dim]
    ARG32_AT 0x14,[active_topk]
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov rsi,[dim]
    add rsi,511
    shr rsi,9
    OP_EX edi,rsi,128,32,0x400
    jmp .moe_shared

.moe_decode_gu:
    ; 2. Routed Experts Gate + Up + SwiGLU (parallel grid_y = topk!)
    mov rax,[r13+EG]
    mov rbx,[r13+EU]
    cmp dword [rax+tensor.type],12
    jne .moe_legacy_gu
    cmp dword [rbx+tensor.type],12
    jne .moe_legacy_gu
    cmp byte [use_imma],0
    je .gu_float
    cmp qword [batch],1
    jne .gu_float
    cmp dword [dim],1024
    jb .gu_float
    test dword [dim],255
    jnz .gu_float
    mov rdi,[sx_norm]
    mov ecx,[dim]
    call emit_decode_quant
    ARG64_AT 0x00,[sup]
    WEIGHT_VA 0x08,[r13+EG]
    ARG64_AT 0x10,[imma_q]
    ARG32_AT 0x18,[ffwidth]
    ARG32_AT 0x1c,[dim]
    mov rax,[r13+EG]
    ARG32_AT 0x20,[rax+tensor.row]
    WEIGHT_VA 0x28,[r13+EU]
    ARG64_AT 0x30,[imma_sc]
    ARG64_AT 0x38,[active_sids]
    mov eax,[active_topk]
    mov [grid_y],eax
    mov rsi,[ffwidth]
    add rsi,3
    shr rsi,2
    mov edi,k_moe_gate_up_dp4a
    cmp dword [route_deferred],0
    je .emit_quant_gu
    ARG64_AT 0x40,[sprob]
    ARG32_AT 0x48,[expert_scale]
    mov edi,k_moe_gate_up_dp4a_softmax
%ifdef GA100_FUSE_DECODE
    cmp dword [route_deferred],2
    jne .chk_tp_topk
    ARG64_AT 0x50,[sroute]
    mov edi,k_moe_gate_up_dp4a_topk
    jmp .emit_quant_gu
.chk_tp_topk:
    cmp dword [route_deferred],3
    jne .emit_quant_gu
    ARG64_AT 0x40,[sprob_tp]
    ARG64_AT 0x50,[sroute]
    ARG32_AT 0x58,[tp_count]
    ARG32_AT 0x5c,[cur_rank]
    ARG32_AT 0x60,[tp_shift]
    mov edi,k_moe_gate_up_dp4a_topk_tp
%endif
.emit_quant_gu:
    OP_EX edi,rsi,128,56,1024
    mov dword [grid_y],1
    jmp .moe_down
.gu_float:
    mov r8,[weights]
    mov r9,[rax+tensor.offset]
    add r9,r8
    mov [args+0x00],r9              ; w_gate
    mov r9,[rbx+tensor.offset]
    add r9,r8
    mov [args+0x08],r9              ; w_up
    mov r9,[rax+tensor.row]
    mov [args+0x30],r9d
    ARG64_AT 0x10,[sx_norm]
    ARG64_AT 0x18,[sup]
    ARG64_AT 0x20,[active_sids]
    ARG32_AT 0x28,[ffwidth]
    ARG32_AT 0x2c,[dim]
    ARG32_AT 0x34,[active_topk]
    mov eax,[active_topk]
    mov [grid_y],eax
    mov eax,[batch]
    mov [grid_z],eax
    mov rsi,[ffwidth]
    add rsi,3
    shr rsi,2
    OP_EX k_moe_gate_up_swiglu_q4k,rsi,128,64,1024
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    jmp .moe_down

.moe_legacy_gu:
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov rdx,[r13+EU]
    mov rcx,[r13+EG]
    mov eax,[rdx+tensor.type]
    cmp eax,[rcx+tensor.type]
    jne .mixed_gate_up
    mov rax,[rdx+tensor.offset]
    add rax,[weights]
    mov [args+80],rax
    GEMV [r13+EG],[sx_norm],[sup],[active_topk],1,1,expert_gate_up_types
    jmp .moe_down
.mixed_gate_up:
    GEMV [r13+EG],[sx_norm],[sgate],[active_topk],1,1
    GEMV [r13+EU],[sx_norm],[sup],[active_topk],1,1
    mov rax,[ffwidth]
    imul rax,[active_topk]
    mov [temp],rax
    VECTOR k_swiglu,[sup],[sgate],[sup],[temp],[temp]

.moe_down:
    ; 3. Routed Experts Down + Weighted Accumulate directly into sx!
    mov rax,[r13+ED]
    cmp dword [rax+tensor.type],13
    je .moe_down_fast
    cmp dword [rax+tensor.type],12
    jne .moe_legacy_down
.moe_down_fast:
    mov r8,[weights]
    mov r9,[rax+tensor.offset]
    add r9,r8
    mov [args+0x00],r9              ; w_down (Q5_K or Q4_K)
    mov r9,[rax+tensor.row]
    mov [args+0x30],r9d
    ARG64_AT 0x08,[sup]
    mov r9,[sx]
    mov edx,1
    cmp dword [tp_count],1
    jbe .md_dst_ok
    mov r9,[srouted]
    xor edx,edx
.md_dst_ok:
    mov [args+0x10],r9
    ARG64_AT 0x18,[active_sids]
    ARG64_AT 0x20,[active_sprob]
    ARG32_AT 0x28,[dim]
    ARG32_AT 0x2c,[ffwidth]
    ARG32_AT 0x34,[active_topk]
    mov [args+0x38],edx             ; add_res = 1 (TP=1) or 0 (TP>1 -> srouted)
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov rsi,[dim]
    add rsi,3
    shr rsi,2
    mov rcx,[r13+ED]
    mov edi,k_moe_down_q5k_accum
    mov eax,k_moe_down_q4k_accum
    cmp dword [rcx+tensor.type],12
    cmove edi,eax
%ifdef GA100_FUSE_DECODE
    cmp dword [tp_count],1
    jbe .dn_sh_rank_ok
    cmp dword [cur_rank],0
    jne .dn_not_shared
.dn_sh_rank_ok:
    cmp edi,k_moe_down_q5k_accum
    jne .dn_not_shared
    cmp qword [batch],1
    jne .dn_not_shared
    cmp dword [shared_gu_done],0
    je .dn_not_shared
    cmp qword [sharedwidth],512
    jne .dn_not_shared
    mov rax,[r13+SD]
    cmp dword [rax+tensor.type],8
    jne .dn_not_shared
    cmp qword [rax+tensor.imma],0
    je .dn_not_shared
    mov rax,[rax+tensor.imma]
    add rax,[imma_base]
    mov [args+0x40],rax             ; w_sd_imma (c0[0x1a0])
    ARG64_AT 0x48,[sgate]           ; sgate_va  (c0[0x1a8])
    ARG64_AT 0x50,[ssroute]         ; ssroute   (c0[0x1b0])
    cmp dword [tp_count],1
    ja .dn_sh_tp
    OP_EX k_moe_down_q5k_shared512,rsi,128,64,1024
    jmp .next_layer
.dn_sh_tp:
    OP_EX k_moe_down_q5k_shared512_tp,rsi,128,72,1024
    jmp .moe_allreduce
.dn_not_shared:
%endif
    OP_EX edi,rsi,128,64,1024
    jmp .moe_shared

.moe_legacy_down:
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    ARG 10,[active_sprob]
    GEMV [r13+ED],[sup],[srouted],[active_topk],[active_topk],1,expert_down_types
    cmp dword [tp_count],1
    ja .moe_shared
    mov rcx,[dim]
    imul rcx,[batch]
    mov rdi,[sx]
    mov rsi,[srouted]
    mov rdx,[sx]
    call emit_vec_add

.moe_shared:
    cmp dword [tp_count],1
    jbe .moe_shared_go
    cmp dword [cur_rank],0
    jne .moe_allreduce              ; Ranks 1..TP-1 skip Shared Expert completely!
.moe_shared_go:
%ifdef PROFILE_QMD
    mov dword [profile_group],0x80000000
%endif
%ifdef GA100_FUSE_DECODE
    cmp dword [shared_gu_done],0
    jne .sh_down
%endif
    ; 4. Shared Expert Gate + Up + SwiGLU -> sgate
    cmp qword [batch],16
    jae .sh_legacy_gu               ; Use HMMA Tensor Core GEMM for prefill!
    mov rax,[r13+SG]
    mov rbx,[r13+SU]
    cmp dword [rax+tensor.type],8
    jne .sh_legacy_gu
    cmp dword [rbx+tensor.type],8
    jne .sh_legacy_gu
    test dword [dim],255
    jnz .sh_legacy_gu
    mov r8,[weights]
    mov r9,[rax+tensor.offset]
    add r9,r8
    mov [args+0x00],r9
    mov r9,[rax+tensor.row]
    mov [args+0x20],r9d
    mov r9,[rbx+tensor.offset]
    add r9,r8
    mov [args+0x28],r9
    ARG64_AT 0x08,[sx_norm]
    ARG64_AT 0x10,[sgate]
    ARG32_AT 0x18,[sharedwidth]
    ARG32_AT 0x1c,[dim]
    mov eax,[batch]
    mov [grid_y],eax
    mov dword [grid_z],1
    cmp qword [batch],1
    jne .sh_float
    cmp dword [dim],2048
    jne .sh_float
    mov rax,[sx_norm]
    cmp rax,[decode_q_input]
    jne .sh_float
    mov rax,[r13+SG]
    mov rax,[rax+tensor.imma]
    test rax,rax
    jz .sh_float
    add rax,[imma_base]
    mov [args+0x00],rax
    mov rax,[rbx+tensor.imma]
    add rax,[imma_base]
    mov [args+0x28],rax
    ARG64_AT 0x70,[imma_q]
    ARG64_AT 0x78,[imma_sc]
    OP_EX k_shared_gu_q8_dp4a,[sharedwidth],128,48,1024
    jmp .sh_down
.sh_float:
    ; 4-warp/row for sharedwidth=512 (2048 warps = 25 warps/SM) when dim>=1024!
    cmp qword [dim],1024
    jb .sh_gu_1w
    OP_EX k_gemv_q8_swiglu_4w,[sharedwidth],128,64,1024
    jmp .sh_down
.sh_gu_1w:
    mov rsi,[sharedwidth]
    add rsi,3
    shr rsi,2
    OP_EX k_gemv_q8_swiglu_1w,rsi,128,64,1024
    jmp .sh_down

.sh_legacy_gu:
    mov rdi,[r13+SG]
    mov rsi,[sx_norm]
    mov rdx,[sgate]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    mov rdi,[r13+SU]
    mov rsi,[sx_norm]
    mov rdx,[sup]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    mov rax,[sharedwidth]
    mov [temp],rax
    mov eax,[batch]
    mov [grid_y],eax
    VECTOR k_swiglu,[sup],[sgate],[sgate],[temp],[temp]

.sh_down:
    ; 5. Shared Expert Down * sigmoid(ssroute) + residual add into sx (TP=1) or srouted (TP>1 rank 0)
    mov rdi,[r13+SD]
    mov rsi,[sgate]
    mov rdx,[sx]
    cmp dword [tp_count],1
    jbe .sh_dn_go
    mov rdx,[srouted]
.sh_dn_go:
    mov ecx,3                       ; flags = add_res | mul_sigmoid(ssroute)!
    mov r8,[ssroute]
    xor r9d,r9d                     ; K=512 -> 1-warp/row 2-stage pipelined!
    call emit_fast_gemv

.moe_allreduce:
    cmp dword [tp_count],1
    jbe .next_layer
    cmp qword [batch],1
    jne .moe_ar_plain
    cmp dword [dim],2048
    jne .moe_ar_plain
    lea rax,[r12+1]
    cmp rax,[nlayer]
    jae .moe_ar_final
    mov rdi,[srouted]
    mov rsi,[r13+320+AN]
    mov rdx,[sx_norm]
    call emit_allreduce_fused_norm
    mov byte [attn_norm_fused],1
    jmp .next_layer
.moe_ar_final:
    mov rdi,[srouted]
    mov rsi,[final_norm]
    mov rdx,[snorm]
    call emit_allreduce_fused_norm
    mov byte [final_norm_fused],1
    jmp .next_layer
.moe_ar_plain:
    mov rdi,[srouted]
    mov rsi,[sx]
    mov edx,1
    call emit_allreduce

.next_layer:
%ifdef PROFILE_QMD
    mov dword [profile_group],0
%endif
    inc r12
    add r13,320
    add r14,16
    cmp r12,[nlayer]
    jb .layer

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; Emit final RMSNorm + LM head + fast 2-stage Argmax (reads RDI = head_in VA).
emit_project_head:
    mov qword [batch],1
    mov dword [grid_y],1
    mov dword [grid_z],1
    mov qword [imma_input],0
    cmp byte [final_norm_fused],0
    je .eph_norm
    mov byte [final_norm_fused],0
    jmp .eph_head
.eph_norm:
    mov qword [decode_q_input],0
    mov rsi,[final_norm]
    mov rdx,[snorm]
    mov ecx,1
    call emit_rmsnorm
.eph_head:
    mov rdi,[lm_head]
    mov rsi,[snorm]
    mov rdx,[logits]
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    jmp emit_fast_gemv

emit_argmax:
    mov dword [grid_y],1
    mov dword [grid_z],1
    ARG64_AT 0x00,[logits]
    ARG64_AT 0x08,[sgate]
    ARG32_AT 0x10,[vocab_local]
    OP_EX k_argmax_fast_p1,128,256,32,1024
    ARG64_AT 0x00,[sgate]
    cmp dword [tp_count],1
    ja .am_tp
    mov rax,[state_va]
    add rax,12
    mov [args+0x08],rax
    mov dword [args+0x10],128
    OP_EX k_argmax_fast_p2,1,128,32,1024
    ret
.am_tp:
    mov ecx,[cur_rank]
    lea rax,[g_ar_sys_va]
    mov rax,[rax+rcx*8]
    add rax,AR_ARGMAX_OFF
    mov rdx,rcx
    shl rdx,6
    add rax,rdx
    mov [args+0x08],rax             ; g_ar_sys_va[r] + AR_ARGMAX_OFF + r*64
    mov dword [args+0x10],128
    mov eax,[vocab_local]
    imul eax,ecx
    mov [args+0x14],eax             ; vocab_base = rank * vocab_local
    OP_EX k_argmax_p2_tp_sm80,1,128,32,1024
    ret

; Return global winning token ID in EAX (reduces across TP ranks on CPU in ~10ns).
reduce_tp_argmax:
    cmp dword [tp_count],1
    ja .red_tp
    mov rdx,[state_va]
    mov eax,[rdx+12]
    ret
.red_tp:
    lfence
    mov r8,[g_ar_cpu]
    add r8,AR_ARGMAX_OFF
    movss xmm0,[r8]                 ; best_val = rank 0 val
    mov eax,[r8+4]                  ; best_id  = rank 0 global_id
    mov ecx,1
.red_lp:
    cmp ecx,[tp_count]
    jae .red_done
    mov rdx,rcx
    shl rdx,6
    movss xmm1,[r8+rdx]
    ucomiss xmm1,xmm0
    jbe .red_next                   ; strict > breaks ties by ascending rank/token ID
    movaps xmm0,xmm1
    mov eax,[r8+rdx+4]
.red_next:
    inc ecx
    jmp .red_lp
.red_done:
    ret

; Gather full [0..vocab) FP32 logits into a host-readable buffer -> returns RAX = host ptr.
gather_logits_to_host:
    cmp dword [tp_count],1
    ja .gl_tp
    mov rdi,[stage]
    mov rsi,[logits]
    mov rdx,[vocab]
    shl rdx,2
    call gpu_dma_copy
    mov rax,[stage]
    ret
.gl_tp:
    push rbx
    push r12
    mov r12,[vocab_local]
    shl r12,2                       ; bytes per rank
    xor ebx,ebx
.gl_lp:
    cmp ebx,[tp_count]
    jae .gl_done
    mov edi,ebx
    call select_rank
    lea rdi,[g_ar_sys_va]
    mov rdi,[rdi+rbx*8]
    add rdi,AR_LOGITS_OFF
    mov rax,rbx
    imul rax,r12
    add rdi,rax
    mov rsi,[logits]
    mov rdx,r12
    call gpu_dma_copy
    inc ebx
    jmp .gl_lp
.gl_done:
    xor edi,edi
    call select_rank
    lfence
    mov rax,[g_ar_cpu]
    add rax,AR_LOGITS_OFF
    pop r12
    pop rbx
    ret

; Build reusable persistent decode QMD graph across ALL TP ranks.
build_decode_graph:
    push rbx
    xor ebx,ebx
.bdg_lp:
    cmp ebx,[tp_count]
    jae .bdg_done
    mov edi,ebx
    call select_rank
    cmp qword [position],1024
    setae byte [dec_long]
    mov rax,[dec_pool]
    mov [target_pool],rax
    mov qword [pending],0
    mov qword [batch],1
    mov rdi,[state_va]              ; token_id lives at [state_va + 0]!
    call emit_forward_layers
    mov rax,[pending]
    mov [dec_fwd_cnt],rax
    mov rdi,[sx]                    ; single-token hidden state at [sx]
    call emit_project_head
    call emit_argmax
    call bake_decode_pool
    mov rax,[qmd_pool]
    mov [target_pool],rax
    inc ebx
    jmp .bdg_lp
.bdg_done:
    xor edi,edi
    call select_rank
    pop rbx
    ret

; Fast single-token decode + argmax across ALL TP ranks in ONE BAR0 doorbell ring/rank!
; EDI = input token ID -> returns EAX = next greedy token ID.
decode_step_and_head:
    mov eax,edi
    cmp rax,[vocab]
    jae bad_vocab
    mov rcx,[position]
    inc rcx
    cmp rcx,[max_seq]
    ja .capacity
    push rbx
    push r12
    push r13
    mov r12d,eax                    ; token_id
    mov qword [batch],1
    call compute_rope_angles_host
    mov r13,rax                     ; rope_bytes
    xor ebx,ebx
.dsh_prep:
    cmp ebx,[tp_count]
    jae .dsh_go
    mov edi,ebx
    call select_rank
    mov rdx,[state_va]
    mov [rdx],r12d                  ; state[0] = token_id
    mov ecx,[position]
    mov [rdx+4],ecx                 ; state[4] = start_pos
    mov dword [rdx+8],1             ; state[8] = batch = 1
    mov rdi,[rope_va]
    lea rsi,[rope_host]
    mov rdx,r13
    call stream_to_gpu
    mov rax,[sx]
    mov [head_in],rax
    inc ebx
    jmp .dsh_prep
.dsh_go:
    xor edi,edi
    call select_rank
    sfence
    mov edi,1                       ; run full forward + head + argmax!
    call run_decode_pool
    inc qword [position]
    pop r13
    pop r12
    pop rbx
    jmp reduce_tp_argmax
.capacity:
    lea rdi,[seq_err]
    jmp fatal

; Process a chunk at the current absolute position. RSI = host token IDs,
; EDX = token count. Uses persistent dec_pool when EDX == 1!
forward:
    test edx,edx
    jz bad_shape
    cmp edx,CHUNK
    ja bad_shape
    xor ecx,ecx
.ids:
    mov eax,[rsi+rcx*4]
    cmp rax,[vocab]
    jae bad_vocab
    inc ecx
    cmp ecx,edx
    jb .ids
    mov [batch],rdx
    mov rax,[position]
    add rax,rdx
    cmp rax,[max_seq]
    ja .capacity

%ifdef PROFILE_SINGLE
    jmp .dynamic_batch              ; include one-token layer times in the trace
%else
    cmp edx,1
    jne .dynamic_batch
%endif
    ; Fast path: single-token forward via pre-baked persistent dec_pool!
    push rbx
    push r12
    push r13
    mov r12d,[rsi]                  ; token_id
    call compute_rope_angles_host
    mov r13,rax
    xor ebx,ebx
.f1_prep:
    cmp ebx,[tp_count]
    jae .f1_go
    mov edi,ebx
    call select_rank
    mov rdx,[state_va]
    mov [rdx],r12d
    mov ecx,[position]
    mov [rdx+4],ecx
    mov dword [rdx+8],1
    mov rdi,[rope_va]
    lea rsi,[rope_host]
    mov rdx,r13
    call stream_to_gpu
    mov rax,[sx]
    mov [head_in],rax
    inc ebx
    jmp .f1_prep
.f1_go:
    xor edi,edi
    call select_rank
    sfence
    xor edi,edi                     ; forward only (head_in = sx)
    call run_decode_pool
    inc qword [position]
    pop r13
    pop r12
    pop rbx
    ret

.dynamic_batch:
    cmp dword [tp_count],1
    ja .dynamic_tp
    mov rdi,[token_ids_va]
    mov rcx,rdx
    rep movsd
    mov rdx,[state_va]
    mov ecx,[position]
    mov [rdx+4],ecx                 ; state[4] = start_pos
    mov eax,[batch]
    mov [rdx+8],eax                 ; state[8] = batch
    call compute_rope_angles
    sfence
    mov rax,[qmd_pool]
    mov [target_pool],rax
%ifdef PROFILE_QMD
    mov edi,k_profile_marker
    mov esi,1
    call launch
%endif
    mov rdi,[token_ids_va]
    call emit_forward_layers
    mov rax,[batch]
    add [position],rax
    dec rax
    imul rax,[dim]
    shl rax,2
    add rax,[sx]
    mov [head_in],rax
    jmp flush_graph

.dynamic_tp:
    push rbx
    push r12
    push r13
    mov r12,rsi                     ; host token_ids ptr
    call compute_rope_angles_host
    mov r13,rax                     ; rope_bytes
    xor ebx,ebx
.dtp_lp:
    cmp ebx,[tp_count]
    jae .dtp_kick
    mov edi,ebx
    call select_rank
    mov rdi,[token_ids_va]
    mov rsi,r12
    mov rcx,[batch]
    rep movsd
    mov rdx,[state_va]
    mov ecx,[position]
    mov [rdx+4],ecx
    mov eax,[batch]
    mov [rdx+8],eax
    mov rdi,[rope_va]
    lea rsi,[rope_host]
    mov rdx,r13
    call stream_to_gpu
    sfence
    mov rax,[qmd_pool]
    mov [target_pool],rax
    mov qword [pending],0
    mov rdi,[token_ids_va]
    call emit_forward_layers
    mov rax,[batch]
    dec rax
    imul rax,[dim]
    shl rax,2
    add rax,[sx]
    mov [head_in],rax
    call stage_rank_graph
    inc ebx
    jmp .dtp_lp
.dtp_kick:
    call kick_and_wait_all_ranks
    mov rax,[batch]
    add [position],rax
    pop r13
    pop r12
    pop rbx
    ret
.capacity:
    lea rdi,[seq_err]
    jmp fatal

; Execute vocab-sharded head (+ optional argmax if EDI=1) across ALL TP ranks.
run_head_tp:
    push rbx
    push r12
    mov r12d,edi
    mov byte [final_norm_fused],0
    xor ebx,ebx
.rh_lp:
    cmp ebx,[tp_count]
    jae .rh_kick
    mov edi,ebx
    call select_rank
    mov rax,[qmd_pool]
    mov [target_pool],rax
    mov qword [pending],0
    mov rdi,[head_in]
    call emit_project_head
    test r12d,r12d
    jz .rh_stage
    call emit_argmax
.rh_stage:
    call stage_rank_graph
    inc ebx
    jmp .rh_lp
.rh_kick:
    call kick_and_wait_all_ranks
    pop r12
    pop rbx
    ret

project_head:
    cmp dword [tp_count],1
    ja .ph_tp
    mov rax,[qmd_pool]
    mov [target_pool],rax
    mov rdi,[head_in]
    jmp emit_project_head
.ph_tp:
    xor edi,edi
    jmp run_head_tp                 ; leaves pending=0 so caller's flush_graph is a clean no-op

greedy_head:
    cmp dword [tp_count],1
    ja .gh_tp
    call project_head
    call emit_argmax
    call flush_graph
    mov rdx,[state_va]
    mov eax,[rdx+12]
    ret
.gh_tp:
    mov edi,1
    call run_head_tp
    jmp reduce_tp_argmax

; Preserve the tensor pointers across the quantizer for multi-projection decode.
quant_multi_input:
    cmp byte [use_imma],0
    je .done
    test dword [dim],1023
    jnz .done
    push rax
    push rcx
    push rdx
    mov rdi,[sx_norm]
    mov ecx,[dim]
    call emit_decode_quant
    ARG64_AT 0x70,[imma_q]
    ARG64_AT 0x78,[imma_sc]
    pop rdx
    pop rcx
    pop rax
.done:
    ret

emit_decode_quant:
    ; RDI is the FP32 input and ECX is the number of elements.
    cmp rdi,[decode_q_input]
    je .done
    mov [decode_q_input],rdi
    ARG64_AT 0x00,[imma_q]
    ARG64_AT 0x08,[imma_sc]
    mov [args+0x10],rdi
    mov [args+0x18],ecx
    mov esi,ecx
    shr esi,8
    mov dword [grid_y],1
    mov dword [grid_z],1
    OP_EX k_quant_q8_1_vec,rsi,256,32,1024
.done:
    ret

; Each IMMA row holds K signed bytes followed by K/32 FP16 scales.
prepare_imma_weights:
    mov r15,[imma_total_bytes]
    test r15,r15
    jnz .alloc_slab
    cmp dword [cur_rank],0
    jne .done
    xor r12d,r12d
    xor r15d,r15d
    mov r13,tensor_index
.size:
    cmp dword [r13+tensor.type],8
    jne .next
    cmp dword [r13+tensor.experts],1
    jne .next
    test dword [r13+tensor.k],255
    jnz .next
    mov rax,[r13+tensor.name]
    cmp qword [rax],4
    jb .next
    cmp dword [rax+8],'blk.'
    jne .next
    inc r15
    mov [r13+tensor.imma],r15       ; relative offset + 1 (reusable across all TP ranks!)
    dec r15
    add r15,[r13+tensor.bytes]
.next:
    add r13,tensor_size
    inc r12
    cmp r12,[tensor_count]
    jb .size
    mov [imma_total_bytes],r15
    test r15,r15
    jz .done
.alloc_slab:
    mov rdi,r15
    xor esi,esi
    call alloc_checked
    mov r14,rax
    dec rax
    mov [imma_base],rax             ; so [t+tensor.imma] + [imma_base] == rank_va!
    mov rax,[qmd_pool]
    mov [target_pool],rax
    mov qword [pending],0
    xor r12d,r12d
    mov r13,tensor_index
.pack:
    mov rax,[r13+tensor.imma]
    test rax,rax
    jz .advance
    add rax,[imma_base]
    mov [args+0x00],rax
    mov rax,[r13+tensor.offset]
    add rax,[weights]
    mov [args+0x08],rax
    ARG32_AT 0x10,[r13+tensor.k]
    ARG32_AT 0x14,[r13+tensor.row]
    mov eax,[r13+tensor.n]
    mov [grid_y],eax
    mov dword [grid_z],1
    mov esi,[r13+tensor.k]
    shr esi,8
    OP_EX k_q8_planar,rsi,256,32,1024
.advance:
    add r13,tensor_size
    inc r12
    cmp r12,[tensor_count]
    jb .pack
    call flush_rank_graph
.done:
    ret
