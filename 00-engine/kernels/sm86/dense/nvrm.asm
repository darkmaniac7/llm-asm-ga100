; ============================================================================
; nvrm.asm - Pure x86-64 NASM NVIDIA Open Kernel Module (610.x) GPU Driver
;
; Zero libcuda.so. Zero libcudart. Zero libc. Zero C code.
; Talks directly to /dev/nvidiactl, /dev/nvidia<N>, and /dev/nvidia-uvm
; using raw Linux x86-64 syscalls (openat, ioctl, mmap, close).
;
; Exports:
;   gpu_init(rdi = gpu_index) -> rax (0 on success, <0 error stage code)
;   gpu_alloc(rdi = size, rsi = flags) -> rax = gpu_va (0 on fail), rdx = hMemory
;       flags bit 0: 1 = sysmem (uncached PCI), 0 = VRAM (GDDR6X)
;       flags bit 1: 1 = cpu_access (mmap at same VA -> CPU ptr == GPU VA!)
;       flags bit 2: 1 = contiguous
;       flags bit 3: 1 = force_low VA (<40-bit, required for semaphores/GPFIFO)
;       flags bit 4: 1 = write-combined CPU mapping
;   gpu_submit_compute(rdi = pushbuf_va, rsi = num_dwords) -> void
;   gpu_submit_copy(rdi = pushbuf_va, rsi = num_dwords) -> void
;   gpu_wait_u64(rdi = cpu_ptr_to_sem, rsi = target_val) -> void
;   gpu_fill_qmd_base(rdi = qmd_ptr, rsi = prog_va, rdx = prog_sz,
;                     rcx = cbuf0_va, r8 = regs_bar_packed, r9 = shmem_bytes)
;   g_gpu - global GPU context struct
; ============================================================================

bits 64
default rel

%include "nvrm_consts.inc"

; --- GPU Alloc Flags ---
%define GPU_ALLOC_SYSMEM    1
%define GPU_ALLOC_CPU       2
%define GPU_ALLOC_CONTIG    4
%define GPU_ALLOC_LOW_VA    8
%define GPU_ALLOC_WC        16
%define GPU_ALLOC_CACHED    32

; --- Global GPU Context Struct (g_gpu) ---
%define GPU_FD_CTL          0       ; int32
%define GPU_FD_UVM          4       ; int32
%define GPU_FD_UVM2         8       ; int32
%define GPU_FD_DEV          12      ; int32
%define GPU_HROOT           16      ; u32
%define GPU_HDEVICE         20      ; u32
%define GPU_HSUBDEV         24      ; u32
%define GPU_HVIRTMEM        28      ; u32
%define GPU_HVASPACE        32      ; u32
%define GPU_HCHGRP          36      ; u32
%define GPU_HCTXSHARE       40      ; u32
%define GPU_HUSERMODE       44      ; u32
%define GPU_HCH_COMP        48      ; u32
%define GPU_HOBJ_COMP       52      ; u32
%define GPU_HCH_COPY        56      ; u32
%define GPU_HOBJ_COPY       60      ; u32
%define GPU_TOKEN_COMP      64      ; u32
%define GPU_TOKEN_COPY      68      ; u32
%define GPU_MINOR           72      ; u32
%define GPU_DEV_INST        76      ; u32
%define GPU_ID              80      ; u32
%define GPU_LAST_ERR        84      ; u32 (NVRM / UVM rmStatus)
%define GPU_MMIO_PTR        88      ; u64 (BAR0 usermode CPU ptr; doorbell at +0x90)
%define GPU_GPFIFO_VA       96      ; u64 (3 MiB contiguous VRAM for rings+USERD)
%define GPU_GPFIFO_HMEM     104     ; u32
%define GPU_COMP_PUT        112     ; u64 (running put counter for compute GPFIFO)
%define GPU_COPY_PUT        120     ; u64 (running put counter for copy GPFIFO)
%define GPU_LOW_VA_CUR      128     ; u64 (bump allocator <40-bit)
%define GPU_HIGH_VA_CUR     136     ; u64 (bump allocator >=128GB)
%define GPU_LMEM_VA         144     ; u64 (shader local memory backing)
%define GPU_INIT_PB_VA      152     ; u64 (scratch pushbuffer + sem in sysmem, 64KB)
%define GPU_SEM_SEQ         160     ; u64 (monotonic semaphore counter)
%define GPU_UUID            168     ; 16 bytes
%define GPU_FB_SIZE         184     ; u64
; GPU_COMPUTE_CLASS (192), GPU_SASS_VERSION (196), GPU_CHAN_R595 (200) defined in nvrm_consts.inc
%define GPU_DEV_PATH        208     ; char[32] ("/dev/nvidiaX\0")
%define GPU_CTX_SIZE        256     ; power-of-2 stride (rank << 8)

; GPFIFO layout inside 3 MiB buffer:
;   Compute ring:  offset 0x000000 (0x10000 entries * 8B = 0x80000)
;   Compute USERD: offset 0x080000 (GPPut at +140)
;   Copy ring:     offset 0x100000 (0x10000 entries * 8B = 0x80000)
;   Copy USERD:    offset 0x180000 (GPPut at +140)
%define GPFIFO_NUM_ENTRIES  0x10000
%define GPFIFO_MASK         0x0ffff
%define GPFIFO_COMP_OFF     0x000000
%define GPFIFO_COMP_USERD   0x080000
%define GPFIFO_COPY_OFF     0x100000
%define GPFIFO_COPY_USERD   0x180000

section .rodata
str_dev_ctl:    db "/dev/nvidiactl", 0
str_dev_uvm:    db "/dev/nvidia-uvm", 0
str_dev_pfx:    db "/dev/nvidia", 0
str_p2p_fb:     db "[tp] P2P unavailable, falling back to coherent sysmem", 10, 0
str_p2p_mixed:  db "[tp] Mixed GPU models detected, using coherent sysmem instead of BAR1 P2P", 10, 0
str_numa_tpl:   db "/sys/bus/pci/devices/0000:00:00.0/numa_node", 0
hex_lower:      db "0123456789abcdef"

section .data
align 8
global g_gpu_ptr
global g_gpu_tp
global g_gpu_rank
g_gpu_ptr:      dq g_gpu
g_gpu_tp:       dd 1
g_gpu_rank:     dd 0

section .bss
alignb 64
global g_gpu
g_gpu:          resb GPU_CTX_SIZE * MAX_TP

; Shared process-wide UVM VA bump allocators & sorted PCI card table
alignb 8
g_low_va_cur:       resq 1
g_high_va_cur:      resq 1
g_sorted_cards:     resq 64
g_sorted_card_cnt:  resd 1

; Shared AllReduce / P2P buffers (16 MiB sysmem + optional 16 MiB rank-0 P2P VRAM)
alignb 8
global g_ar_cpu
global g_ar_va
global g_ar_sys_va
global g_ar_sys_s0
global g_ar_sys_s1
global g_ar_p2p_va
global g_ar_p2p_active
g_ar_cpu:           resq 1
g_ar_va:            resq MAX_TP
g_ar_sys_va:        resq MAX_TP
g_ar_sys_s0:        resq 1
g_ar_sys_s1:        resq 1
g_ar_p2p_va:        resq 1
g_ar_p2p_active:    resd 1
g_ar_sys_hmem:      resd 1
g_ar_sys_hmem1:     resd 1
g_ar_p2p_hmems:     resd MAX_TP
g_p2p_handles:      resd MAX_P2P_PAIRS

; Static ioctl scratch buffers (zero stack bloat!)
alignb 64
g_card_info:    resb CARDINFO_SIZE * 64         ; 4608 bytes
alignb 64
g_uvm_mapext:   resb UVM_MAPEXT_SIZE            ; 9264 bytes
alignb 64
g_tmp_params:   resb 512                        ; generic params scratch

section .text
global gpu_init
global gpu_init_multi
global gpu_set_rank
global gpu_enable_p2p
global gpu_alloc
global gpu_submit_compute
global gpu_submit_copy
global gpu_wait_u64
global gpu_fill_qmd_base
global gpu_dma_copy
global sys_write_str
global sys_write_stderr
global sys_print_u64
global sys_print_hex64

; ----------------------------------------------------------------------------
; Internal helpers
; ----------------------------------------------------------------------------

; zero_mem(rdi = ptr, rcx = bytes)
zero_mem:
    push    rdi
    xor     eax, eax
    rep     stosb
    pop     rdi
    ret

; open_rw(rdi = path) -> rax = fd (or <0)
open_rw:
    mov     rsi, rdi
    mov     rdi, AT_FDCWD
    mov     rdx, O_RDWR_CLOEXEC
    xor     r10d, r10d
    mov     eax, SYS_openat
    syscall
    ret

; do_ioctl(rdi = fd, rsi = req, rdx = arg) -> rax
do_ioctl:
    mov     eax, SYS_ioctl
    syscall
    ret

; open_gpu_dev_fd() -> rax = fd (opens /dev/nvidia<minor> and registers ctl_fd)
open_gpu_dev_fd:
    push    rbx
    sub     rsp, 16
    mov     rax, [rel g_gpu_ptr]
    lea     rdi, [rax + GPU_DEV_PATH]
    call    open_rw
    test    rax, rax
    js      .fail
    mov     rbx, rax
    mov     rcx, [rel g_gpu_ptr]
    mov     edx, [rcx + GPU_FD_CTL]
    mov     [rsp], edx
    mov     rdi, rbx
    mov     rsi, IOCTL_NV_REGISTER_FD
    mov     rdx, rsp
    call    do_ioctl
    test    rax, rax
    js      .fail_close
    mov     rax, rbx
    add     rsp, 16
    pop     rbx
    ret
.fail_close:
    mov     rdi, rbx
    mov     eax, SYS_close
    syscall
    mov     rax, -1
.fail:
    add     rsp, 16
    pop     rbx
    ret

; rm_alloc(edi = hParent, esi = hClass, rdx = pParams, ecx = paramsSize, r8d = hRoot) -> eax = hNew (0 on error)
rm_alloc:
    push    rbx
    sub     rsp, NVOS21_SIZE + 8        ; 40B -> aligned
    mov     dword [rsp + NVOS21_HROOT], r8d
    mov     dword [rsp + NVOS21_HPARENT], edi
    mov     dword [rsp + NVOS21_HNEW], 0
    mov     dword [rsp + NVOS21_HCLASS], esi
    mov     qword [rsp + NVOS21_PPARMS], rdx
    mov     dword [rsp + NVOS21_PARMSSIZE], ecx
    mov     dword [rsp + NVOS21_STATUS], 0

    mov     rbx, [rel g_gpu_ptr]
    mov     edi, [rbx + GPU_FD_CTL]
    mov     rsi, IOCTL_NV_RM_ALLOC
    mov     rdx, rsp
    call    do_ioctl
    test    rax, rax
    js      .err
    mov     eax, [rsp + NVOS21_STATUS]
    mov     [rbx + GPU_LAST_ERR], eax
    mov     [rel g_gpu + GPU_LAST_ERR], eax
    test    eax, eax
    jnz     .err
    mov     eax, [rsp + NVOS21_HNEW]
    add     rsp, NVOS21_SIZE + 8
    pop     rbx
    ret
.err:
    xor     eax, eax
    add     rsp, NVOS21_SIZE + 8
    pop     rbx
    ret

; rm_control(edi = hObject, esi = cmd, rdx = pParams, ecx = paramsSize) -> eax = status (0 = OK)
rm_control:
    push    rbx
    sub     rsp, NVOS54_SIZE + 8
    mov     rbx, [rel g_gpu_ptr]
    mov     eax, [rbx + GPU_HROOT]
    mov     dword [rsp + NVOS54_HCLIENT], eax
    mov     dword [rsp + NVOS54_HOBJECT], edi
    mov     dword [rsp + NVOS54_CMD], esi
    mov     dword [rsp + NVOS54_FLAGS], 0
    mov     qword [rsp + NVOS54_PARAMS], rdx
    mov     dword [rsp + NVOS54_PARAMSSIZE], ecx
    mov     dword [rsp + NVOS54_STATUS], 0

    mov     edi, [rbx + GPU_FD_CTL]
    mov     rsi, IOCTL_NV_RM_CONTROL
    mov     rdx, rsp
    call    do_ioctl
    test    rax, rax
    js      .err_sys
    mov     eax, [rsp + NVOS54_STATUS]
    mov     [rbx + GPU_LAST_ERR], eax
    mov     [rel g_gpu + GPU_LAST_ERR], eax
    add     rsp, NVOS54_SIZE + 8
    pop     rbx
    ret
.err_sys:
    mov     dword [rbx + GPU_LAST_ERR], eax
    mov     eax, -1
    add     rsp, NVOS54_SIZE + 8
    pop     rbx
    ret

; gpu_map_to_cpu(edi = hMemory, rsi = size, rdx = target_va_or_0, ecx = map_flags, r8d = is_sysmem) -> rax = cpu_addr (or <0)
gpu_map_to_cpu:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, NVOS33FD_SIZE + 8      ; 5 pushes + 64 + 8 = 112 (16B aligned)
    mov     r12d, edi                   ; hMemory
    mov     r13, rsi                    ; size
    mov     r14, rdx                    ; target_va
    mov     r15d, ecx                   ; map_flags

    ; Open fresh fd: /dev/nvidiactl if sysmem, else /dev/nvidia<minor> + REGISTER_FD
    test    r8d, r8d
    jnz     .open_ctl
    call    open_gpu_dev_fd
    jmp     .got_fd
.open_ctl:
    lea     rdi, [rel str_dev_ctl]
    call    open_rw
.got_fd:
    test    rax, rax
    js      .fail
    mov     ebx, eax                    ; map_fd

    ; Zero NVOS33FD struct
    mov     rdi, rsp
    mov     rcx, NVOS33FD_SIZE
    call    zero_mem

    mov     r9, [rel g_gpu_ptr]
    mov     eax, [r9 + GPU_HROOT]
    mov     [rsp + NVOS33_HCLIENT], eax
    mov     eax, [r9 + GPU_HDEVICE]
    mov     [rsp + NVOS33_HDEVICE], eax
    mov     [rsp + NVOS33_HMEMORY], r12d
    mov     qword [rsp + NVOS33_OFFSET], 0
    mov     [rsp + NVOS33_LENGTH], r13
    mov     [rsp + NVOS33_FLAGS], r15d
    mov     [rsp + NVOS33_FD], ebx

    mov     edi, [r9 + GPU_FD_CTL]
    mov     rsi, IOCTL_NV_RM_MAP_MEMORY
    mov     rdx, rsp
    call    do_ioctl
    test    rax, rax
    js      .fail_close
    mov     r9, [rel g_gpu_ptr]
    mov     eax, [rsp + NVOS33_STATUS]
    mov     [r9 + GPU_LAST_ERR], eax
    mov     [rel g_gpu + GPU_LAST_ERR], eax
    test    eax, eax
    jnz     .fail_close

    ; mmap(target_va, size, PROT_RW, MAP_SHARED | (MAP_FIXED if target_va), map_fd, 0)
    mov     r10d, MAP_SHARED
    test    r14, r14
    jz      .do_mmap
    or      r10d, MAP_FIXED
.do_mmap:
    mov     rdi, r14
    mov     rsi, r13
    mov     edx, PROT_RW
    mov     r8d, ebx
    xor     r9d, r9d
    mov     eax, SYS_mmap
    syscall
    ; Close map_fd after mmap (kernel holds mapping ref)
    push    rax
    mov     edi, ebx
    mov     eax, SYS_close
    syscall
    pop     rax
    test    rax, rax
    js      .fail
    jmp     .done

.fail_close:
    mov     edi, ebx
    mov     eax, SYS_close
    syscall
.fail:
    mov     rax, -1
.done:
    add     rsp, NVOS33FD_SIZE + 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; alloc_va(rdi = size, rsi = align, edx = force_low) -> rax = va
alloc_va:
    test    edx, edx
    jnz     .low
    mov     rax, [rel g_high_va_cur]
    dec     rsi
    add     rax, rsi
    not     rsi
    and     rax, rsi
    lea     r8, [rax + rdi]
    mov     [rel g_high_va_cur], r8
    ret
.low:
    mov     rax, [rel g_low_va_cur]
    dec     rsi
    add     rax, rsi
    not     rsi
    and     rax, rsi
    lea     r8, [rax + rdi]
    mov     [rel g_low_va_cur], r8
    ret

; ============================================================================
; gpu_alloc(rdi = size, rsi = flags) -> rax = gpu_va (0 on error), rdx = hMemory
; ============================================================================
gpu_alloc:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, NVMEMALLOC_SIZE + 72   ; space for NVMEMALLOC(128) + NVOS46(64) + align

    mov     r12, rdi                    ; requested size
    mov     r13d, esi                   ; flags

    ; Determine page_size: 2 MiB if (!sysmem && size >= 8 MiB), else 4 KiB
    mov     r14, 0x1000                 ; page_size = 4KB
    test    r13d, GPU_ALLOC_SYSMEM
    jnz     .pg_ready
    cmp     r12, (8 << 20)
    jb      .pg_ready
    mov     r14, (2 << 20)              ; 2MB huge pages for big VRAM buffers
.pg_ready:
    ; Round size up to page_size
    lea     rax, [r14 - 1]
    add     r12, rax
    not     rax
    and     r12, rax                    ; r12 = aligned size

    ; Reserve GPU VA (low if cpu_access or LOW_VA flag)
    mov     edx, r13d
    and     edx, (GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA)
    mov     rdi, r12
    mov     rsi, r14
    call    alloc_va
    mov     r15, rax                    ; r15 = va_addr

    ; Fill NV_MEMORY_ALLOCATION_PARAMS at [rsp]
    mov     rdi, rsp
    mov     rcx, NVMEMALLOC_SIZE
    call    zero_mem

    mov     rbx, [rel g_gpu_ptr]
    mov     eax, [rbx + GPU_HROOT]
    mov     [rsp + NVMEMALLOC_OWNER], eax
    mov     dword [rsp + NVMEMALLOC_FORMAT], 6
    mov     [rsp + NVMEMALLOC_MEMSIZE], r12
    mov     [rsp + NVMEMALLOC_ALIGN], r14
    lea     rax, [r12 - 1]
    mov     [rsp + NVMEMALLOC_LIMIT], rax

    test    r13d, GPU_ALLOC_SYSMEM
    jnz     .setup_sysmem

    ; VRAM allocation
    mov     dword [rsp + NVMEMALLOC_TYPE], NVOS32_TYPE_IMAGE
%ifdef GPU_TARGET_GA100
    ; Clear MAP_NOT_REQUIRED when CPU BAR1 mapping is requested
    mov     eax, NVOS32_FL_VRAM
    test    r13d, GPU_ALLOC_CPU
    jz      .vram_fl_ok
    mov     eax, NVOS32_FL_VRAM_CPU
.vram_fl_ok:
    mov     dword [rsp + NVMEMALLOC_FLAGS], eax
%else
    mov     dword [rsp + NVMEMALLOC_FLAGS], NVOS32_FL_VRAM
%endif
    cmp     r14, (2 << 20)
    je      .vram_2m
    mov     eax, NVOS32_ATTR_VRAM_4K
    test    r13d, GPU_ALLOC_CONTIG
    jz      .vram_4k_set
    mov     eax, NVOS32_ATTR_VRAM_4K_C
.vram_4k_set:
    mov     dword [rsp + NVMEMALLOC_ATTR], eax
    mov     dword [rsp + NVMEMALLOC_ATTR2], NVOS32_ATTR2_VRAM_4K
    jmp     .do_rm_alloc_mem
.vram_2m:
    mov     dword [rsp + NVMEMALLOC_ATTR], NVOS32_ATTR_VRAM_2M
    mov     dword [rsp + NVMEMALLOC_ATTR2], NVOS32_ATTR2_VRAM_2M
.do_rm_alloc_mem:
    mov     edi, [rbx + GPU_HDEVICE]
    mov     esi, NV01_MEMORY_LOCAL_USER
    jmp     .call_alloc_mem

.setup_sysmem:
    mov     dword [rsp + NVMEMALLOC_TYPE], NVOS32_TYPE_NOTIFIER
    mov     dword [rsp + NVMEMALLOC_FLAGS], NVOS32_FL_SYSMEM
    mov     dword [rsp + NVMEMALLOC_ATTR], NVOS32_ATTR_SYSMEM_4K
    test    r13d, GPU_ALLOC_CACHED
    jz      .sysmem_attr_ready
    or      dword [rsp + NVMEMALLOC_ATTR], 1 << 29 ; NVOS32_ATTR_COHERENCY_CACHED
.sysmem_attr_ready:
    mov     dword [rsp + NVMEMALLOC_ATTR2], NVOS32_ATTR2_SYSMEM_4K
    mov     edi, [rbx + GPU_HDEVICE]
    mov     esi, NV01_MEMORY_SYSTEM

.call_alloc_mem:
    mov     rdx, rsp
    mov     ecx, NVMEMALLOC_SIZE
    mov     r8d, [rbx + GPU_HROOT]
    call    rm_alloc
    test    eax, eax
    jz      .fail
    mov     ebp, eax                    ; ebp = hMemory

    ; Optional CPU mapping at exact same VA (MAP_FIXED)!
    test    r13d, GPU_ALLOC_CPU
    jz      .uvm_map
    mov     edi, ebp
    mov     rsi, r12
    mov     rdx, r15
    xor     ecx, ecx
    test    r13d, GPU_ALLOC_WC
    jz      .no_wc
    mov     ecx, NVOS33_FLAGS_WC
.no_wc:
    mov     r8d, r13d
    and     r8d, GPU_ALLOC_SYSMEM
    call    gpu_map_to_cpu
    cmp     rax, r15
    jne     .release_unmapped

.uvm_map:
    ; 1. UVM_CREATE_EXTERNAL_RANGE
    lea     rdi, [rsp + 128]
    mov     rcx, UVM_EXTRANGE_SIZE
    call    zero_mem
    mov     [rsp + 128 + UVM_EXTRANGE_BASE], r15
    mov     [rsp + 128 + UVM_EXTRANGE_LENGTH], r12
    mov     edi, [rbx + GPU_FD_UVM]
    mov     rsi, IOCTL_UVM_CREATE_EXTERNAL_RANGE
    lea     rdx, [rsp + 128]
    call    do_ioctl
    test    rax, rax
    js      .fail
    mov     eax, [rsp + 128 + UVM_EXTRANGE_STATUS]
    mov     [rbx + GPU_LAST_ERR], eax
    test    eax, eax
    jnz     .fail

%ifndef GPU_TARGET_GA100
    ; 2. NV_ESC_RM_MAP_MEMORY_DMA (bind hMemory into virtmem at dmaOffset=va)
    ;    Skipped on bare-metal R580 GSP-RM (GA100), where 0x57 is vGPU-only
    ;    and UVM_MAP_EXTERNAL_ALLOCATION below installs the GPU MMU PTEs directly.
    lea     rdi, [rsp + 128]
    mov     rcx, NVOS46_SIZE
    call    zero_mem
    mov     eax, [rbx + GPU_HROOT]
    mov     [rsp + 128 + NVOS46_HCLIENT], eax
    mov     eax, [rbx + GPU_HDEVICE]
    mov     [rsp + 128 + NVOS46_HDEVICE], eax
    mov     eax, [rbx + GPU_HVIRTMEM]
    mov     [rsp + 128 + NVOS46_HDMA], eax
    mov     [rsp + 128 + NVOS46_HMEMORY], ebp
    mov     [rsp + 128 + NVOS46_LENGTH], r12
    mov     dword [rsp + 128 + NVOS46_FLAGS], NVOS46_FLAGS_MAP
    mov     [rsp + 128 + NVOS46_DMAOFFSET], r15
    mov     edi, [rbx + GPU_FD_CTL]
    mov     rsi, IOCTL_NV_RM_MAP_MEMORY_DMA
    lea     rdx, [rsp + 128]
    call    do_ioctl
    test    rax, rax
    js      .fail
    mov     eax, [rsp + 128 + NVOS46_STATUS]
    mov     [rbx + GPU_LAST_ERR], eax
    test    eax, eax
    jnz     .fail
%endif

    ; 3. UVM_MAP_EXTERNAL_ALLOCATION
    lea     rdi, [rel g_uvm_mapext]
    mov     rcx, UVM_MAPEXT_SIZE
    call    zero_mem
    lea     rdi, [rel g_uvm_mapext]
    mov     [rdi + UVM_MAPEXT_BASE], r15
    mov     [rdi + UVM_MAPEXT_LENGTH], r12
    ; Copy 16-byte GPU UUID into perGpuAttributes[0]
    mov     rax, [rbx + GPU_UUID]
    mov     [rdi + UVM_MAPEXT_ATTRS], rax
    mov     rax, [rbx + GPU_UUID + 8]
    mov     [rdi + UVM_MAPEXT_ATTRS + 8], rax
    mov     dword [rdi + UVM_MAPEXT_ATTR_MTYPE], 1  ; ReadWrite
    mov     qword [rdi + UVM_MAPEXT_ATTR_CNT], 1
    mov     eax, [rbx + GPU_FD_CTL]
    mov     [rdi + UVM_MAPEXT_RMFD], eax
    mov     eax, [rbx + GPU_HROOT]
    mov     [rdi + UVM_MAPEXT_HCLIENT], eax
    mov     [rdi + UVM_MAPEXT_HMEMORY], ebp

    mov     edi, [rbx + GPU_FD_UVM]
    mov     rsi, IOCTL_UVM_MAP_EXTERNAL_ALLOCATION
    lea     rdx, [rel g_uvm_mapext]
    call    do_ioctl
    test    rax, rax
    js      .fail
    lea     rdi, [rel g_uvm_mapext]
    mov     eax, [rdi + UVM_MAPEXT_STATUS]
    mov     [rbx + GPU_LAST_ERR], eax
    test    eax, eax
    jnz     .fail

    mov     rax, r15                    ; return GPU VA (== CPU ptr if GPU_ALLOC_CPU)
    mov     edx, ebp                    ; return hMemory in rdx
    jmp     .ret

.release_unmapped:
    ; A failed BAR mapping still owns its RM allocation. Return it before
    ; the caller retries with an unmapped VRAM object and staged DMA.
    mov     eax,[rbx+GPU_HROOT]
    mov     [rsp],eax
    mov     eax,[rbx+GPU_HDEVICE]
    mov     [rsp+4],eax
    mov     [rsp+8],ebp
    mov     dword [rsp+12],0
    mov     edi,[rbx+GPU_FD_CTL]
    mov     esi,IOCTL_NV_RM_FREE
    mov     rdx,rsp
    call    do_ioctl
.fail:
    xor     eax, eax
    xor     edx, edx
.ret:
    add     rsp, NVMEMALLOC_SIZE + 72
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; gpu_submit_compute(rdi = pushbuf_va, rsi = num_dwords)
; ============================================================================
gpu_submit_compute:
    push    r9
    push    r10
    mov     r8, [rel g_gpu_ptr]
    mov     rcx, [r8 + GPU_COMP_PUT]
    mov     r9, rcx
    and     r9, GPFIFO_MASK             ; slot = put & 0xffff
    ; gpentry = pushbuf_va | (num_dwords << 42) | (1 << 41)
    mov     rax, rsi
    shl     rax, 42
    mov     rdx, (1 << 41)
    or      rax, rdx
    or      rax, rdi
    mov     r10, [r8 + GPU_GPFIFO_VA]
    mov     [r10 + r9*8 + GPFIFO_COMP_OFF], rax
    inc     rcx
    mov     [r8 + GPU_COMP_PUT], rcx
    and     ecx, GPFIFO_MASK
    sfence
    mov     dword [r10 + GPFIFO_COMP_USERD + USERD_GPPUT], ecx
    sfence
    mov     r11, [r8 + GPU_MMIO_PTR]
    mov     eax, [r8 + GPU_TOKEN_COMP]
    mov     dword [r11 + USERMODE_DOORBELL_OFF], eax
    sfence
    pop     r10
    pop     r9
    ret

; ============================================================================
; gpu_submit_copy(rdi = pushbuf_va, rsi = num_dwords)
; ============================================================================
gpu_submit_copy:
    push    r9
    push    r10
    mov     r8, [rel g_gpu_ptr]
    mov     rcx, [r8 + GPU_COPY_PUT]
    mov     r9, rcx
    and     r9, GPFIFO_MASK
    mov     rax, rsi
    shl     rax, 42
    mov     rdx, (1 << 41)
    or      rax, rdx
    or      rax, rdi
    mov     r10, [r8 + GPU_GPFIFO_VA]
    mov     [r10 + r9*8 + GPFIFO_COPY_OFF], rax
    inc     rcx
    mov     [r8 + GPU_COPY_PUT], rcx
    and     ecx, GPFIFO_MASK
    sfence
    mov     dword [r10 + GPFIFO_COPY_USERD + USERD_GPPUT], ecx
    sfence
    mov     r11, [r8 + GPU_MMIO_PTR]
    mov     eax, [r8 + GPU_TOKEN_COPY]
    mov     dword [r11 + USERMODE_DOORBELL_OFF], eax
    sfence
    pop     r10
    pop     r9
    ret

; ============================================================================
; gpu_wait_u64(rdi = cpu_ptr_to_sem, rsi = target_val)
; ============================================================================
gpu_wait_u64:
    lfence
.spin:
    mov     rax, [rdi]
    cmp     rax, rsi
    jae     .done
    pause
    jmp     .spin
.done:
    lfence
    ret

; ============================================================================
; gpu_dma_copy(rdi = dst_va, rsi = src_va, rdx = size_bytes)
; Uses Ampere Copy Engine (0xC7B5) on COPY channel + waits for semaphore
; ============================================================================
gpu_dma_copy:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     r12, rdi                    ; dst
    mov     r13, rsi                    ; src
    mov     r14, rdx                    ; size
    mov     rbx, [rel g_gpu_ptr]
    mov     r8, [rbx + GPU_INIT_PB_VA]  ; pushbuffer at +0, semaphore at +0x8000
    lea     r9, [r8 + 0x8000]           ; sem_va (also CPU ptr!)
    inc     qword [rbx + GPU_SEM_SEQ]
    mov     r10, [rbx + GPU_SEM_SEQ]

    ; Build copy pushbuffer:
    ;   nvm(4, OFFSET_IN_UPPER, src_hi, src_lo, dst_hi, dst_lo)
    ;   nvm(4, LINE_LENGTH_IN, size)
    ;   nvm(4, LAUNCH_DMA, COPY_PITCH_NP)
    ;   nvm(0, SEM_ADDR_LO, sem_lo, sem_hi, val_lo, val_hi, SEM_EXEC_REL64)
    ;   nvm(0, NON_STALL_INTR, 0)
    xor     ecx, ecx                    ; dword count
    mov     dword [r8 + rcx*4], NVM_HDR(4, NVC7B5_OFFSET_IN_UPPER, 4)
    inc     ecx
    mov     rax, r13
    shr     rax, 32
    mov     [r8 + rcx*4], eax           ; src_hi
    inc     ecx
    mov     [r8 + rcx*4], r13d          ; src_lo
    inc     ecx
    mov     rax, r12
    shr     rax, 32
    mov     [r8 + rcx*4], eax           ; dst_hi
    inc     ecx
    mov     [r8 + rcx*4], r12d          ; dst_lo
    inc     ecx

    mov     dword [r8 + rcx*4], NVM_HDR(4, NVC7B5_LINE_LENGTH_IN, 1)
    inc     ecx
    mov     [r8 + rcx*4], r14d
    inc     ecx

    mov     dword [r8 + rcx*4], NVM_HDR(4, NVC7B5_LAUNCH_DMA, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], NVC7B5_DMA_COPY_PITCH_NP
    inc     ecx

    ; Release 64-bit semaphore on GPFIFO subchannel 0 with WFI
    mov     dword [r8 + rcx*4], NVM_HDR(0, NVC56F_SEM_ADDR_LO, 5)
    inc     ecx
    mov     [r8 + rcx*4], r9d           ; sem_lo
    inc     ecx
    mov     rax, r9
    shr     rax, 32
    mov     [r8 + rcx*4], eax           ; sem_hi
    inc     ecx
    mov     [r8 + rcx*4], r10d          ; payload_lo
    inc     ecx
    mov     rax, r10
    shr     rax, 32
    mov     [r8 + rcx*4], eax           ; payload_hi
    inc     ecx
    mov     dword [r8 + rcx*4], NVC56F_SEM_EXEC_REL64
    inc     ecx

    mov     dword [r8 + rcx*4], NVM_HDR(0, NVC56F_NON_STALL_INTR, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], 0
    inc     ecx

    mov     rdi, r8
    mov     rsi, rcx
    call    gpu_submit_copy

    mov     rdi, r9
    mov     rsi, r10
    call    gpu_wait_u64

    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; gpu_fill_qmd_base(rdi = qmd_ptr, rsi = prog_va, rdx = prog_sz,
;                   rcx = cbuf0_va, r8d = regs_count, r9d = shmem_bytes)
; Initializes a 256-byte NVC6C0_QMDV03_00 struct + cbuf0 driver window headers.
; Caller then sets grid (dw12/13/14), block (dw18/19), args at cbuf0+0x160,
; and optional release0 or dependent_qmd0.
; ============================================================================
gpu_fill_qmd_base:
    push    rbx
    push    r12
    mov     rbx, rdi                    ; qmd_ptr
    mov     r12, rcx                    ; cbuf0_va

    ; Zero 256-byte QMD
    mov     rcx, 256
    call    zero_mem

    ; dw4, dw5, dw11: standard Ampere sm_86 flags
    mov     dword [rbx + 4*4],  QMD_DW4_FLAGS
    mov     dword [rbx + 5*4],  QMD_DW5_INVALIDATE
    mov     dword [rbx + 11*4], QMD_DW11_FLAGS

    ; Default grid = (1, 1, 1)
    ; CTA_RASTER_WIDTH = dw12[31:0] (415:384), HEIGHT = dw13[15:0] (431:416), DEPTH = dw14[15:0] (463:448)
    mov     dword [rbx + 12*4], 1
    mov     dword [rbx + 13*4], 1
    mov     dword [rbx + 14*4], 1

    ; Uniform 32KB SMEM / 96KB L1 carveout (smem_cfg = 9) across ALL kernels:
    ; zero carveout reconfigs between chained QMDs + max 96KB L1 cache!
    cmp     r9d, 0x400
    jae     .smem_min_ok
    mov     r9d, 0x400
.smem_min_ok:
    mov     eax, 9                      ; 32KB SMEM / 96KB L1 uniform carveout
.smem_cfg_ok:
    ; dw17: shmem[17:0] | (smem_cfg << 18) | (0x1a << 25)
    mov     ecx, r9d
    and     ecx, 0x3ffff
    mov     r10d, eax
    shl     r10d, 18
    or      ecx, r10d
    or      ecx, (0x1a << 25)
    mov     [rbx + 17*4], ecx

%ifdef GPU_TARGET_GA100
    ; dw18: QMDV02_04 (MAJOR=2, MINOR=4 -> 0x24) | (block_x=1 << 16)
    mov     dword [rbx + 18*4], 0x00010024
%else
    ; dw18: QMD_MAJOR_VERSION=3 (0x30) | (block_x=1 << 16)
    mov     dword [rbx + 18*4], 0x00010030
%endif
    ; dw19: (block_y=1) | (block_z=1 << 16)
    mov     dword [rbx + 19*4], 0x00010001

    ; dw20: CBUF0_VALID(1) | (regs << 8) | (smem_cfg << 17)
    mov     ecx, r8d
    and     ecx, 0x1ff
    shl     ecx, 8
    or      ecx, 1
    shl     eax, 17
    or      ecx, eax
    mov     [rbx + 20*4], ecx

%ifdef GPU_TARGET_GA100
    ; QMDV02_04 dw29: SHADER_LOCAL_MEM_LOW_SIZE=0 | BARRIER_COUNT=1 (bit 27 -> 0x08000000)
    mov     dword [rbx + 29*4], (1 << 27)
    ; QMDV02_04 dw30: SHADER_LOCAL_MEM_HIGH_SIZE = 0
    mov     dword [rbx + 30*4], 0
%else
    ; dw23: SHADER_LOCAL_MEM_LOW_SIZE=0 | BARRIER_COUNT=1 (bit 27 -> 0x08000000)
    mov     dword [rbx + 23*4], (1 << 27)
%endif

    ; dw32, dw33: CONSTANT_BUFFER_0 (addr = cbuf0_va, inv=0 static immutable, size_sh4 = 0x30 -> 768B)
    mov     [rbx + 32*4], r12d
    mov     rax, r12
    shr     rax, 32
    and     eax, 0x1ffff
    or      eax, (0x30 << 19)
    mov     [rbx + 33*4], eax

    ; dw48, dw49: PROGRAM_ADDRESS = prog_va
    mov     [rbx + 48*4], esi
    mov     rax, rsi
    shr     rax, 32
    and     eax, 0x1ffff
    mov     [rbx + 49*4], eax

%ifndef GPU_TARGET_GA100
    ; dw50: SHADER_LOCAL_MEM_HIGH_SIZE = 0 (zero local-memory spills in hand-written SASS!)
    mov     dword [rbx + 50*4], 0
%endif

    ; dw8 & dw51 (QMDV03_00) / dw31 (QMDV02_04): PROGRAM_PREFETCH_ADDR = prog_va >> 8, PREFETCH_SIZE = max(1, prog_sz >> 8)
    mov     rax, rsi
    shr     rax, 8
    mov     [rbx + 8*4], eax            ; dw8: prefetch_addr_lo_shifted
    shr     rax, 32
    and     eax, 0x1ff                  ; bits [8:0] = prefetch_addr_hi_shifted
    mov     rcx, rdx
    shr     rcx, 8
    test    rcx, rcx
    jnz     .pf_nz
    mov     ecx, 1
.pf_nz:
    cmp     ecx, 0x1ff
    jbe     .pf_ok
    mov     ecx, 0x1ff
.pf_ok:
    shl     ecx, 9
    or      eax, ecx
%ifdef GPU_TARGET_GA100
    or      eax, (QMD_SASS_SM80 << 24)
    mov     [rbx + 31*4], eax
%else
    mov     rcx, [rel g_gpu_ptr]
    mov     ecx, [rcx + GPU_SASS_VERSION]
    test    ecx, ecx
    jnz     .sass_ok
    mov     ecx, QMD_SASS_SM86
.sass_ok:
    shl     ecx, 24
    or      eax, ecx
    mov     [rbx + 51*4], eax
%endif

    ; Populate cbuf0 driver window headers at +0x18..+0x2c
    mov     rax, GPU_SHARED_MEM_WINDOW
    mov     [r12 + 0x18], rax
    mov     rax, GPU_LOCAL_MEM_WINDOW
    mov     [r12 + 0x20], rax
    mov     qword [r12 + 0x28], 0xfffdc0

    pop     r12
    pop     rbx
    ret

; alloc_gpfifo_channel(edi = hObjError, rsi = gpfifo_off, rdx = userd_off) -> eax = hChannel (0 on fail)
; Tries R610+ 376-byte NV_CHANNEL_ALLOC_PARAMS first; if RM rejects with
; NV_ERR_INVALID_ARGUMENT (0x1f) or NV_ERR_INVALID_PARAM_STRUCT (0x20),
; retries with R595 368-byte layout and caches GPU_CHAN_R595 = 1.
alloc_gpfifo_channel:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8
    mov     r12d, edi
    mov     r13, rsi
    mov     r14, rdx
    mov     rbx, [rel g_gpu_ptr]

    cmp     dword [rbx + GPU_CHAN_R595], 0
    jne     .try_r595

    lea     rdi, [rel g_tmp_params]
    mov     rcx, NVCHAN_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     [rdx + NVCHAN_HOBJ_ERR], r12d
    mov     eax, [rbx + GPU_GPFIFO_HMEM]
    mov     [rdx + NVCHAN_HOBJ_BUF], eax
    mov     [rdx + NVCHAN_HUSERD_MEM], eax
    mov     rax, [rbx + GPU_GPFIFO_VA]
    add     rax, r13
    mov     [rdx + NVCHAN_GPFIFO_OFF], rax
    mov     dword [rdx + NVCHAN_GPFIFO_ENT], GPFIFO_NUM_ENTRIES
    mov     eax, [rbx + GPU_HCTXSHARE]
    mov     [rdx + NVCHAN_HCTXSHARE], eax
    mov     [rdx + NVCHAN_USERD_OFF], r14

    mov     edi, [rbx + GPU_HCHGRP]
    mov     esi, AMPERE_CHANNEL_GPFIFO_A
    mov     ecx, NVCHAN_SIZE
    mov     r8d, [rbx + GPU_HROOT]
    call    rm_alloc
    test    eax, eax
    jnz     .done

    mov     ecx, [rbx + GPU_LAST_ERR]
    cmp     ecx, NV_ERR_INVALID_ARGUMENT
    je      .try_r595
    cmp     ecx, NV_ERR_INVALID_PARAM_STRUCT
    jne     .done

.try_r595:
    lea     rdi, [rel g_tmp_params]
    mov     rcx, NVCHAN_R595_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     [rdx + NVCHAN_HOBJ_ERR], r12d
    mov     eax, [rbx + GPU_GPFIFO_HMEM]
    mov     [rdx + NVCHAN_HOBJ_BUF], eax
    mov     [rdx + NVCHAN_R595_HUSERD_MEM], eax
    mov     rax, [rbx + GPU_GPFIFO_VA]
    add     rax, r13
    mov     [rdx + NVCHAN_GPFIFO_OFF], rax
    mov     dword [rdx + NVCHAN_GPFIFO_ENT], GPFIFO_NUM_ENTRIES
    mov     eax, [rbx + GPU_HCTXSHARE]
    mov     [rdx + NVCHAN_HCTXSHARE], eax
    mov     [rdx + NVCHAN_R595_USERD_OFF], r14

    mov     edi, [rbx + GPU_HCHGRP]
    mov     esi, AMPERE_CHANNEL_GPFIFO_A
    mov     ecx, NVCHAN_R595_SIZE
    mov     r8d, [rbx + GPU_HROOT]
    call    rm_alloc
    test    eax, eax
    jz      .done
    mov     dword [rbx + GPU_CHAN_R595], 1

.done:
    add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; gpu_init(rdi = gpu_index) -> rax = 0 on success, negative error step on fail
; ============================================================================
gpu_set_rank:
    mov     [rel g_gpu_rank], edi
    mov     eax, edi
    shl     rax, 8
    lea     rcx, [rel g_gpu]
    add     rax, rcx
    mov     [rel g_gpu_ptr], rax
    ret

; gpu_init_shared(): opens ONE /dev/nvidiactl, ONE /dev/nvidia-uvm (+mm),
; allocates ONE NV01_ROOT_CLIENT, and PCI-sorts CARD_INFO once into g_sorted_cards.
gpu_init_shared:
    push    rbx
    push    r12
    push    r13
    sub     rsp, 72                     ; 64B visited mask + align
    lea     rbx, [rel g_gpu]
    mov     [rel g_gpu_ptr], rbx

    ; Step 1: Open /dev/nvidiactl, /dev/nvidia-uvm (x2)
    lea     rdi, [rel str_dev_ctl]
    call    open_rw
    test    rax, rax
    js      .err1
    mov     [rbx + GPU_FD_CTL], eax

    lea     rdi, [rel str_dev_uvm]
    call    open_rw
    test    rax, rax
    js      .err2
    mov     [rbx + GPU_FD_UVM], eax

    lea     rdi, [rel str_dev_uvm]
    call    open_rw
    test    rax, rax
    js      .err3
    mov     [rbx + GPU_FD_UVM2], eax

    ; Step 2: RM_ALLOC(NV01_ROOT_CLIENT)
    xor     edi, edi
    mov     esi, NV01_ROOT_CLIENT
    xor     edx, edx
    xor     ecx, ecx
    xor     r8d, r8d
    call    rm_alloc
    test    eax, eax
    jz      .err4
    mov     [rbx + GPU_HROOT], eax

    ; Step 3: UVM_INITIALIZE + UVM_MM_INITIALIZE (ignore MM_INIT error like CUDA/tinygrad)
    lea     rdi, [rel g_tmp_params]
    mov     rcx, UVM_INIT_SIZE
    call    zero_mem
    mov     edi, [rbx + GPU_FD_UVM]
    mov     rsi, IOCTL_UVM_INITIALIZE
    lea     rdx, [rel g_tmp_params]
    call    do_ioctl
    test    rax, rax
    js      .err5
    lea     rdx, [rel g_tmp_params]
    mov     eax, [rdx + UVM_INIT_STATUS]
    mov     [rbx + GPU_LAST_ERR], eax
    test    eax, eax
    jnz     .err5

    lea     rdx, [rel g_tmp_params]
    mov     eax, [rbx + GPU_FD_UVM]
    mov     [rdx + UVM_MM_INIT_FD], eax
    mov     dword [rdx + UVM_MM_INIT_STATUS], 0
    mov     edi, [rbx + GPU_FD_UVM2]
    mov     rsi, IOCTL_UVM_MM_INITIALIZE
    call    do_ioctl                    ; non-fatal if EBUSY / already initialized

    ; Step 4: NV_ESC_CARD_INFO to find gpu_id & minor_number for gpu_index
    lea     rdi, [rel g_card_info]
    mov     rcx, CARDINFO_SIZE * 64
    call    zero_mem
    mov     edi, [rbx + GPU_FD_CTL]
    mov     rsi, IOCTL_NV_CARD_INFO
    lea     rdx, [rel g_card_info]
    call    do_ioctl
    test    rax, rax
    js      .err6

    ; Sort all valid CARD_INFO records once by PCI domain/bus/slot/fn without
    ; mutating g_card_info, so multi-GPU init can pick any GPU index permutation.
    mov     rdi, rsp
    mov     rcx, 64
    call    zero_mem
    xor     r12d, r12d                  ; sorted count
.sort_next:
    lea     rsi, [rel g_card_info]
    xor     ecx, ecx                    ; slot index 0..63
    mov     r8, -1                      ; lowest remaining PCI address
    xor     edi, edi                    ; selected record ptr
    mov     r13d, -1                    ; selected slot index
.sort_scan:
    cmp     byte [rsp + rcx], 0
    jne     .sort_skip
    cmp     byte [rsi + CARDINFO_VALID], 0
    je      .sort_skip
    mov     eax, [rsi + CARDINFO_PCI_DOMAIN]
    shl     rax, 24
    mov     edx, [rsi + CARDINFO_PCI_BUS]
    bswap   edx
    shr     edx, 8
    or      rax, rdx
    cmp     rax, r8
    jae     .sort_skip
    mov     r8, rax
    mov     rdi, rsi
    mov     r13d, ecx
.sort_skip:
    add     rsi, CARDINFO_SIZE
    inc     ecx
    cmp     ecx, 64
    jb      .sort_scan
    test    rdi, rdi
    jz      .sort_done
    mov     byte [rsp + r13], 1
    lea     rax, [rel g_sorted_cards]
    mov     [rax + r12*8], rdi
    inc     r12d
    jmp     .sort_next
.sort_done:
    mov     [rel g_sorted_card_cnt], r12d
    xor     eax, eax
.shared_ret:
    add     rsp, 72
    pop     r13
    pop     r12
    pop     rbx
    ret
.err1:  mov rax, -1
        jmp .shared_ret
.err2:  mov rax, -2
        jmp .shared_ret
.err3:  mov rax, -3
        jmp .shared_ret
.err4:  mov rax, -4
        jmp .shared_ret
.err5:  mov rax, -5
        jmp .shared_ret
.err6:  mov rax, -6
        jmp .shared_ret

; ============================================================================
; gpu_init_rank(edi = gpu_index): initialize currently active [g_gpu_ptr] rank
; Assumes shared fd_ctl, fd_uvm, fd_uvm2, hRoot already copied into [g_gpu_ptr].
; ============================================================================
gpu_init_rank:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40

    mov     r12d, edi
    mov     rbx, [rel g_gpu_ptr]
    cmp     r12d, [rel g_sorted_card_cnt]
    jae     .err7
    lea     rax, [rel g_sorted_cards]
    mov     rsi, [rax + r12*8]

    mov     eax, [rsi + CARDINFO_GPU_ID]
    mov     [rbx + GPU_ID], eax
    mov     eax, [rsi + CARDINFO_MINOR]
    mov     [rbx + GPU_MINOR], eax
    mov     rax, [rsi + CARDINFO_FB_SIZE]
    mov     [rbx + GPU_FB_SIZE], rax

    ; Build "/dev/nvidia<minor>" in this rank GPU_DEV_PATH
    lea     rdi, [rbx + GPU_DEV_PATH]
    lea     rsi, [rel str_dev_pfx]
    mov     rcx, 11
    rep     movsb
    mov     eax, [rbx + GPU_MINOR]
    cmp     eax, 10
    jb      .one_digit
    ; Two digits (minor >= 10)
    xor     edx, edx
    mov     ecx, 10
    div     ecx
    add     al, '0'
    stosb
    mov     al, dl
.one_digit:
    add     al, '0'
    stosb
    mov     byte [rdi], 0

    ; Open /dev/nvidia<minor> + REGISTER_FD
    call    open_gpu_dev_fd
    test    rax, rax
    js      .err8
    mov     [rbx + GPU_FD_DEV], eax

    ; Step 5: NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2 -> deviceInstance
    lea     rdi, [rel g_tmp_params]
    mov     rcx, CTRL_IDINFO_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     eax, [rbx + GPU_ID]
    mov     [rdx + CTRL_IDINFO_GPUID], eax
    mov     edi, [rbx + GPU_HROOT]
    mov     esi, NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2
    mov     ecx, CTRL_IDINFO_SIZE
    call    rm_control
    test    eax, eax
    jnz     .err9
    lea     rdx, [rel g_tmp_params]
    mov     eax, [rdx + CTRL_IDINFO_DEVINST]
    mov     [rbx + GPU_DEV_INST], eax

    ; Step 6: Alloc NV01_DEVICE_0, NV20_SUBDEVICE_0, NV01_MEMORY_VIRTUAL, TURING_USERMODE_A
    lea     rdi, [rel g_tmp_params]
    mov     rcx, NV0080_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     eax, [rbx + GPU_DEV_INST]
    mov     [rdx + NV0080_DEVICE_ID], eax
    mov     eax, [rbx + GPU_HROOT]
    mov     [rdx + NV0080_HCLIENT_SHARE], eax
    mov     dword [rdx + NV0080_VA_MODE], 0
    mov     edi, [rbx + GPU_HROOT]
    mov     esi, NV01_DEVICE_0
    mov     ecx, NV0080_SIZE
    mov     r8d, [rbx + GPU_HROOT]
    call    rm_alloc
    test    eax, eax
    jz      .err10
    mov     [rbx + GPU_HDEVICE], eax

    lea     rdi, [rel g_tmp_params]
    mov     rcx, NV2080_SIZE
    call    zero_mem
    mov     edi, [rbx + GPU_HDEVICE]
    mov     esi, NV20_SUBDEVICE_0
    lea     rdx, [rel g_tmp_params]
    mov     ecx, NV2080_SIZE
    mov     r8d, [rbx + GPU_HROOT]
    call    rm_alloc
    test    eax, eax
    jz      .err11
    mov     [rbx + GPU_HSUBDEV], eax

    lea     rdi, [rel g_tmp_params]
    mov     rcx, NVMEMVIRT_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     rax, 0x0001ffffffffffff
    mov     [rdx + NVMEMVIRT_LIMIT], rax
    mov     edi, [rbx + GPU_HDEVICE]
    mov     esi, NV01_MEMORY_VIRTUAL
    mov     ecx, NVMEMVIRT_SIZE
    mov     r8d, [rbx + GPU_HROOT]
    call    rm_alloc
    test    eax, eax
    jz      .err12
    mov     [rbx + GPU_HVIRTMEM], eax

    ; Alloc USERMODE_A (0xc461 GA10x / 0xc561 GA100) and map BAR0 doorbell (64KB)
    mov     edi, [rbx + GPU_HSUBDEV]
    mov     esi, NV_USERMODE_CLASS
    xor     edx, edx
    xor     ecx, ecx
    mov     r8d, [rbx + GPU_HROOT]
    call    rm_alloc
    test    eax, eax
    jz      .err13
    mov     [rbx + GPU_HUSERMODE], eax

    mov     edi, eax
    mov     rsi, 0x10000
    xor     edx, edx
    xor     ecx, ecx
    xor     r8d, r8d                    ; device MMIO (not sysmem)
    call    gpu_map_to_cpu
    test    rax, rax
    js      .err14
    mov     [rbx + GPU_MMIO_PTR], rax

    ; Step 7: PERF_BOOST to max P0 clocks!
    lea     rdx, [rel g_tmp_params]
    mov     dword [rdx + CTRL_BOOST_FLAGS], PERF_BOOST_FLAGS
    mov     dword [rdx + CTRL_BOOST_DURATION], 0xffffffff
    mov     edi, [rbx + GPU_HSUBDEV]
    mov     esi, NV2080_CTRL_CMD_PERF_BOOST
    mov     ecx, CTRL_BOOST_SIZE
    call    rm_control                  ; ignore failure on non-boostable configs

    ; Step 8: Alloc FERMI_VASPACE_A + Get GPU UUID + UVM_REGISTER_GPU + UVM_REGISTER_GPU_VASPACE
    lea     rdi, [rel g_tmp_params]
    mov     rcx, NVVASPACE_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     dword [rdx + NVVASPACE_FLAGS], VASPACE_FLAGS_UVM
    mov     rax, 0x0001fffffb000000
    mov     [rdx + NVVASPACE_VASIZE], rax
    mov     qword [rdx + NVVASPACE_VABASE], 0x1000
    mov     edi, [rbx + GPU_HDEVICE]
    mov     esi, FERMI_VASPACE_A
    mov     ecx, NVVASPACE_SIZE
    mov     r8d, [rbx + GPU_HROOT]
    call    rm_alloc
    test    eax, eax
    jz      .err15
    mov     [rbx + GPU_HVASPACE], eax

    ; Get binary 16-byte GPU UUID
    lea     rdi, [rel g_tmp_params]
    mov     rcx, CTRL_GID_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     dword [rdx + CTRL_GID_FLAGS], 2         ; FORMAT_BINARY
    mov     dword [rdx + CTRL_GID_LENGTH], 16
    mov     edi, [rbx + GPU_HSUBDEV]
    mov     esi, NV2080_CTRL_CMD_GPU_GET_GID_INFO
    mov     ecx, CTRL_GID_SIZE
    call    rm_control
    test    eax, eax
    jnz     .err16
    lea     rdx, [rel g_tmp_params]
    mov     rax, [rdx + CTRL_GID_DATA]
    mov     [rbx + GPU_UUID], rax
    mov     rax, [rdx + CTRL_GID_DATA + 8]
    mov     [rbx + GPU_UUID + 8], rax

    ; UVM_REGISTER_GPU
    lea     rdi, [rel g_tmp_params]
    mov     rcx, UVM_REGGPU_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     rax, [rbx + GPU_UUID]
    mov     [rdx + UVM_REGGPU_UUID], rax
    mov     rax, [rbx + GPU_UUID + 8]
    mov     [rdx + UVM_REGGPU_UUID + 8], rax
    mov     dword [rdx + UVM_REGGPU_RMFD], -1
    mov     edi, [rbx + GPU_FD_UVM]
    mov     rsi, IOCTL_UVM_REGISTER_GPU
    call    do_ioctl
    test    rax, rax
    js      .err17
    lea     rdx, [rel g_tmp_params]
    mov     eax, [rdx + UVM_REGGPU_STATUS]
    mov     [rbx + GPU_LAST_ERR], eax
    test    eax, eax
    jnz     .err17

    ; UVM_REGISTER_GPU_VASPACE
    lea     rdi, [rel g_tmp_params]
    mov     rcx, UVM_REGVA_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     rax, [rbx + GPU_UUID]
    mov     [rdx + UVM_REGVA_UUID], rax
    mov     rax, [rbx + GPU_UUID + 8]
    mov     [rdx + UVM_REGVA_UUID + 8], rax
    mov     eax, [rbx + GPU_FD_CTL]
    mov     [rdx + UVM_REGVA_RMFD], eax
    mov     eax, [rbx + GPU_HROOT]
    mov     [rdx + UVM_REGVA_HCLIENT], eax
    mov     eax, [rbx + GPU_HVASPACE]
    mov     [rdx + UVM_REGVA_HVASPACE], eax
    mov     edi, [rbx + GPU_FD_UVM]
    mov     rsi, IOCTL_UVM_REGISTER_GPU_VASPACE
    call    do_ioctl
    test    rax, rax
    js      .err18
    lea     rdx, [rel g_tmp_params]
    mov     eax, [rdx + UVM_REGVA_STATUS]
    mov     [rbx + GPU_LAST_ERR], eax
    test    eax, eax
    jnz     .err18

    ; Step 9: Alloc KEPLER_CHANNEL_GROUP_A + FERMI_CONTEXT_SHARE_A
    lea     rdi, [rel g_tmp_params]
    mov     rcx, NVCHGRP_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     dword [rdx + NVCHGRP_ENGINETYPE], ENGINE_TYPE_GRAPHICS
    mov     edi, [rbx + GPU_HDEVICE]
    mov     esi, KEPLER_CHANNEL_GROUP_A
    mov     ecx, NVCHGRP_SIZE
    mov     r8d, [rbx + GPU_HROOT]
    call    rm_alloc
    test    eax, eax
    jz      .err19
    mov     [rbx + GPU_HCHGRP], eax

    lea     rdi, [rel g_tmp_params]
    mov     rcx, NVCTXSHARE_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     eax, [rbx + GPU_HVASPACE]
    mov     [rdx + NVCTXSHARE_HVASPACE], eax
    mov     dword [rdx + NVCTXSHARE_FLAGS], CTXSHARE_FLAGS_ASYNC
    mov     edi, [rbx + GPU_HCHGRP]
    mov     esi, FERMI_CONTEXT_SHARE_A
    mov     ecx, NVCTXSHARE_SIZE
    mov     r8d, [rbx + GPU_HROOT]
    call    rm_alloc
    test    eax, eax
    jz      .err20
    mov     [rbx + GPU_HCTXSHARE], eax

    ; Step 10: Allocate 3 MiB contiguous VRAM for GPFIFO rings + USERD (CPU WC mapped)
    mov     rdi, (3 << 20)
    mov     rsi, (GPU_ALLOC_CPU | GPU_ALLOC_CONTIG | GPU_ALLOC_LOW_VA | GPU_ALLOC_WC)
    call    gpu_alloc
    test    rax, rax
    jz      .err21
    mov     [rbx + GPU_GPFIFO_VA], rax
    mov     [rbx + GPU_GPFIFO_HMEM], edx

    ; Allocate 4 MiB sysmem error notifier for Compute channel
    mov     rdi, (4 << 20)
    mov     rsi, GPU_ALLOC_SYSMEM
    call    gpu_alloc
    test    rax, rax
    jz      .err22
    mov     r13d, edx                   ; r13d = hMem_notifier_comp

    ; Create Compute GPFIFO channel (AMPERE_CHANNEL_GPFIFO_A = 0xC56F, R610/R595 auto-detect)
    mov     edi, r13d
    mov     esi, GPFIFO_COMP_OFF
    mov     edx, GPFIFO_COMP_USERD
    call    alloc_gpfifo_channel
    test    eax, eax
    jz      .err23
    mov     [rbx + GPU_HCH_COMP], eax

%ifdef GPU_TARGET_GA100
    ; Attach AMPERE_COMPUTE_A (0xC6C0, SM80) to Compute channel
    mov     edi, [rbx + GPU_HCH_COMP]
    mov     esi, AMPERE_COMPUTE_A
    xor     edx, edx
    xor     ecx, ecx
    mov     r8d, [rbx + GPU_HROOT]
    call    rm_alloc
    test    eax, eax
    jz      .err24
    mov     dword [rbx + GPU_COMPUTE_CLASS], AMPERE_COMPUTE_A
    mov     dword [rbx + GPU_SASS_VERSION], QMD_SASS_SM80
%else
    ; Attach compute class: try ADA_COMPUTE_A (0xC9C0, SM89) then fallback to AMPERE_COMPUTE_B (0xC7C0, SM86)
    mov     edi, [rbx + GPU_HCH_COMP]
    mov     esi, ADA_COMPUTE_A
    xor     edx, edx
    xor     ecx, ecx
    mov     r8d, [rbx + GPU_HROOT]
    call    rm_alloc
    test    eax, eax
    jz      .try_sm86_comp
    mov     dword [rbx + GPU_COMPUTE_CLASS], ADA_COMPUTE_A
    mov     dword [rbx + GPU_SASS_VERSION], QMD_SASS_SM89
    jmp     .comp_ok
.try_sm86_comp:
    mov     edi, [rbx + GPU_HCH_COMP]
    mov     esi, AMPERE_COMPUTE_B
    xor     edx, edx
    xor     ecx, ecx
    mov     r8d, [rbx + GPU_HROOT]
    call    rm_alloc
    test    eax, eax
    jz      .err24
    mov     dword [rbx + GPU_COMPUTE_CLASS], AMPERE_COMPUTE_B
    mov     dword [rbx + GPU_SASS_VERSION], QMD_SASS_SM86
.comp_ok:
%endif
    mov     [rbx + GPU_HOBJ_COMP], eax

    ; Get work submit token for Compute channel
    lea     rdx, [rel g_tmp_params]
    mov     dword [rdx], -1
    mov     edi, [rbx + GPU_HCH_COMP]
    mov     esi, NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN
    mov     ecx, CTRL_TOKEN_SIZE
    call    rm_control
    test    eax, eax
    jnz     .err25
    lea     rdx, [rel g_tmp_params]
    mov     eax, [rdx]
    mov     [rbx + GPU_TOKEN_COMP], eax

    ; UVM_REGISTER_CHANNEL for Compute channel (64MB low VA range)
    mov     rdi, 0x4000000
    mov     rsi, 0x1000
    mov     edx, 1
    call    alloc_va
    mov     r14, rax
    lea     rdi, [rel g_tmp_params]
    mov     rcx, UVM_REGCH_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     rax, [rbx + GPU_UUID]
    mov     [rdx + UVM_REGCH_UUID], rax
    mov     rax, [rbx + GPU_UUID + 8]
    mov     [rdx + UVM_REGCH_UUID + 8], rax
    mov     eax, [rbx + GPU_FD_CTL]
    mov     [rdx + UVM_REGCH_RMFD], eax
    mov     eax, [rbx + GPU_HROOT]
    mov     [rdx + UVM_REGCH_HCLIENT], eax
    mov     eax, [rbx + GPU_HCH_COMP]
    mov     [rdx + UVM_REGCH_HCHAN], eax
    mov     [rdx + UVM_REGCH_BASE], r14
    mov     qword [rdx + UVM_REGCH_LENGTH], 0x4000000
    mov     edi, [rbx + GPU_FD_UVM]
    mov     rsi, IOCTL_UVM_REGISTER_CHANNEL
    call    do_ioctl
    test    rax, rax
    js      .err26
    lea     rdx, [rel g_tmp_params]
    mov     eax, [rdx + UVM_REGCH_STATUS]
    mov     [rbx + GPU_LAST_ERR], eax
    test    eax, eax
    jnz     .err26

    ; Step 11: Create Copy GPFIFO channel + AMPERE_DMA_COPY_B (0xC7B5)
    mov     rdi, (4 << 20)
    mov     rsi, GPU_ALLOC_SYSMEM
    call    gpu_alloc
    test    rax, rax
    jz      .err27
    mov     r13d, edx

    mov     edi, r13d
    mov     esi, GPFIFO_COPY_OFF
    mov     edx, GPFIFO_COPY_USERD
    call    alloc_gpfifo_channel
    test    eax, eax
    jz      .err28
    mov     [rbx + GPU_HCH_COPY], eax

    mov     edi, eax
    mov     esi, NV_DMA_COPY_CLASS
    xor     edx, edx
    xor     ecx, ecx
    mov     r8d, [rbx + GPU_HROOT]
    call    rm_alloc
    test    eax, eax
    jz      .err29
    mov     [rbx + GPU_HOBJ_COPY], eax

    lea     rdx, [rel g_tmp_params]
    mov     dword [rdx], -1
    mov     edi, [rbx + GPU_HCH_COPY]
    mov     esi, NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN
    mov     ecx, CTRL_TOKEN_SIZE
    call    rm_control
    test    eax, eax
    jnz     .err30
    lea     rdx, [rel g_tmp_params]
    mov     eax, [rdx]
    mov     [rbx + GPU_TOKEN_COPY], eax

    ; UVM_REGISTER_CHANNEL for Copy channel
    mov     rdi, 0x4000000
    mov     rsi, 0x1000
    mov     edx, 1
    call    alloc_va
    mov     r14, rax
    lea     rdi, [rel g_tmp_params]
    mov     rcx, UVM_REGCH_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     rax, [rbx + GPU_UUID]
    mov     [rdx + UVM_REGCH_UUID], rax
    mov     rax, [rbx + GPU_UUID + 8]
    mov     [rdx + UVM_REGCH_UUID + 8], rax
    mov     eax, [rbx + GPU_FD_CTL]
    mov     [rdx + UVM_REGCH_RMFD], eax
    mov     eax, [rbx + GPU_HROOT]
    mov     [rdx + UVM_REGCH_HCLIENT], eax
    mov     eax, [rbx + GPU_HCH_COPY]
    mov     [rdx + UVM_REGCH_HCHAN], eax
    mov     [rdx + UVM_REGCH_BASE], r14
    mov     qword [rdx + UVM_REGCH_LENGTH], 0x4000000
    mov     edi, [rbx + GPU_FD_UVM]
    mov     rsi, IOCTL_UVM_REGISTER_CHANNEL
    call    do_ioctl
    test    rax, rax
    js      .err31
    lea     rdx, [rel g_tmp_params]
    mov     eax, [rdx + UVM_REGCH_STATUS]
    mov     [rbx + GPU_LAST_ERR], eax
    test    eax, eax
    jnz     .err31

    ; Step 12: Schedule channel group (bEnable = 1)
    lea     rdx, [rel g_tmp_params]
    mov     dword [rdx], 1
    mov     edi, [rbx + GPU_HCHGRP]
    mov     esi, NVA06C_CTRL_CMD_GPFIFO_SCHEDULE
    mov     ecx, CTRL_SCHED_ACTUAL_SIZE
    call    rm_control
    test    eax, eax
    jnz     .err32

    ; Step 13: Alloc 16 MiB VRAM for shader local memory + 64 KiB sysmem for init pushbuf & semaphores
    mov     rdi, (16 << 20)
    xor     esi, esi                    ; pure VRAM
    call    gpu_alloc
    test    rax, rax
    jz      .err33
    mov     [rbx + GPU_LMEM_VA], rax

    mov     rdi, 0x10000
    mov     rsi, (GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA)
    call    gpu_alloc
    test    rax, rax
    jz      .err34
    mov     [rbx + GPU_INIT_PB_VA], rax
    ; Zero semaphore at +0x8000
    mov     qword [rax + 0x8000], 0
    mov     qword [rbx + GPU_SEM_SEQ], 0

    ; Step 14: Initialize COMPUTE subchannel 1 (SET_OBJECT, memory windows, local mem) & wait
    mov     r8, rax                     ; pushbuf
    lea     r9, [r8 + 0x8000]           ; sem
    inc     qword [rbx + GPU_SEM_SEQ]
    mov     r10, [rbx + GPU_SEM_SEQ]

    xor     ecx, ecx
    ; SET_OBJECT(compute class: 0xC6C0 GA100 / 0xC7C0 GA10x / 0xC9C0 AD10x)
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC7C0_SET_OBJECT, 1)
    inc     ecx
    mov     eax, [rbx + GPU_COMPUTE_CLASS]
    mov     [r8 + rcx*4], eax
    inc     ecx

    ; SET_SHADER_LOCAL_MEMORY_WINDOW_A/B
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC7C0_SET_SHADER_LOCAL_MEM_WIN_A, 2)
    inc     ecx
    mov     rax, GPU_LOCAL_MEM_WINDOW
    shr     rax, 32
    mov     [r8 + rcx*4], eax
    inc     ecx
    mov     dword [r8 + rcx*4], (GPU_LOCAL_MEM_WINDOW & 0xffffffff)
    inc     ecx

    ; SET_SHADER_SHARED_MEMORY_WINDOW_A/B
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC7C0_SET_SHADER_SHARED_MEM_WIN_A, 2)
    inc     ecx
    mov     rax, GPU_SHARED_MEM_WINDOW
    shr     rax, 32
    mov     [r8 + rcx*4], eax
    inc     ecx
    mov     dword [r8 + rcx*4], (GPU_SHARED_MEM_WINDOW & 0xffffffff)
    inc     ecx

    ; SET_SHADER_LOCAL_MEMORY_A/B
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC7C0_SET_SHADER_LOCAL_MEM_A, 2)
    inc     ecx
    mov     rax, [rbx + GPU_LMEM_VA]
    shr     rax, 32
    mov     [r8 + rcx*4], eax
    inc     ecx
    mov     eax, [rbx + GPU_LMEM_VA]
    mov     [r8 + rcx*4], eax
    inc     ecx

    ; SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A/B/C (256KB per TPC, 0xff max SMs)
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC7C0_SET_SHADER_LOCAL_MEM_NT_A, 3)
    inc     ecx
    mov     dword [r8 + rcx*4], 0
    inc     ecx
    mov     dword [r8 + rcx*4], 0x40000
    inc     ecx
    mov     dword [r8 + rcx*4], 0xff
    inc     ecx

    ; Release semaphore on subchannel 0
    mov     dword [r8 + rcx*4], NVM_HDR(0, NVC56F_SEM_ADDR_LO, 5)
    inc     ecx
    mov     [r8 + rcx*4], r9d
    inc     ecx
    mov     rax, r9
    shr     rax, 32
    mov     [r8 + rcx*4], eax
    inc     ecx
    mov     [r8 + rcx*4], r10d
    inc     ecx
    mov     rax, r10
    shr     rax, 32
    mov     [r8 + rcx*4], eax
    inc     ecx
    mov     dword [r8 + rcx*4], NVC56F_SEM_EXEC_REL64
    inc     ecx

    mov     dword [r8 + rcx*4], NVM_HDR(0, NVC56F_NON_STALL_INTR, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], 0
    inc     ecx

    mov     rdi, r8
    mov     rsi, rcx
    call    gpu_submit_compute

    mov     rdi, r9
    mov     rsi, r10
    call    gpu_wait_u64

    ; Step 15: Initialize COPY subchannel 4 (SET_OBJECT = 0xC7B5) & wait
    mov     r8, [rbx + GPU_INIT_PB_VA]
    lea     r9, [r8 + 0x8000]
    inc     qword [rbx + GPU_SEM_SEQ]
    mov     r10, [rbx + GPU_SEM_SEQ]

    xor     ecx, ecx
    mov     dword [r8 + rcx*4], NVM_HDR(4, NVC7C0_SET_OBJECT, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], NV_DMA_COPY_CLASS
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(0, NVC56F_SEM_ADDR_LO, 5)
    inc     ecx
    mov     [r8 + rcx*4], r9d
    inc     ecx
    mov     rax, r9
    shr     rax, 32
    mov     [r8 + rcx*4], eax
    inc     ecx
    mov     [r8 + rcx*4], r10d
    inc     ecx
    mov     rax, r10
    shr     rax, 32
    mov     [r8 + rcx*4], eax
    inc     ecx
    mov     dword [r8 + rcx*4], NVC56F_SEM_EXEC_REL64
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(0, NVC56F_NON_STALL_INTR, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], 0
    inc     ecx

    mov     rdi, r8
    mov     rsi, rcx
    call    gpu_submit_copy

    mov     rdi, r9
    mov     rsi, r10
    call    gpu_wait_u64

    xor     eax, eax                    ; SUCCESS!
    jmp     .ret

%macro ERR_RET 1
.err%1:
    mov     rax, -%1
    jmp     .ret
%endmacro
ERR_RET 7
ERR_RET 8
ERR_RET 9
ERR_RET 10
ERR_RET 11
ERR_RET 12
ERR_RET 13
ERR_RET 14
ERR_RET 15
ERR_RET 16
ERR_RET 17
ERR_RET 18
ERR_RET 19
ERR_RET 20
ERR_RET 21
ERR_RET 22
ERR_RET 23
ERR_RET 24
ERR_RET 25
ERR_RET 26
ERR_RET 27
ERR_RET 28
ERR_RET 29
ERR_RET 30
ERR_RET 31
ERR_RET 32
ERR_RET 33
ERR_RET 34

.ret:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; gpu_init(rdi = gpu_index) -> rax = 0 on success, <0 error stage code
; 100% backward-compatible single-GPU initialization.
; ============================================================================
gpu_init:
    push    rbx
    mov     ebx, edi
    lea     rdi, [rel g_gpu]
    mov     rcx, GPU_CTX_SIZE
    call    zero_mem
    lea     rax, [rel g_gpu]
    mov     [rel g_gpu_ptr], rax
    mov     dword [rel g_gpu_tp], 1
    mov     dword [rel g_gpu_rank], 0
    mov     qword [rel g_ar_cpu], 0
    mov     qword [rel g_ar_p2p_va], 0
    mov     dword [rel g_ar_p2p_active], 0
    mov     rax, GPU_LOW_VA_BASE
    mov     [rel g_low_va_cur], rax
    mov     rax, GPU_HIGH_VA_BASE
    mov     [rel g_high_va_cur], rax

    call    gpu_init_shared
    test    rax, rax
    js      .done
    mov     edi, ebx
    call    gpu_init_rank
.done:
    pop     rbx
    ret

; ============================================================================
; Internal helper: UVM_MAP_EXTERNAL_ALLOCATION across all [g_gpu_tp] ranks
; rdi = base_va, rsi = length, edx = hMemory -> rax = 0 on success, <0 on fail
; ============================================================================
uvm_map_all_ranks:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     r12, rdi
    mov     r13, rsi
    mov     r14d, edx

    lea     rdi, [rel g_uvm_mapext]
    mov     rcx, UVM_MAPEXT_SIZE
    call    zero_mem
    lea     rdi, [rel g_uvm_mapext]
    mov     [rdi + UVM_MAPEXT_BASE], r12
    mov     [rdi + UVM_MAPEXT_LENGTH], r13

    mov     ecx, [rel g_gpu_tp]
    mov     [rdi + UVM_MAPEXT_ATTR_CNT], rcx
    xor     ebx, ebx                    ; rank = 0..tp-1
    lea     r8, [rdi + UVM_MAPEXT_ATTRS]
.fill_attr:
    mov     rax, rbx
    shl     rax, 8
    lea     r9, [rel g_gpu]
    add     r9, rax
    mov     rax, [r9 + GPU_UUID]
    mov     [r8 + 0], rax
    mov     rax, [r9 + GPU_UUID + 8]
    mov     [r8 + 8], rax
    mov     dword [r8 + 16], 1          ; UvmGpuMappingTypeReadWrite
    add     r8, UVM_MAPEXT_ATTR_STRIDE
    inc     ebx
    cmp     ebx, ecx
    jb      .fill_attr

    lea     r9, [rel g_gpu]
    mov     eax, [r9 + GPU_FD_CTL]
    mov     [rdi + UVM_MAPEXT_RMFD], eax
    mov     eax, [r9 + GPU_HROOT]
    mov     [rdi + UVM_MAPEXT_HCLIENT], eax
    mov     [rdi + UVM_MAPEXT_HMEMORY], r14d

    mov     edi, [r9 + GPU_FD_UVM]
    mov     rsi, IOCTL_UVM_MAP_EXTERNAL_ALLOCATION
    lea     rdx, [rel g_uvm_mapext]
    call    do_ioctl
    test    rax, rax
    js      .fail
    lea     rdi, [rel g_uvm_mapext]
    mov     eax, [rdi + UVM_MAPEXT_STATUS]
    mov     [rel g_gpu + GPU_LAST_ERR], eax
    test    eax, eax
    jnz     .fail
    xor     eax, eax
    jmp     .ret
.fail:
    mov     rax, -1
.ret:
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; set_rank_numa_policy(edi = rank): bind current thread mempolicy to rank PCIe NUMA node
; reset_numa_policy(): restore MPOL_DEFAULT
; ============================================================================
set_rank_numa_policy:
    push    rbx
    push    r12
    sub     rsp, 80                     ; [rsp+0..47] path, [rsp+48..63] readbuf, [rsp+64..71] mask
    mov     eax, edi
    shl     rax, 8
    lea     rcx, [rel g_gpu]
    mov     ebx, [rcx + rax + GPU_ID]
    shr     ebx, 8
    and     ebx, 0xff                   ; PCI bus number

    ; Copy "/sys/bus/pci/devices/0000:00:00.0/numa_node\0" (44 bytes)
    lea     rsi, [rel str_numa_tpl]
    mov     rdi, rsp
    mov     ecx, 44
    rep movsb
    lea     rcx, [rel hex_lower]
    mov     eax, ebx
    shr     eax, 4
    mov     dl, [rcx + rax]
    mov     [rsp + 26], dl
    mov     eax, ebx
    and     eax, 0xf
    mov     dl, [rcx + rax]
    mov     [rsp + 27], dl

    mov     eax, SYS_openat
    mov     edi, -100                   ; AT_FDCWD
    mov     rsi, rsp
    xor     edx, edx                    ; O_RDONLY
    xor     r10d, r10d
    syscall
    test    rax, rax
    js      .done
    mov     r12, rax                    ; fd

    mov     eax, SYS_read
    mov     rdi, r12
    lea     rsi, [rsp + 48]
    mov     edx, 15
    syscall
    mov     rbx, rax                    ; bytes read

    mov     eax, SYS_close
    mov     rdi, r12
    syscall

    cmp     rbx, 1
    jl      .done
    mov     byte [rsp + 48 + rbx], 0
    xor     ecx, ecx
    xor     eax, eax
    xor     edx, edx
.parse_nd:
    movzx   r8d, byte [rsp + 48 + rcx]
    sub     r8d, '0'
    cmp     r8d, 9
    ja      .parsed
    imul    eax, eax, 10
    add     eax, r8d
    mov     edx, 1
    inc     ecx
    jmp     .parse_nd
.parsed:
    test    edx, edx
    jz      .done
    cmp     eax, 64
    jae     .done
    mov     rcx, 1
    mov     edx, eax
    mov     ecx, edx
    mov     rax, 1
    shl     rax, cl
    mov     [rsp + 64], rax
    mov     eax, SYS_set_mempolicy
    mov     edi, MPOL_BIND
    lea     rsi, [rsp + 64]
    mov     edx, 64
    syscall
.done:
    add     rsp, 80
    pop     r12
    pop     rbx
    ret

reset_numa_policy:
    mov     eax, SYS_set_mempolicy
    xor     edi, edi                    ; MPOL_DEFAULT
    xor     esi, esi
    xor     edx, edx
    syscall
    ret

; alloc_sysmem_ar_buf(edi = owner_rank, rsi = target_va) -> eax = hMem (0 on fail)
; Allocates 64 MiB NUMA-local NV01_MEMORY_SYSTEM under owner_rank, CPU-mmaps at target_va,
; zeroes it, creates UVM external range, and maps into all TP ranks.
alloc_sysmem_ar_buf:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    sub     rsp, NVMEMALLOC_SIZE + 48
    mov     r12d, edi                   ; owner_rank
    mov     r14, rsi                    ; target_va

    mov     edi, r12d
    call    gpu_set_rank
    mov     edi, r12d
    call    set_rank_numa_policy

    mov     rdi, rsp
    mov     rcx, NVMEMALLOC_SIZE
    call    zero_mem
    mov     rbx, [rel g_gpu_ptr]
    mov     eax, [rbx + GPU_HROOT]
    mov     [rsp + NVMEMALLOC_OWNER], eax
    mov     dword [rsp + NVMEMALLOC_TYPE], NVOS32_TYPE_NOTIFIER
    mov     dword [rsp + NVMEMALLOC_FLAGS], NVOS32_FL_SYSMEM
    mov     dword [rsp + NVMEMALLOC_ATTR], NVOS32_ATTR_SYSMEM_4K
    mov     dword [rsp + NVMEMALLOC_ATTR2], NVOS32_ATTR2_SYSMEM_4K
    mov     dword [rsp + NVMEMALLOC_FORMAT], 6
    mov     qword [rsp + NVMEMALLOC_MEMSIZE], AR_BUF_BYTES
    mov     qword [rsp + NVMEMALLOC_ALIGN], 0x1000
    mov     qword [rsp + NVMEMALLOC_LIMIT], (AR_BUF_BYTES - 1)

    mov     edi, [rbx + GPU_HDEVICE]
    mov     esi, NV01_MEMORY_SYSTEM
    mov     rdx, rsp
    mov     ecx, NVMEMALLOC_SIZE
    mov     r8d, [rbx + GPU_HROOT]
    call    rm_alloc
    mov     ebp, eax                    ; ebp = hMem
    call    reset_numa_policy
    test    ebp, ebp
    jz      .fail

    ; CPU mmap at exact same VA (MAP_FIXED -> cpu_ptr == target_va)
    mov     edi, ebp
    mov     rsi, AR_BUF_BYTES
    mov     rdx, r14
    xor     ecx, ecx
    mov     r8d, 1                      ; is_sysmem = 1
    call    gpu_map_to_cpu
    cmp     rax, r14
    jne     .fail

    ; Zero the 64 MiB coherent sysmem buffer
    mov     rdi, r14
    xor     eax, eax
    mov     rcx, (AR_BUF_BYTES >> 3)
    rep stosq
    sfence

    ; UVM_CREATE_EXTERNAL_RANGE for [target_va, target_va + 64 MiB)
    lea     rdi, [rsp + NVMEMALLOC_SIZE]
    mov     rcx, UVM_EXTRANGE_SIZE
    call    zero_mem
    mov     [rsp + NVMEMALLOC_SIZE + UVM_EXTRANGE_BASE], r14
    mov     qword [rsp + NVMEMALLOC_SIZE + UVM_EXTRANGE_LENGTH], AR_BUF_BYTES
    mov     edi, [rbx + GPU_FD_UVM]
    mov     rsi, IOCTL_UVM_CREATE_EXTERNAL_RANGE
    lea     rdx, [rsp + NVMEMALLOC_SIZE]
    call    do_ioctl
    test    rax, rax
    js      .fail
    mov     eax, [rsp + NVMEMALLOC_SIZE + UVM_EXTRANGE_STATUS]
    mov     [rel g_gpu + GPU_LAST_ERR], eax
    test    eax, eax
    jnz     .fail

    ; UVM_MAP_EXTERNAL_ALLOCATION into ALL tp_count GPUs
    mov     rdi, r14
    mov     rsi, AR_BUF_BYTES
    mov     edx, ebp
    call    uvm_map_all_ranks
    test    rax, rax
    js      .fail

    mov     eax, ebp
    jmp     .ret
.fail:
    xor     eax, eax
.ret:
    add     rsp, NVMEMALLOC_SIZE + 48
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; gpu_init_multi(rdi = &gpu_indices_u32, rsi = tp_count) -> rax = 0 or <0
; ============================================================================
gpu_init_multi:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40

    mov     r12, rdi                    ; &gpu_indices_u32
    mov     r13d, esi                   ; tp_count
    test    r13d, r13d
    jz      .err35
    cmp     r13d, MAX_TP
    ja      .err35

    lea     rdi, [rel g_gpu]
    mov     rcx, GPU_CTX_SIZE * MAX_TP
    call    zero_mem
    lea     rdi, [rel g_ar_va]
    mov     rcx, MAX_TP * 8
    call    zero_mem
    lea     rdi, [rel g_ar_sys_va]
    mov     rcx, MAX_TP * 8
    call    zero_mem
    lea     rdi, [rel g_ar_p2p_hmems]
    mov     rcx, MAX_TP * 4
    call    zero_mem
    lea     rdi, [rel g_p2p_handles]
    mov     rcx, MAX_P2P_PAIRS * 4
    call    zero_mem

    mov     qword [rel g_ar_cpu], 0
    mov     qword [rel g_ar_sys_s0], 0
    mov     qword [rel g_ar_sys_s1], 0
    mov     qword [rel g_ar_p2p_va], 0
    mov     dword [rel g_ar_p2p_active], 0
    mov     dword [rel g_ar_sys_hmem], 0
    mov     dword [rel g_ar_sys_hmem1], 0
    mov     rax, GPU_LOW_VA_BASE
    mov     [rel g_low_va_cur], rax
    mov     rax, GPU_HIGH_VA_BASE
    mov     [rel g_high_va_cur], rax
    mov     [rel g_gpu_tp], r13d
    xor     edi, edi
    call    gpu_set_rank

    call    gpu_init_shared
    test    rax, rax
    js      .ret

    xor     ebx, ebx                    ; rank = 0..tp-1
.rank_lp:
    mov     edi, ebx
    call    gpu_set_rank
    test    ebx, ebx
    jz      .rank_go
    lea     rsi, [rel g_gpu]
    mov     rdi, [rel g_gpu_ptr]
    mov     eax, [rsi + GPU_FD_CTL]
    mov     [rdi + GPU_FD_CTL], eax
    mov     eax, [rsi + GPU_FD_UVM]
    mov     [rdi + GPU_FD_UVM], eax
    mov     eax, [rsi + GPU_FD_UVM2]
    mov     [rdi + GPU_FD_UVM2], eax
    mov     eax, [rsi + GPU_HROOT]
    mov     [rdi + GPU_HROOT], eax
.rank_go:
    mov     edi, [r12 + rbx*4]
    call    gpu_init_rank
    test    rax, rax
    js      .ret
    inc     ebx
    cmp     ebx, r13d
    jb      .rank_lp

    ; Reserve 64 MiB (tp < 8) or 128 MiB (tp == 8, dual-NUMA S0 + S1) low VA
    mov     rdi, AR_BUF_BYTES
    cmp     r13d, 8
    jne     .one_buf_va
    shl     rdi, 1                      ; 128 MiB contiguous
.one_buf_va:
    mov     rsi, 0x200000               ; 2 MiB aligned
    mov     edx, 1                      ; low VA (<40-bit)
    call    alloc_va
    mov     r14, rax                    ; r14 = s0_va

    ; Buffer 0: 64 MiB NUMA-local to rank 0
    xor     edi, edi
    mov     rsi, r14
    call    alloc_sysmem_ar_buf
    test    eax, eax
    jz      .err36
    mov     [rel g_ar_sys_hmem], eax
    mov     [rel g_ar_cpu], r14
    mov     [rel g_ar_sys_s0], r14
    mov     r15, r14                    ; default s1_va = s0_va

    ; Buffer 1 (TP8): 64 MiB NUMA-local to rank 4 at s0_va + 64 MiB
    cmp     r13d, 8
    jne     .set_ptrs
    lea     r15, [r14 + AR_BUF_BYTES]
    mov     edi, 4
    mov     rsi, r15
    call    alloc_sysmem_ar_buf
    test    eax, eax
    jz      .err36
    mov     [rel g_ar_sys_hmem1], eax

.set_ptrs:
    mov     [rel g_ar_sys_s1], r15
    xor     ecx, ecx
    lea     r8, [rel g_ar_va]
    lea     r9, [rel g_ar_sys_va]
.set_ar:
    mov     [r8 + rcx*8], r14
    mov     [r9 + rcx*8], r14
    inc     ecx
    cmp     ecx, r13d
    jb      .set_ar

    xor     edi, edi
    call    gpu_set_rank
    xor     eax, eax
    jmp     .ret

.err35: mov rax, -35
        jmp .ret
.err36: mov rax, -36
.ret:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; gpu_enable_p2p() -> rax = 1 if Full Push-Only BAR1 Mesh active, 0 if sysmem
; Step 0: Mixed-GPU safety guard (NV2080_CTRL_CMD_BUS_GET_PCI_INFO pciDeviceId).
; Step 1: All-pairs NV50_P2P (0x503B) + UVM_ENABLE_PEER_ACCESS (0x1d).
; Step 2: Contiguous tp * 32 MiB high VA where each rank r owns a 32 MiB local
;         HBM2e receive mailbox at p2p_base + r * AR_P2P_STRIDE mapped into all ranks.
; ============================================================================
gpu_enable_p2p:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, NVMEMALLOC_SIZE + 64   ; +[NVMEMALLOC_SIZE+48] pair_cnt, +[+52] rank0_pciid

    mov     r13d, [rel g_gpu_tp]
    cmp     r13d, 2
    jb      .no_p2p
    mov     dword [rsp + NVMEMALLOC_SIZE + 48], 0
    mov     dword [rsp + NVMEMALLOC_SIZE + 52], 0
    lea     r12, [rel g_gpu]

    ; Step 0: Verify all ranks share the same PCI Device ID (avoid mixed BAR1 size Xid 119)
    xor     ebx, ebx
.pci_chk:
    mov     edi, ebx
    call    gpu_set_rank
    lea     rdi, [rel g_tmp_params]
    mov     rcx, 16
    call    zero_mem
    mov     rax, [rel g_gpu_ptr]
    mov     edi, [rax + GPU_HSUBDEV]
    mov     esi, NV2080_CTRL_CMD_BUS_GET_PCI_INFO
    lea     rdx, [rel g_tmp_params]
    mov     ecx, 16
    call    rm_control
    test    eax, eax
    jnz     .pci_next
    mov     eax, [rel g_tmp_params]     ; pciDeviceId
    test    ebx, ebx
    jnz     .pci_cmp
    mov     [rsp + NVMEMALLOC_SIZE + 52], eax
    jmp     .pci_next
.pci_cmp:
    cmp     eax, [rsp + NVMEMALLOC_SIZE + 52]
    jne     .mixed_gpu
.pci_next:
    inc     ebx
    cmp     ebx, r13d
    jb      .pci_chk

    xor     edi, edi
    call    gpu_set_rank

    ; Step 1: Enable NV50_P2P + UVM_ENABLE_PEER_ACCESS for all unordered pairs (i < j)
    xor     ebp, ebp                    ; i = 0..tp-2
.pair_i:
    lea     ebx, [rbp + 1]              ; j = i+1..tp-1
.pair_j:
    cmp     ebx, r13d
    jae     .next_i
    mov     rax, rbp
    shl     rax, 8
    lea     r14, [r12 + rax]            ; ctx[i]
    mov     rax, rbx
    shl     rax, 8
    lea     r15, [r12 + rax]            ; ctx[j]

    lea     rdi, [rel g_tmp_params]
    mov     rcx, NV503B_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     eax, [r14 + GPU_HSUBDEV]
    mov     [rdx + NV503B_HSUBDEV], eax
    mov     eax, [r15 + GPU_HSUBDEV]
    mov     [rdx + NV503B_HPEER_SUBDEV], eax
    mov     edi, [r12 + GPU_HROOT]
    mov     esi, NV50_P2P
    mov     ecx, NV503B_SIZE
    mov     r8d, [r12 + GPU_HROOT]
    call    rm_alloc
    test    eax, eax
    jz      .fallback
    mov     ecx, [rsp + NVMEMALLOC_SIZE + 48]
    lea     rdx, [rel g_p2p_handles]
    mov     [rdx + rcx*4], eax
    inc     ecx
    mov     [rsp + NVMEMALLOC_SIZE + 48], ecx

    lea     rdi, [rel g_tmp_params]
    mov     rcx, UVM_PEER_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     rax, [r14 + GPU_UUID]
    mov     [rdx + UVM_PEER_UUID_A], rax
    mov     rax, [r14 + GPU_UUID + 8]
    mov     [rdx + UVM_PEER_UUID_A + 8], rax
    mov     rax, [r15 + GPU_UUID]
    mov     [rdx + UVM_PEER_UUID_B], rax
    mov     rax, [r15 + GPU_UUID + 8]
    mov     [rdx + UVM_PEER_UUID_B + 8], rax
    mov     edi, [r12 + GPU_FD_UVM]
    mov     rsi, IOCTL_UVM_ENABLE_PEER_ACCESS
    call    do_ioctl
    test    rax, rax
    js      .fallback
    lea     rdx, [rel g_tmp_params]
    mov     eax, [rdx + UVM_PEER_STATUS]
    test    eax, eax
    jz      .peer_ok
    cmp     eax, 0x34                   ; already enabled (NVLink)
    jne     .fallback
.peer_ok:
    inc     ebx
    jmp     .pair_j
.next_i:
    inc     ebp
    lea     eax, [rbp + 1]
    cmp     eax, r13d
    jb      .pair_i

    ; Step 2: Reserve contiguous tp * 32 MiB high VA and allocate each rank local HBM2e mailbox
    mov     eax, r13d
    imul    rax, rax, AR_P2P_STRIDE
    mov     rdi, rax
    mov     rsi, 0x200000
    xor     edx, edx                    ; high VA
    call    alloc_va
    mov     r14, rax                    ; r14 = p2p_base
    mov     [rel g_ar_p2p_va], r14

    xor     ebx, ebx                    ; r = 0..tp-1
.mb_lp:
    cmp     ebx, r13d
    jae     .mb_done
    mov     edi, ebx
    call    gpu_set_rank
    mov     r15, [rel g_gpu_ptr]

    ; Allocate 32 MiB local HBM2e on rank r
    mov     rdi, rsp
    mov     rcx, NVMEMALLOC_SIZE
    call    zero_mem
    mov     eax, [r15 + GPU_HROOT]
    mov     [rsp + NVMEMALLOC_OWNER], eax
    mov     dword [rsp + NVMEMALLOC_TYPE], NVOS32_TYPE_IMAGE
    mov     dword [rsp + NVMEMALLOC_FLAGS], NVOS32_FL_VRAM
    mov     dword [rsp + NVMEMALLOC_ATTR], NVOS32_ATTR_VRAM_2M
    mov     dword [rsp + NVMEMALLOC_ATTR2], NVOS32_ATTR2_VRAM_2M
    mov     dword [rsp + NVMEMALLOC_FORMAT], 6
    mov     qword [rsp + NVMEMALLOC_MEMSIZE], AR_P2P_STRIDE
    mov     qword [rsp + NVMEMALLOC_ALIGN], 0x200000
    mov     qword [rsp + NVMEMALLOC_LIMIT], (AR_P2P_STRIDE - 1)

    mov     edi, [r15 + GPU_HDEVICE]
    mov     esi, NV01_MEMORY_LOCAL_USER
    mov     rdx, rsp
    mov     ecx, NVMEMALLOC_SIZE
    mov     r8d, [r15 + GPU_HROOT]
    call    rm_alloc
    test    eax, eax
    jz      .free_mbs
    mov     ebp, eax                    ; ebp = hMem_r
    lea     rcx, [rel g_ar_p2p_hmems]
    mov     [rcx + rbx*4], ebp

    ; va_r = p2p_base + r * AR_P2P_STRIDE
    mov     rax, rbx
    imul    rax, rax, AR_P2P_STRIDE
    add     rax, r14                    ; rax = va_r
    push    rax

    lea     rdi, [rsp + 8 + NVMEMALLOC_SIZE]
    mov     rcx, UVM_EXTRANGE_SIZE
    call    zero_mem
    mov     rax, [rsp]
    mov     [rsp + 8 + NVMEMALLOC_SIZE + UVM_EXTRANGE_BASE], rax
    mov     qword [rsp + 8 + NVMEMALLOC_SIZE + UVM_EXTRANGE_LENGTH], AR_P2P_STRIDE
    mov     edi, [r12 + GPU_FD_UVM]
    mov     rsi, IOCTL_UVM_CREATE_EXTERNAL_RANGE
    lea     rdx, [rsp + 8 + NVMEMALLOC_SIZE]
    call    do_ioctl
    test    rax, rax
    js      .mb_pop_fail
    mov     eax, [rsp + 8 + NVMEMALLOC_SIZE + UVM_EXTRANGE_STATUS]
    test    eax, eax
    jnz     .mb_pop_fail

    mov     rdi, [rsp]
    mov     rsi, AR_P2P_STRIDE
    mov     edx, ebp
    call    uvm_map_all_ranks
    test    rax, rax
    js      .mb_pop_fail

    ; Zero rank r 32 MiB mailbox from zeroed 64 MiB sysmem buffer via rank r Copy Engine
    pop     rdi                         ; va_r
    mov     rsi, [rel g_ar_cpu]
    mov     rdx, AR_P2P_STRIDE
    call    gpu_dma_copy

    inc     ebx
    jmp     .mb_lp

.mb_pop_fail:
    pop     rax
.free_mbs:
    ; Cleanly unmap & free any mailboxes allocated for ranks 0..ebx
    xor     ecx, ecx
.fmb_lp:
    cmp     ecx, r13d
    jae     .fallback
    push    rcx
    mov     rax, rcx
    imul    rax, rax, AR_P2P_STRIDE
    add     rax, r14
    lea     rdi, [rsp + 8 + NVMEMALLOC_SIZE]
    mov     rcx, UVM_FREE_SIZE
    call    zero_mem
    mov     rcx, [rsp]
    mov     rax, rcx
    imul    rax, rax, AR_P2P_STRIDE
    add     rax, r14
    mov     [rsp + 8 + NVMEMALLOC_SIZE + UVM_FREE_BASE], rax
    mov     qword [rsp + 8 + NVMEMALLOC_SIZE + UVM_FREE_LENGTH], AR_P2P_STRIDE
    mov     edi, [r12 + GPU_FD_UVM]
    mov     rsi, IOCTL_UVM_FREE
    lea     rdx, [rsp + 8 + NVMEMALLOC_SIZE]
    call    do_ioctl

    mov     rcx, [rsp]
    lea     rdx, [rel g_ar_p2p_hmems]
    mov     eax, [rdx + rcx*4]
    test    eax, eax
    jz      .fmb_next
    mov     dword [rdx + rcx*4], 0
    mov     r8, rcx
    shl     r8, 8
    lea     r8, [r12 + r8]
    mov     edx, [r8 + GPU_HROOT]
    mov     [rsp + 8 + 0], edx
    mov     edx, [r8 + GPU_HDEVICE]
    mov     [rsp + 8 + 4], edx
    mov     [rsp + 8 + 8], eax
    mov     dword [rsp + 8 + 12], 0
    mov     edi, [r12 + GPU_FD_CTL]
    mov     esi, IOCTL_NV_RM_FREE
    lea     rdx, [rsp + 8]
    call    do_ioctl
.fmb_next:
    pop     rcx
    inc     ecx
    jmp     .fmb_lp

.mb_done:
    xor     edi, edi
    call    gpu_set_rank
    mov     dword [rel g_ar_p2p_active], 1
    xor     ecx, ecx
    lea     r8, [rel g_ar_va]
.set_p2p:
    mov     [r8 + rcx*8], r14
    inc     ecx
    cmp     ecx, r13d
    jb      .set_p2p
    mov     eax, 1
    jmp     .ret

.mixed_gpu:
    xor     edi, edi
    call    gpu_set_rank
    lea     rdi, [rel str_p2p_mixed]
    call    sys_write_stderr
    xor     eax, eax
    jmp     .ret

.fallback:
    xor     edi, edi
    call    gpu_set_rank
    xor     ebx, ebx
.free_p2p_lp:
    cmp     ebx, MAX_P2P_PAIRS
    jae     .free_p2p_done
    lea     rcx, [rel g_p2p_handles]
    mov     eax, [rcx + rbx*4]
    test    eax, eax
    jz      .free_p2p_next
    mov     dword [rcx + rbx*4], 0
    mov     edx, [r12 + GPU_HROOT]
    mov     [rsp + 0], edx
    mov     [rsp + 4], edx
    mov     [rsp + 8], eax
    mov     dword [rsp + 12], 0
    mov     edi, [r12 + GPU_FD_CTL]
    mov     esi, IOCTL_NV_RM_FREE
    mov     rdx, rsp
    call    do_ioctl
.free_p2p_next:
    inc     ebx
    jmp     .free_p2p_lp
.free_p2p_done:
    mov     dword [rel g_ar_p2p_active], 0
    mov     qword [rel g_ar_p2p_va], 0
    mov     r14, [rel g_ar_sys_s0]
    xor     ecx, ecx
    lea     r8, [rel g_ar_va]
.restore_sys:
    mov     [r8 + rcx*8], r14
    inc     ecx
    cmp     ecx, r13d
    jb      .restore_sys

    lea     rdi, [rel str_p2p_fb]
    call    sys_write_stderr
.no_p2p:
    xor     eax, eax
.ret:
    add     rsp, NVMEMALLOC_SIZE + 64
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; sys_write_stderr(rdi = nul-terminated string)
sys_write_stderr:
    push    rdi
    xor     ecx, ecx
.len_lp:
    cmp     byte [rdi + rcx], 0
    je      .do_wr
    inc     rcx
    jmp     .len_lp
.do_wr:
    pop     rsi
    mov     rdx, rcx
    mov     edi, 2
    mov     eax, SYS_write
    syscall
    ret

; ============================================================================
; Minimal zero-libc stdout print utilities
; ============================================================================
; sys_write_str(rdi = nul-terminated string)
sys_write_str:
    push    rdi
    xor     ecx, ecx
.len_lp:
    cmp     byte [rdi + rcx], 0
    je      .do_wr
    inc     rcx
    jmp     .len_lp
.do_wr:
    pop     rsi
    mov     rdx, rcx
    mov     edi, 1
    mov     eax, SYS_write
    syscall
    ret

; sys_print_u64(rdi = value)
sys_print_u64:
    sub     rsp, 32
    lea     rsi, [rsp + 31]
    mov     rax, rdi
    mov     ecx, 10
    xor     r8d, r8d
    test    rax, rax
    jnz     .lp
    mov     byte [rsi], '0'
    mov     r8d, 1
    jmp     .wr
.lp:
    xor     edx, edx
    div     rcx
    add     dl, '0'
    mov     [rsi], dl
    dec     rsi
    inc     r8d
    test    rax, rax
    jnz     .lp
    inc     rsi
.wr:
    mov     edi, 1
    mov     rdx, r8
    mov     eax, SYS_write
    syscall
    add     rsp, 32
    ret

; sys_print_hex64(rdi = value)
sys_print_hex64:
    sub     rsp, 32
    mov     byte [rsp], '0'
    mov     byte [rsp + 1], 'x'
    mov     rcx, 16
    mov     rax, rdi
.lp:
    mov     rdx, rax
    and     edx, 15
    cmp     edx, 10
    jb      .dig
    add     dl, 'a' - 10
    jmp     .st
.dig:
    add     dl, '0'
.st:
    mov     [rsp + rcx + 1], dl
    shr     rax, 4
    dec     rcx
    jnz     .lp
    mov     edi, 1
    mov     rsi, rsp
    mov     edx, 18
    mov     eax, SYS_write
    syscall
    add     rsp, 32
    ret
