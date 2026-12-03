<div align="center">

# llm-asm-ga100

**Pure x86-64 NASM + hand-assembled NVIDIA Ampere GA100 (`SM80`) & GA10x (`SM86`) multi-GPU SASS LLM inference engine.**  
*Zero `libcuda.so`. Zero `cuBLAS`. Zero `NCCL`. Zero `libc`. `539 KiB` static ELF running `Qwen3.5-35B-A3B` at `302` to `356 tok/s` single-GPU and up to `417.2 tok/s` / `6,487 tok/s` prefill (TP2 Push-Only BAR1 P2P), `403.3 tok/s` / `5,031 tok/s` prefill (TP4), and `300.2 tok/s` / `4,587 tok/s` prefill (TP8, `640 GiB`, `6.43x` over naive All-to-All) on A100 80GB PCIe and CMP 170HX.*

[Quick Start](#quick-build--run-archsm80) · [Multi-GPU Benchmarks](#single-gpu--multi-gpu-benchmarks) · [8-Card P2P, NCCL & A100 ECC](#8-card-ga100-640-gib-p2p-nccl--flashed-a100-ecc--oc) · [Porting Guide](00-engine/PORTING_GA100.md) · [Upstream PR #109](https://github.com/alesha-pro/llm.asm/pull/109) · [MIT License](LICENSE)

<a href="https://isaacmaple.com/"><img src="https://cmp.wiki/shared/im-mark.svg" width="20" height="20" alt="" align="top"></a> GA100 (`SM80`) port by [Isaac Maple](https://isaacmaple.com/)

</div>

---

## GA100 (`SM80`, A100 & CMP 170HX) Single-GPU & Multi-GPU Engine

This repository extends [`alesha-pro/llm.asm`](https://github.com/alesha-pro/llm.asm) with native **NVIDIA Ampere GA100 (`SM80`, `NVC6C0_QMDV02_04`)** Linux-static single-GPU and multi-GPU Tensor Parallel (`TP2` / `TP4` / `TP8`) + Expert Parallel (`EP`) support across the `00-engine` stack (`qwen35-moe`, `dense`, `multi-arch`, `runtime/http-server`, and `tools/sass-toolchain`):

- **Unified R615 / R580 NVRM runtime ABI:** One `ARCH=sm80` binary probes R610/R615 (`376 B`) channel allocation first and falls back to R580/R595 (`368 B`) on status `0x1f`/`0x20`, running unmodified on both Stock NVIDIA `615.71.09` and the open-source Rust driver [`nvdriver-ga100-cmp`](https://github.com/darkmaniac7/nvdriver-ga100-cmp) (`nvidia_rs.ko`, `gsp_abi=580` or `615`).
- **Single-GPU `SM80` SASS & fused decode kernels (`0.000000e+00` bit-exact logit parity across all `248,320` logits):**
  - `SM80_ZERO_I2F`: pure-ALU IEEE-754 magic-bias `IADD3 +0x4b400000` + `FADD -0xcb400000` replacing variable-latency XU `I2F` in `EMIT_IMMA64x128_ACC8` and `EMIT_Q4K_DP4A_COMPUTE`.
  - `GA100_DELTA_1W`: 1-warp/CTA (`block_x=32`) `k_delta128_prefill` eliminating tail waves across 108 to 128 SM GA100 GPUs.
  - `GA100_Q8_PIPE`: 2-stage software-pipelined `k_gemv_q8_dp4a` (~`1,500 GB/s` effective HBM2e).
  - `GA100_FUSE_DECODE`: eliminates `160` dependent QMD launches per decode token on 40-layer MoE models.
- **Multi-GPU `TP2` / `TP4` / `TP8` Turbo-v3 (`539 KiB` static ELF, zero `NCCL`, zero `libcuda.so`, zero `numactl`):**
  - **Auto-NUMA `64 MiB` coherent sysmem + 2-level hierarchical prefill (`k_allreduce_prefill_hier_sm80`):** automatically binds each socket buffer to the GPU PCIe `numa_node` via `SYS_set_mempolicy(MPOL_BIND)`, fits full `pp512` in a single chunk across 64 CTAs, uses Owner-CTA Reduce-Scatter + AllGather on TP4, and reduces socket-0 (`0..3`) and socket-1 (`4..7`) locally on TP8 before merging only the socket owners across xGMI (`16x` less cross-NUMA traffic in FP32, `32x` less with `--ar-bf16`).
  - **True Push-Only BAR1 P2P Mesh (`--p2p`, `k_allreduce_prefill_p2p_sm80` + `k_allreduce_norm_quant256_p2p_sm80`):** contiguous `tp x 32 MiB` per-rank local HBM2e receive mailboxes with zero remote PCIe reads and an automatic `NV2080_CTRL_CMD_BUS_GET_PCI_INFO` mixed-GPU safety guard that falls back cleanly to coherent sysmem if A100 (`0x20B5`) and CMP 170HX (`0x20C2`) cards are mixed.
  - **Fused 1-shot Dual-NUMA decode `AllReduce + Residual + RMSNorm + Q8_1 Quant` + Fused TP MoE:** eliminates `200` QMDs/tok across 40 layers; default FP32 wire and opt-in `--ar-bf16` pure-ALU `PRMT` wire both preserve exact `32/32` greedy token parity vs TP1 across all TP2, TP4, and TP8 configs (bit-for-bit identical between sysmem and BAR1 P2P).
  - **Live multi-GPU OpenAI HTTP/SSE Server (`49 KiB` `asm-llm-server` + `qwen35 --serve-abi`):** serves `/v1/models` and streaming `/v1/chat/completions` directly across TP2 (`27.7 ms` warm TTFT, `358.4 tok/s`), TP4 (`29.0 ms` TTFT, `340.7 tok/s`), and TP8 (`33.0 ms` TTFT, `276.3 tok/s`) with dynamic per-request temperature.
- **Per-arch build isolation & zero `SM86` impact:** `ARCH=sm80` builds into `build-sm80/` while default `ARCH=sm86` builds into `build/`, keeping default SM86 `.text`/`.rodata`/`.data` sections byte-for-byte identical to upstream.

---

### Single-GPU & Multi-GPU Benchmarks

Measured on `Qwen3.5-35B-A3B-Q4_K_M.gguf` (`20.49 GiB`) on a dual AMD EPYC 7302 8x GA100 (`640 GiB`, `984 SMs`, 2x native flashed A100 80GB PCIe + 6x CMP 170HX 80GB) chassis with exact PCI device matching (`CUDA_DEVICE_ORDER=PCI_BUS_ID`), Stock NVIDIA `615.71.09`, comparing `llama-bench` (`-ngl 99 -fa 1`; `-sm layer` for multi-GPU since `-sm row` is unsupported on this architecture) against `llm.asm` `qwen35` (`ARCH=sm80`, `539 KiB` static ELF):

| Configuration | `pp128` | `pp512` | `tg64` | `tg128` | Decode vs `llama-bench` |
|---|---:|---:|---:|---:|---:|
| **`llama-bench` TP1 A100 80GB PCIe** (`128 SMs`, stock `1410 / 1512 MHz`) | `3,188.6` | `5,757.5` | `154.1` | `154.9` | `1.00x` |
| **`llama-bench` TP1 CMP 170HX 80GB** (`126 SMs`, stock `1695 / 1728 MHz`) | `3,201.0` | `5,712.1` | `160.9` | `163.3` | `1.00x` |
| **`llama-bench` TP2 A100 (`-sm layer`)** | `3,095.9` | `5,568.0` | `152.7` | `154.6` | `1.00x` |
| **`llama-bench` TP4 CMP (`-sm layer`)** | - | `4,459.0` | `128.3` | - | `1.00x` |
| **`llama-bench` TP8 ALL 8 (`640 GiB`, `-sm layer`)** | - | `4,537.0` | `130.5` | - | `1.00x` |
| `llm.asm` TP1 A100 80GB PCIe (stock) | `3,527.7` | `7,316.6` | `302.8` | `298.1` | **`1.96x`** |
| `llm.asm` TP1 CMP 170HX 80GB (stock) | `2,907.4` | `6,526.6` | `329.7` | `327.7` | **`2.05x`** |
| `llm.asm` TP1 CMP 170HX 80GB (`+250` GPC VF OC) | **`3,970.1`** | **`7,905.5`** | **`356.4`** | **`353.0`** | **`2.22x`** |
| `llm.asm` TP1 CMP 170HX 48GB (`nvidia_rs.ko` `gsp_abi=580`, `1140 / 1215 MHz`) | - | `5,251.3` | - | `285.5` | **`1.87x`** |
| `llm.asm` TP2 A100 (auto-NUMA sysmem, FP32) | `2,586.5` | `3,682.2` | `330.3` | `325.6` | **`2.16x`** |
| `llm.asm` TP2 A100 (auto-NUMA sysmem, `--ar-bf16`) | `3,162.0` | `5,248.8` | `342.7` | `336.6` | **`2.24x`** |
| `llm.asm` TP2 CMP PHB (auto-NUMA sysmem, `--ar-bf16`) | `3,147.9` | `5,921.2` | `357.9` | `354.3` | - |
| `llm.asm` TP2 CMP PHB (Push-Only `--p2p`, FP32) | `3,127.3` | `5,899.1` | **`383.5`** | `379.4` | **`2.51x`** |
| **`llm.asm` TP2 CMP PHB (Push-Only `--p2p --ar-bf16`, stock)** | `3,321.4` | **`6,427.8`** | `376.8` | **`380.0`** | **`2.47x`** |
| **`llm.asm` TP2 CMP PHB (Push-Only `--p2p --ar-bf16`, `+250` OC)** | **`3,341.0`** | **`6,487.0`** | `373.4` (`407.1` FP32) | **`417.2`** | **`2.70x`** |
| `llm.asm` TP2 Mixed PHB (1x A100 + 1x CMP, `--ar-bf16`) | `2,889.9` | `4,873.2` | `345.8` | `339.4` | - |
| `llm.asm` TP4 CMP Socket 1 (Owner-CTA sysmem, FP32) | `2,315.8` | `3,274.4` | `344.5` | `355.7` | **`2.69x`** |
| **`llm.asm` TP4 CMP Socket 1 (Owner-CTA sysmem, `--ar-bf16`, stock)** | `3,030.8` | **`5,016.7`** | `332.2` | **`367.6`** | **`2.87x`** |
| **`llm.asm` TP4 CMP Socket 1 (Owner-CTA sysmem, `--ar-bf16`, `+250` OC)** | **`3,078.7`** | **`5,030.7`** | `344.5` | **`403.3`** | **`3.14x`** |
| `llm.asm` TP4 Mixed Socket 0 (2x A100 + 2x CMP, `--p2p` guard -> sysmem, `--ar-bf16`) | `2,932.4` | **`4,967.8`** | **`359.5`** | `358.8` | **`2.80x`** |
| `llm.asm` TP8 ALL 8 (`640 GiB`, `984 SMs`, Dual-NUMA Hier, FP32) | `2,033.7` | `2,780.6` | `292.7` | `290.9` | **`2.24x`** |
| **`llm.asm` TP8 ALL 8 (`640 GiB`, `984 SMs`, Dual-NUMA Hier, `--ar-bf16`)** | **`2,894.6`** | **`4,586.9`** | `294.5` | **`300.2`** | **`2.30x`** |

All speeds in `tok/s` with zero `numactl` wrappers required. Strict parity verified across all 11 multi-GPU configurations on silicon with zero Xids (`32/32` exact greedy tokens matching TP1 A100; decode RMSE `0.024-0.033`, prefill RMSE `0.007-0.041`, and bit-for-bit identical logits between coherent sysmem and Push-Only BAR1 P2P Mesh). Note on topology selection: on same-root-complex `PHB` pairs (`6,7`), Push-Only `--p2p` leads both prefill (`6,427.8` vs `5,921.2 tok/s`, beating single-GPU CMP `5,423.6 tok/s`) and decode (`383.5` vs `357.9 tok/s`); on AMD EPYC `NODE`/`SYS` quads and octets, auto-NUMA coherent sysmem leads prefill (`5,016.7` TP4, `4,586.9` TP8) because cross-root-complex PCIe P2P writes throttle on EPYC Infinity Fabric.

---

### 8-Card GA100 (`640 GiB`) P2P, NCCL & Flashed A100 ECC / OC

Measured across the 8-GPU GA100 PCIe Gen4 x16 chassis (2x native flashed A100 80GB PCIe with `128`/`124` SMs + 6x CMP 170HX 80GB):

- **Native Flashed A100 80GB PCIe Hardware ECC & MIG:** BAR0 registers confirm `OPT_ECC_EN (0x820228) = 0x1`, `OPT_SS_DP (0x820224) = 0x0`, and `FBPA_BCAST ECC_CTRL (0x9a0470) = 0x41` active across all `12/12` FBPAs, `79.28 GiB` CUDA usable VRAM, `128 GiB` BAR1, and 8-slice MIG (`1g.10gb` x8, `5 NVDEC`, `1 NVJPG`, `1 OFA`). Simultaneous 6-pattern verify across both A100s checked **`1,824 GiB` (`1.78 TiB`)** at `1,446 GB/s/card` with **`0` mismatches and `0/0` volatile & aggregate ECC errors**.
- **A100 Stock vs CMP 170HX OC (`8192^3` cuBLAS GEMMs + 2 GiB STREAM Triad, `300 W` PL):**
  - **A100 80GB PCIe (`128 SMs`, stock `1410 / 1512 MHz`):** `1,691.3 GB/s` STREAM, `22.82 TF` FP64-TC (`+17%` vs 108-SM retail A100), **`150.89 TF`** TF32, **`274.91 TF`** FP16, **`324.69 TF`** BF16, **`467.50 TOPS`** INT8 (`219-243 W`).
  - **CMP 170HX 80GB (`126 SMs`, stock / `+300` GPC VF OC):** **`2,007.1 GB/s`** stock STREAM (`1728 MHz` HBM2e, `+19%` higher bandwidth than stock A100), `22.18 -> 25.47 TF` FP64-TC, `118.61 -> 124.42 TF` TF32, `220.60 -> 235.59 TF` FP16, `266.18 -> 294.81 TF` BF16, `373.98 -> 391.71 TOPS` INT8 (EDPp-clamped at `~185-191 W`). Stock A100 VBIOS locks NVML VF offsets to `[0..0]` yet beats `+300 MHz` OC CMP by `+10%` to `+21%` on Tensor Core GEMMs, while CMP wins HBM-bound single-token decode.
- **8x8 CUDA P2P & NCCL Collective Topology:**
  - `CMP <-> CMP` PHB pairs hit **`47.71 GB/s`** bidirectional P2P (`24.12 GB/s` unidirectional); `A100 <-> A100` hits **`39.10 GB/s`** bidirectional (`26.39 GB/s` unidirectional).
  - Homogeneous CMP NCCL P2P AllReduce (`256 MiB`) sustains **`10.99 GB/s`** (TP2 PHB), **`10.97 GB/s`** (TP4 NUMA1, `2.43x` vs SHM `4.52 GB/s`), and **`10.97 GB/s`** (TP6 cross-NUMA `480 GiB`).
  - **Mixed-chassis BAR1 rule:** Direct `CMP (64 GiB BAR1) -> A100 (128 GiB BAR1)` P2P drops 40x to `0.68 GB/s` and sustained SM push triggers GSP timeout (`Xid 119`). Use `NCCL_P2P_DISABLE=1` / coherent sysmem for mixed A100+CMP groups (which `llm.asm` defaults to automatically).
- **Direct Wire AllReduce Latency (`80` AllReduces/tok):** NUMA-local `4 KiB` coherent sysmem achieves **`5.88 us`** (TP2 A100, `0.47 ms/tok`), **`7.24 us`** (TP2 CMP PHB vs `6.33 us` BAR1 push-mesh), **`9.72 us`** (TP4 CMP vs `9.23 us` push-mesh, `0.78 ms/tok`), and **`16.14 us`** (TP8 all 8 cards, `1.29 ms/tok`).

---

### Quick Build & Run (`ARCH=sm80`)

```sh
# Full GA100 (SM80) engine suite (qwen35, asm-llm-gpu, multi-arch, asm-llm-server)
make -C 00-engine TARGET=nvidia-ga100 bin/qwen35 bin/asm-llm-gpu bin/multi-arch bin/asm-llm-server

# Qwen3.5 MoE engine (508 KiB static ELF) + SM80 SASS verification
make -C 00-engine/kernels/sm86/qwen35-moe ARCH=sm80 all verify

# Hardware smoke checks (single-GPU and multi-GPU)
make -C 00-engine/kernels/sm86/qwen35-moe ARCH=sm80 smoke_sm80
./00-engine/kernels/sm86/qwen35-moe/build-sm80/smoke_sm80 0
./00-engine/kernels/sm86/qwen35-moe/build-sm80/smoke_tp_sm80 0,1

# Single-GPU benchmark (GPU index in PCI BDF order)
./00-engine/kernels/sm86/qwen35-moe/build-sm80/qwen35 -m Qwen3.5-35B-A3B-Q4_K_M.gguf --gpu 0 --bench

# Multi-GPU TP2 / TP4 / TP8 (pin numactl to the local socket for TP2/TP4)
numactl --cpunodebind=0 --membind=0 ./00-engine/kernels/sm86/qwen35-moe/build-sm80/qwen35   -m Qwen3.5-35B-A3B-Q4_K_M.gguf --gpus 0,1 --ar-bf16 --bench

numactl --cpunodebind=1 --membind=1 ./00-engine/kernels/sm86/qwen35-moe/build-sm80/qwen35   -m Qwen3.5-35B-A3B-Q4_K_M.gguf --gpus 4,5,6,7 --ar-bf16 --bench

./00-engine/kernels/sm86/qwen35-moe/build-sm80/qwen35   -m Qwen3.5-35B-A3B-Q4_K_M.gguf --gpus 0,1,2,3,4,5,6,7 --ar-bf16 --bench
```

See [00-engine/PORTING_GA100.md](00-engine/PORTING_GA100.md) for the complete `QMDV02_04` register layout, NVRM ABI notes, and verification details.

---

## Upstream `llm.asm` Projects

| Phase | Target | Size | Stack | Headline Result |
|---|---|---:|---|---|
| [`00`](00-engine/) | [`00-engine/`](00-engine/) · **Zero-Linux Bare-Metal GPU Engine & UEFI OS** (`Qwen3.6-35B-A3B` / `Qwen3.5-35B-A3B`) | **528 KB** (`BOOTX64.EFI`) | Pure x86-64 NASM + SM86 SASS | `204–234 tok/s` bare-metal RTX 3090 (64K ctx), **`+44..46%` vs `llama.cpp` CUDA**, live `nvtop` HUD + Ring-0 `e1000` OpenAI API & Web Chat |
| [`01`](01-qwen3-inference/) | [`01-qwen3-inference/`](01-qwen3-inference/) · `Qwen3-0.6B` static ELF | **33.2 KB** (`33,248 B`) | Pure x86-64 NASM | `126.8 tok/s` (40T), `+18%..+36%` vs `llama.cpp` CPU, `64/64` PyTorch parity |
| [`02`](02-baremetal-os/) | [`02-baremetal-os/`](02-baremetal-os/) · Bootable Bare-Metal OS | **39.2 KB** (`39,188 B`) | Pure x86-64 NASM | `74–94 ms` boot, `134.9 tok/s` KVM (16 vCPU), Proxmox `0 GB` disk (`55.4 tok/s`) |
| [`03`](03-minigpt-train/) | [`03-minigpt-train/`](03-minigpt-train/) · Mini-GPT Trainer + TUI | **33.9 KB** (`33,872 B`) | Pure x86-64 NASM | `27,662 tok/s`, `1.0000000000` grad cosine vs PyTorch, `80x24` Braille UI |
| [`04`](04-ring1-kernel-surgeon/) | [`04-ring1-kernel-surgeon/`](04-ring1-kernel-surgeon/) · Ring `-1` SVM Hypervisor | **75.4 KB** (`75,424 B`) | NASM + zero-libc C | MiniCPM5-2B live kernel crash patcher, `97.54%` pass@1 (`119/122`), `0%` dangerous |
| [`05`](05-ebpf-jev/) | [`05-ebpf-jev/`](05-ebpf-jev/) · Linux `6.12` eBPF LSM | **21.3 KB** (`21,280 B`) | eBPF C + INT8 RNN | `5.65 µs` median hook, `0` floats, `500/500` `0-LSB` parity, atomic hot-swap |
| [`06`](06-zero-app-os/) | [`06-zero-app-os/`](06-zero-app-os/) · Zero-App Ephemeral OS | **113 KB** (`115,160 B`) | Pure x86-64 NASM | `0` apps, `0` C, `0 GB` disk, MiniCPM5-2B writes x86-64 games live + Ring-0 `#PF` PATCH in ~0.3s |

---

## Benchmarks

**`Qwen3-0.6B Q8_0` CPU Decode** - AMD EPYC 7642 (47C online, CPU-only `-ngl 0`, `.asmbin` v2 `613.66 MiB` vs GGUF `604.15 MiB`, `pp34 / tg64`, 3-run avg):

| Threads | `llm.asm` (`FAST_Q8=0`) | `llama.cpp` (`Q8_0`) | **`llm.asm` (`FAST_Q8=1`, 21.2 KB)** | **vs `llama.cpp`** | **Bare-Metal OS KVM** |
|---:|---:|---:|---:|---:|---:|
| **1** | 7.18 tok/s | 16.63 tok/s | **20.70 tok/s** | **1.24x (+24.5%)** | **23.67 tok/s** |
| **4** | 28.12 tok/s | 51.08 tok/s | **69.24 tok/s** | **1.36x (+35.6%)** | **78.89 tok/s** |
| **8** | 53.09 tok/s | 80.79 tok/s | **103.64 tok/s** | **1.28x (+28.3%)** | **118.08 tok/s** |
| **16** | 77.50 tok/s | 103.03 tok/s | **121.86 tok/s** | **1.18x (+18.3%)** | **134.94 tok/s** |
| **24** | 91.88 tok/s | 104.11 tok/s | **123.72 tok/s** | **1.19x (+18.8%)** | **132.90 tok/s** |
| **32** | 96.63 tok/s | 103.82 tok/s | **122.51 tok/s** | **1.18x (+18.0%)** | **133.75 tok/s** |
| **40** | 98.50 tok/s | 105.08 tok/s | **125.86 tok/s** *(peak 126.81)* | **1.20x (+19.8%)** | - |

<sub>`FAST_Q8=1` uses an INT8xINT8 AVX2+F16C kernel (`vpmaddubsw`/`vpmaddwd`, `.asmbin` v2 FP16 block scales via `vcvtph2ps`), contiguous head-major KV-cache, and parallel GQA; Bare-Metal OS gains another ~10% from 2 MiB huge-page identity mapping (bit-exact across all thread counts).</sub>

<sub>Prompt prefill runs in batches of 32 tokens (each weight row streamed once per batch, logits bit-identical to token-by-token prefill): 667-token prompt on a Ryzen 9 7900, 60.8 -> 163.7 tok/s at 2 threads (2.7x) and 52.2 -> 372.0 tok/s at 8 threads (7.1x) vs `--no-batch`; decode, measured above, is unchanged.</sub>

---

## Proof

<table>
<tr>
<td align="center" width="50%">
<img src="assets/baremetal-vga.png" alt="Bare-Metal Qwen3-0.6B OS VGA Console" width="480" />
<br />
<sub><b>Phase 2:</b> QEMU KVM · AMD EPYC 7642 (16 vCPUs)</sub>
</td>
<td align="center" width="50%">
<img src="assets/proxmox-vm250-vga.png" alt="Proxmox VE VM 0 GB Disk Intel Xeon VGA Console" width="480" />
<br />
<sub><b>Phase 2:</b> Proxmox VE · Intel Xeon E5-2670 v3 (0 GB Disk)</sub>
</td>
</tr>
</table>

<details>
<summary><b>Phase 3: Live 80x24 UTF-8 Braille TUI (<code>build/asm-gpt-train</code>, pure assembly)</b></summary>

```text
╭──────────────────────────────────────────────────────────────────────────────╮
│ asm-gpt-train │ 100% Pure x86-64 Assembly (Zero libc, AVX2+FMA)              │
│ L=6 D=192 H=6 FF=512 V=65 │ params=2681664 │ B=16 T=128 │ threads=20         │
├──────────────────────────────────────────────────────────────────────────────┤
│ Loss Curve (0..400)    ⣿⣿⣿ train   ◆ val    best_val=1.8399                  │
│ 4.34 ┤◆   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·  │
│      │⡇                                                                      │
│ 3.61 ┤⢱   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·  │
│      │ ⢱                                                                     │
│ 2.87 ┤· ⠣⣀·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·  │
│      │    ⠑⠢⠤⣀◆                                                              │
│ 2.14 ┤·   ·   ·⠉⠉⠑⠒⠒⠢⠤⠤◆⠤⣀⣀⣀⡀⣀⣀◆  ·   · ◆ ·   ·   ·   ·   ·   ·   ·   ·   ·  │
│      │                      ⠈  ⠉⠉⠉⠊⠉⠊⠒⠊⠒⠊⠒⠔⠒⠢⠤⠤⠔⠢◆⠤⠤⠤⢄⣀⣀⢄◆⣀⣀⣀⣀⡀⣀⣀⢀◆⡀ ⡀⢀   ⣀◆ │
│ 1.40 ┤·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ⠈  ⠁⠁⠈⠉⠈⠁⠉⠉⠉·⠈ │
│      └step 0 ───────────────────────── 200 ────────────────────────── 400    │
├──────────────────────────────────────────────────────────────────────────────┤
│ Step 400/400 [████████████████████████████] 100% │ elapsed 35.2s             │
│ loss=1.6604  val=1.8399  best=1.8399  gnorm=0.53  lr=0.000200  25470 tok/s   │
├─ Live Sample (step 400) ─────────────────────────────────────────────────────┤
│ ROMEO:                                                                       │
│ Nay, to lond, in if as my kears, some with death.                            │
│                                                                              │
│ DUKE VINCENTIO:                                                              │
╰──────────────────────────────────────────────────────────────────────────────╯
```

</details>

---

## Quick Start

```bash
git clone https://github.com/alesha-pro/llm.asm.git && cd llm.asm
make all   # Builds Phase 1 (asm-llm, test_math), Phase 2 (asm-llm-os.elf), Phase 3 (asm-gpt-train)
```

- **00 · Bare-Metal GPU Engine & UEFI OS (`528 KB`, Pure NASM + SM86 SASS):** `make -C 00-engine engine` (zero-libc Linux binaries) or `make -C 00-engine/baremetal qwen35-efi` (Zero-Linux UEFI ISO for RTX 3090, `Qwen3.6-35B-A3B` / `Qwen3.5-35B-A3B` + `e1000` OpenAI API & Web Chat) → [00-engine/README.md](00-engine/README.md)
- **01 · Qwen3 Inference (`33.2 KB`):** `python3 scripts/export_weights.py --model-dir models/qwen3-0.6b-bf16 --out models/qwen3-0.6b-q8_0.asmbin --scale-dtype fp16 && ./build/asm-llm -m models/qwen3-0.6b-q8_0.asmbin --chat -t 16` → [01-qwen3-inference/README.md](01-qwen3-inference/README.md)
- **02 · Bare-Metal OS (`39.2 KB`):** `make os-run MODEL=models/qwen3-0.6b-q8_0.asmbin SMP=16` *(or `make os-iso` for BIOS+UEFI ISO; Qwen3.5-2B runs on a separate kernel, `make os-qwen35`)* → [02-baremetal-os/README.md](02-baremetal-os/README.md)
  - **USB boot:** there is no prebuilt ISO to download - build it with `make os-iso MODEL=models/qwen3-0.6b-q8_0.asmbin` (needs the `grub-pc-bin`, `grub-efi-amd64-bin`, `mtools`, `xorriso` packages from the 02 README). It produces a hybrid BIOS+UEFI ISO at `build/asm-llm-os.iso` (~661 MiB); write that file to a USB stick (e.g. `dd`, Rufus, or balenaEtcher) and boot the machine from USB. Full steps: `02-baremetal-os/README.md`, Option B.
- **03 · Mini-GPT Trainer (`33.9 KB`):** `./build/asm-gpt-train --data data/tinyshakespeare.txt --steps 400 --seq 128 -t 16 --save checkpoints/shakespeare.ckpt` → [03-minigpt-train/README.md](03-minigpt-train/README.md)
- **04 · Ring `-1` Kernel Surgeon (`75.4 KB`):** `cd 04-ring1-kernel-surgeon && make hv && python3 verifier/kvm_verifier.py --selftest` → [04-ring1-kernel-surgeon/README.md](04-ring1-kernel-surgeon/README.md)
- **05 · Linux `6.12` eBPF LSM (`21.3 KB`):** `cd 05-ebpf-jev && bash testbed/build.sh && testbed/run_vm.sh verify` → [05-ebpf-jev/README.md](05-ebpf-jev/README.md)
- **06 · Zero-App Ephemeral OS (`113 KB`, Pure NASM):** `cd 06-zero-app-os && make && make iso` *(weights + ready-to-boot ISO on [Hugging Face](https://huggingface.co/alesha-pro/I-Deleted-Linux-ZeroApp-2B))* → [06-zero-app-os/README.md](06-zero-app-os/README.md)

<details>
<summary><b>System Requirements, Repository Layout &amp; Verification Summary</b></summary>

- **Requirements:** x86-64 CPU with **AVX2 + FMA + F16C** (Phases 1–2 also build for AVX + SSE4.1 only with `AVX1=1`, Sandy / Ivy Bridge: [details](01-qwen3-inference/README.md#avx1-build-for-sandy-bridge--ivy-bridge-avx11); `make BUILD=build-sse2 SSE2=1 os` builds the bare-metal OS for any x86-64 CPU, SSE2 only, checked by `scripts/check_isa.py --profile sse2`), `nasm`, and GNU `binutils` (`ld`, `objcopy`). Phase 2 ISOs use `grub-mkrescue` (`grub-pc-bin`, `grub-efi-amd64-bin`, `mtools`, `xorriso`) and `qemu-system-x86_64` (KVM). Phase 4 requires AMD SVM + NPT (`nested=1`) and kernel headers; Phase 5 targets Linux `6.12` (`CONFIG_BPF_LSM=y`). Python (`numpy`, optional `torch`/`transformers`) is only used for offline weight export and reference harnesses.
- **Repository Map:** [`00-engine/`](00-engine/) (Zero-Linux Bare-Metal GPU Engine, SM86 SASS kernels, UEFI OS, `e1000` TCP/HTTP/SSE stack, HAL & porting guide), [`shared/`](shared/) (3,857-line shared NASM core reused across Phases 1–3), [`01-qwen3-inference/`](01-qwen3-inference/), [`02-baremetal-os/`](02-baremetal-os/), [`03-minigpt-train/`](03-minigpt-train/), [`04-ring1-kernel-surgeon/`](04-ring1-kernel-surgeon/), [`05-ebpf-jev/`](05-ebpf-jev/), [`06-zero-app-os/`](06-zero-app-os/), [`scripts/`](scripts/), [`assets/`](assets/), [`Makefile`](Makefile).
- **Verification Highlights:**
  - **Phase 1:** `FAST_Q8=1` matches PyTorch FP32 `Qwen3-0.6B` (`cosine = 0.9996517`, `64/64` exact greedy tokens; `FAST_Q8=0` hits `1.000000000` vs Python Q8_0), deterministic across `1T..40T`.
  - **Phase 2:** 100% token-exact & byte-identical to Phase 1 across `1..32` KVM vCPUs (`134.9 tok/s` at 16 vCPUs) and real Proxmox VE (`55.4 tok/s`, `0 GB` disk).
  - **Phase 3:** `1.0000000000` min cosine (`3.35e-8` worst max diff) across all 21 gradient tensors vs PyTorch CPU; 10-step AdamW `max_loss_diff = 4.77e-7`; `val_loss 4.19 -> 1.51` in 4 min.
  - **Phase 4:** MiniCPM5-2B GRPO achieves `97.54%` pass@1 (`119/122` unseen scenarios vs `16.39%` base, `0%` dangerous continues) and live Ring `-1` `#PF`/`#DE`/`#UD` patching over 24 LAPIC cores.
  - **Phase 5:** Passed Linux `6.12.118` eBPF verifier (`74` / `5,775` / `6,035` / `21,457` insns / 1M limit, `0` floats, `0` tail calls), `500/500` `0-LSB` parity, `0` false denies / 1,000 across 3,840 unseen workflows (`75%` strict-gate recall, `0.947` evasion F1), and live atomic hot-swap.
  - **Phase 6:** `115,160 B` (`113 KB`) 100% pure handwritten NASM (`19,138` lines, `0` C, `0` `gcc`), beats `GCC -O3` by `+11.6%` prefill (`277.6` vs `248.7 tok/s`) and `+9.6%` decode (`37.6` vs `34.3 tok/s`) with byte-exact parity, `142.8x` bare-metal Prefix KV-Cache (`13.3s -> 93 ms`), `90.0%` `v2.1` surgical `PATCH@1`, and live 0-shot Flappy Bird / Tetris / Arkanoid on a diskless 2014 Xeon Proxmox VM.

</details>

---

## Ecosystem

**Built on `llm.asm`:**
- [`ringzero`](https://github.com/tcsenpai/ringzero) - Rust `no_std` Limine OS running the `llm.asm` engine in ring 0.
- [`jpr5/llm.asm`](https://github.com/jpr5/llm.asm) - AArch64 Linux port of Phase 01 in pure A64 assembly (AWS Graviton, Apple silicon), byte-identical to the x86 engine in its exact mode, plus an HTTP front end and amd64/arm64 container images.
- [`sapotero/llm.asm-macos`](https://github.com/sapotero/llm.asm-macos) - native macOS (Apple silicon) port of Phase 01 in AArch64 assembly.
- [`sidx04/llm.asm` (`riscv` branch)](https://github.com/sidx04/llm.asm/tree/riscv) - RISC-V (RV64GC, LP64D) Linux port of Phase 01 in pure riscv64 assembly, built on the AArch64 port above.
- [`pochi111222/llm.asm-extended`](https://github.com/pochi111222/llm.asm-extended) - UEFI-native bare-metal OS based on `llm.asm`, with 64-bit memory management above 4 GiB and 1-4 core inference.

Building an external port, language binding, or downstream OS on `llm.asm`? Host it in your own repository and open an issue or PR with a link so we can list it here.

## Contributing

We keep `main` strictly focused on zero-bloat x86-64 assembly, bare-metal OSes, hypervisors, and in-kernel ML with hard numerical verification. Read [`CONTRIBUTING.md`](CONTRIBUTING.md) before opening a PR.

**License:** [MIT](LICENSE)

---

## Star History

[![Star History Chart](https://api.star-history.com/svg?repos=alesha-pro/llm.asm&type=Date)](https://star-history.com/#alesha-pro/llm.asm&Date)
