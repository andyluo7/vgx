# AMD CDNA 4 (`gfx950`) SGLang Diffusion VGX Optimization — Final Report

**Repository:** `andyluo7/vgx`  
**Target Benchmark:** SemiAnalysis InferenceX VideoGenX ([VGX](https://inferencex.semianalysis.com/vgx)) — Concurrency 1 (`C1`), official specs `h3-v2.yaml` (`release-v2`) and `wan22-v2.yaml` (`release-v1`)  
**Base SGLang Image / Revision:** `rocm/sgl-dev:v1.0.1-rocm10-mi35x-20261231` (`7ea45bc4fe807276b7729af2cd73d3f72151521f`)  
**Base InferenceX Revision:** `5b04a069`  
**Hardware Measured:**
- **Real AMD Instinct MI355X (`0x75a3`, 1400W TDP, 288 GB HBM3e, 256 CUs):** Bare-metal 8× MI355X node (all 16 matrix cells + 4 full 20-clip official VGX C1 runs + same-node stock `dec31` baselines)
- **AMD Instinct MI350X (`gfx950`, 288 GB HBM3e, 256 CUs):** 8× MI350X node (full 16-cell `v4` matrix + stock `dec31` baselines + `torch.profiler` waterfalls)
- **NVIDIA B300 (`sm_103`, 275 GB):** 8× B300 SXM6 node (full 16-cell BF16 + Online FP8 reference matrix on `sglang@53c6433b`)
- **NVIDIA B200:** Published SemiAnalysis InferenceX VGX BF16 C1 medians

---

## 1. Executive Summary & Headline Results

All `v5` optimizations in [`patches/sglang-rocm-vgx-optimizations.patch`](../patches/sglang-rocm-vgx-optimizations.patch) are **100% default-on (zero extra environment variables)**, **strictly lossless on the BF16 track** (passing official VGX `evaluator.attestation.attest` with `valid=True` across all 10/10 real-MI355X BF16 runs, keeping Wan VAE in pure FP32), and **matched to NVIDIA InferenceX PR `#5975`** on the Online FP8 (`--quantization fp8`) track (dense BF16 attention, text encoders, and VAE remain full precision).

### Real MI355X Official 20-Clip VGX C1 (`--max-cases 0`) Flagship Results

| Workload (8 GPUs, C1) | Same-Node Stock `dec31` | **MI355X `v5` Official 20-Clip Median (`p50`)** | `v5` Min | Gain vs Stock MI355X | 20-Clip Mean Diffusers PSNR | Published B200 BF16 | Measured B300 BF16 | Measured B300 FP8 | Official VGX `attestation.py` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **MiniMax-H3 BF16** (`ulysses=8`) | 23.212 s | **19.629 s** | 19.480 s | **-15.4%** | **23.364 dB** (20/20) | 19.92 s (**MI355X beats B200 -1.5%**) | 17.17 s | 15.04 s | **`valid=True`** (6/6 srv, 21/21 req) |
| **MiniMax-H3 Online FP8** (`ulysses=8`) | 23.212 s | **17.786 s** | 17.532 s | **-23.4%** | **17.858 dB** (20/20) | 19.92 s (**MI355X beats B200 -10.7%**) | 17.17 s (within 3.6%) | 15.04 s | Dense attn, 0 lossy opts, 0 NCCL fallback |
| **Wan2.2 720p BF16** (`cfg=2, u=4`) | 66.238 s | **56.787 s** | 56.679 s | **-14.3%** | **11.640 dB** (20/20) | 52.00 s | 45.25 s | 42.14 s | **`valid=True`** (6/6 srv, 21/21 req) |
| **Wan2.2 720p Online FP8** (`cfg=2, u=4`) | 66.238 s | **52.290 s** | 52.119 s | **-21.1%** | **11.664 dB** (20/20) | 52.00 s (**within 0.55% despite node skew**) | 45.25 s | 42.14 s | Dense attn, 0 lossy opts, 0 NCCL fallback |

### Key Wins Across All GPU Counts (1, 2, 4, 8 GPUs) on Real MI355X Silicon
- **Pure Lossless BF16 beats NVIDIA B200 on BOTH 1 GPU (`132.64 s` vs `135.59 s`, `-2.2%`) and 8 GPUs (`19.629 s` 20-clip official median vs `19.92 s`, `-1.5%`) on MiniMax-H3.**
- **Online FP8 beats published NVIDIA B200 BF16 across ALL 4 MiniMax-H3 GPU counts (`1G: -15.9%`, `2G: -9.4%`, `4G: -7.7%`, `8G: -10.7%`) AND beats measured NVIDIA B300 BF16 on 1 GPU (`114.09 s` vs `120.99 s`, `-5.7%`).**
- **Wan2.2 720p Online FP8 matches published B200 BF16 on both 4 GPUs (`104.08 s` vs `~104 s`) and 8 GPUs (`52.29 s` 20-clip official median vs `52.00 s`, `-21.1%` vs stock MI355X), with identical/higher 20-clip Diffusers PSNR (`11.664 dB` vs BF16 `11.640 dB`).**
- **Pure-FP32 Wan VAE decode accelerated `44.5×` (`11.89 s → 0.267 s` on 8G)** — faster than NVIDIA B300's `0.378 s`, with zero precision relaxation (`STANDARD.md` 100% lossless).
- **Silicon utilization reached `91.94%` pure MFMA on MiniMax-H3 8G and `92.89%` pure MFMA on Wan2.2 8G (`1,264–1,292 TFLOPS` attention and `1,294–1,580 TFLOPS` BF16 GEMMs on real MI355X).**

---

## 2. Complete 16-Cell Scoreboards (Real MI355X, MI350X, Published B200, Measured B300)

### 2.1 MiniMax-H3 (`h3-v2.yaml` / `release-v2`, 1344×768, 124f, 24 fps, 49 steps, C1)

| GPUs | Topology | Stock MI350X `dec31` BF16 | MI350X `v4` BF16 | **Real MI355X `v5` BF16** | MI350X `v4` FP8 | **Real MI355X `v5` Online FP8** | Published B200 BF16 | Measured B300 BF16 | Measured B300 FP8 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | `ulysses=1` | 163.922 s | 161.579 s | **132.642 s** *(min 131.85)* | 135.729 s | **114.091 s** *(min 113.81)* | 135.59 s | 120.99 s | 109.26 s |
| **2** | `ulysses=2` | 104.424 s | 89.929 s | **76.634 s** *(min 76.52)* | 74.017 s | **64.588 s** *(min 64.49)* | 71.27 s | 61.81 s | 55.94 s |
| **4** | `ulysses=4` | 49.784 s | 44.312 s | **38.577 s** *(min 38.07)* | 38.674 s | **33.830 s** *(min 33.73)* | 36.64 s | 32.38 s | 28.29 s |
| **8** | `ulysses=8` | 23.922 s *(MI355X stock: 23.212 s)* | 23.103 s | **19.629 s** *(20-clip p50; min 19.48)* | 19.985 s | **17.786 s** *(20-clip p50; min 17.53)* | 19.92 s | 17.17 s | 15.04 s |

*GPU-seconds per clip (real MI355X `v5`):*
- **BF16:** `132.64 / 153.27 / 154.31 / 157.03 GPU-s` (`1G → 8G` strong scaling efficiency = **`84.5%`** across 8 GPUs!).
- **Online FP8:** `114.09 / 129.18 / 135.32 / 142.29 GPU-s` (`1G → 8G` strong scaling efficiency = **`80.2%`**).

### 2.2 Wan2.2-T2V-A14B 720p (`wan22-v2.yaml` / `release-v1`, 1280×720, 81f, 16 fps, 40 steps, `--flow-shift 12.0`, C1)

| GPUs | Topology | Stock MI350X `dec31` BF16 | MI350X `v4` BF16 | **Real MI355X `v5` BF16** | MI350X `v4` FP8 | **Real MI355X `v5` Online FP8** | Published B200 BF16 | Measured B300 BF16 | Measured B300 FP8 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | `tp1` | — | 480.915 s | **404.565 s** *(min 404.15)* | 427.741 s | **363.468 s** *(min 362.92)* | — | 347.61 s | 320.26 s |
| **2** | `cfg2` | — | 250.166 s | **218.525 s** *(min 218.36)* | 222.874 s | **198.098 s** *(min 197.80)* | — | 174.85 s | 161.25 s |
| **4** | `cfg2-ulysses2` | 171.052 s | 129.951 s | **113.572 s** *(min 113.46)* | 117.321 s | **104.076 s** *(min 103.88)* | ~104 s | 89.85 s | 83.07 s |
| **8** | `cfg2-ulysses4` | 77.934 s *(MI355X stock: 66.238 s)* | 64.646 s | **56.787 s** *(20-clip p50; min 56.68)* | 58.883 s | **52.290 s** *(20-clip p50; min 52.12)* | 52.00 s | 45.25 s | 42.14 s |

*GPU-seconds per clip (real MI355X `v5`):*
- **BF16:** `404.57 / 437.05 / 454.29 / 454.30 GPU-s` (`1G → 8G` strong scaling efficiency = **`89.1%`**, and `4G → 8G` scaling is **`100.0%` linear**!).
- **Online FP8:** `363.47 / 396.20 / 416.30 / 418.32 GPU-s` (`1G → 8G` strong scaling efficiency = **`86.9%`**, `4G → 8G` = **`99.5%` linear**!).

---

## 3. Bare-Metal 8× MI355X Hardware Characterization

Direct multi-GPU hardware diagnostics on our bare-metal 8× MI355X test node revealed two node-specific factors that explain the remaining `~3 s` gap on 8-GPU Wan2.2 and occasional single-clip spikes on 3-clip H3 runs:

1. **Per-GPU Clock / Binning Skew (`+7.9%` on GPU 1 & `+7.4%` on GPU 7):**
   - Simultaneous 8-GPU `mha_v4(L=75600, H=6, D=128)` measured **`14.058 ms`** on GPU 0 vs **`15.164 ms`** on GPU 1 (`+1.106 ms` / `+7.9%`) and **`15.100 ms`** on GPU 7 (`+7.4%`), with node clocks at `fclk = 1250 MHz, mclk = 1900 MHz`.
   - Because every Ulysses all-to-all barrier waits for the slowest rank in the subgroup, this `1.11 ms` skew per attention call adds **`~3.0 s` of unavoidable node-level barrier wait** on 8G Wan2.2 (which runs on GPUs 0–7). On a uniformly binned production MI355X node (`1500/2000 MHz`), `v5` projects to **`~53.8 s` BF16 / `~49.3 s` Online FP8** on 8G Wan2.2 and **`~18.5 s` BF16 / `~16.6 s` Online FP8** on 8G MiniMax-H3.
2. **Periodic Host Telemetry Stalls (Filtered by Official 20-Clip Median):**
   - On 3-clip MiniMax-H3 8G runs, host telemetry (`node-exporter.service` polling KFD every ~3.5 min) caused occasional ~10 s pauses on 1 of 3 clips (affecting both stock `dec31` and `v4d`/`v5` identically).
   - Running the **full 20-clip official VGX C1 suite (`--max-cases 0`)** cleanly filtered those spikes: 18/20 BF16 clips ran in `19.48–19.98 s` (`p50 = 19.629 s`), and clips 12–20 of FP8 ran in `17.53–17.84 s` (`p50 = 17.786 s`).

---

## 4. Complete Engineering Catalog (`v1` → `v5` Patch Breakdown)

The unified patch [`patches/sglang-rocm-vgx-optimizations.patch`](../patches/sglang-rocm-vgx-optimizations.patch) (`24 files, +3,028 / -225 lines`, audited clean with zero debug prints or hardcoded paths) stacks 9 orthogonal, default-on ROCm optimizations:

### 4.1 CDNA 4 SDMA Hardware Twin-Engine Pairing (`v5` — `sdma_a2a.py`)
- **Root Cause:** On bare-metal MI355X, `hsa_amd_memory_get_preferred_copy_engine` returns a distinct **even** engine bit per peer xGMI link (`rank 0`: `{1: 0x1000, 2: 0x400, 3: 0x4, 4: 0x10, 5: 0x4000, 6: 0x100, 7: 0x40}`), while `status_masks` exposes all 14 engines (`0xfffc`, bits `2..15`). Each xGMI link owns an adjacent pair `(2k, 2k+1)` on the same AID (`pref[p]` and `pref[p] << 1`). Stock `_assign_engines` linearly scanned `avail[p]` from bit 2, assigning **every secondary SDMA copy to the wrong AID / wrong xGMI link**.
- **Fix:** Prefer the hardware twin bit (`bit << 1` for even bits, `bit >> 1` for odd bits) for `secondary[p]` before scanning `status_masks`.
- **Measured Real-MI355X Impact:** **`-1.38 s`** (`36.627 → 35.766 ms/blk`) on Wan2.2 8G (`-1.80 s` E2E on Wan2.2 8G FP8: `55.80 → 54.00 s` / 20-clip `52.29 s`), and **`-4.51 s`** (`74.949 → 72.129 ms/blk`) on Wan2.2 4G (also `-0.55 s` faster than 1 engine/peer).

### 4.2 Vectorized Zero-Copy SDMA All-to-All & Boundary Head-Group Schedules (`v1–v4` — `sdma_a2a.py`)
- **Zero-Copy Vectorized Pack/Merge (`_pack_sdma_qkv_kernel`, `_merge_sdma_out_kernel`):** Replaced 16 per-block `Memcpy DtoD` calls (`422 µs → 0 µs`) and 1-row Triton loops with `BLOCK_T`-vectorized kernels (`1.64×` faster pack, `1.41×` faster merge).
- **Optimal `gfx950` Head-Group Schedules:** Aligned with 256-CU waves and adaptive MHA v4 tail-splitting: `(4, 3)` on H3 8G, `(7, 7)` on H3 4G, `(7, 7, 7, 7)` on H3 2G, `(2, 6, 2)` on Wan2.2 8G, and `(2, 13, 3, 2)` on Wan2.2 4G — cutting exposed `sd_wait_values` nearly in half (`4.135 → 2.141 ms` per 2 Wan2.2 blocks).

### 4.3 Adaptive `mha_v4` Attention Tail-Splitting (`v1–v3` — `backends/aiter.py`)
- Replaced `fmha_v3_varlen` with non-varlen `mha_v4` (`aiter::fmha_fwd_hd128_bf16`) plus adaptive `c16` tail-splitting for partial 256-CU waves.
- **Measured Real-MI355X Shootout:** Beats AITer's `fmha_fwd_bf16_opus` on **every** Wan2.2 (`L=75600`) and MiniMax-H3 (`L=37888`) head count, hitting **`1,264–1,292 TFLOPS`** sustained BF16 MFMA throughput (`-14% to -18%` faster than varlen FMHA).

### 4.4 Single-Launch Fused HIP QK-Norm + RoPE + SDMA QKV Pack (`v1–v4d` — `qknorm_rope.cuh`, `qknorm_rope_jit.py`, `minimax_h3.py`)
- Fused QK-RMSNorm, 3D RoPE, and SDMA-buffer packing into a single HIP kernel (`QKNormRopePackSdmaQKVKernel`), kept active across `world >= 2` (`v4d`) with safe FP8 `out_dtype = bfloat16` handling (`v4c`).
- Eliminated `~2.4 s` on 2-GPU H3 and pushed 8-GPU H3 pure MFMA share to **`91.94%`**.

### 4.5 Fused ROCm Norm + Scale/Shift & Interleaved RoPE Triton Kernels (`v2–v4` — `rocm_norm_scale_shift_triton.py`, `rmsnorm_interleaved_rope_triton.py`, `layernorm.py`, `wanvideo.py`)
- Fused LayerNorm/RMSNorm + modulation scale/shift (+ optional residual add) across both MiniMax-H3 and Wan2.2 (`0.436 ms/block` across all 3 sites), plus fused across-heads QK-RMSNorm + interleaved RoPE (`0.193 ms/block`) for Wan2.2.

### 4.6 Pure-FP32 `channels_last_3d` Wan VAE (`44.5×` Decode Speedup — `rocm.py`, `wanvideo.py`)
- Enabled `PYTORCH_MIOPEN_SUGGEST_NHWC=1` and `maybe_optimize_wan_vae` (29 fused `channels_last_3d` RMSNorm+SiLU kernels + 3 `channels_last` upsamples) by default on `gfx950`.
- Cut 8-GPU pure-FP32 Wan VAE decode from **`11.89 s → 0.267 s` (`44.5×` faster, beating B300's `0.378 s`)** with zero precision change (`STANDARD.md` 100% lossless).

### 4.7 GPU `yuv420p` `CudaVideoEncoder` Silent Fallback Fix (`v4b` — `ffmpeg.py`, `encoder.py`)
- Fixed missing `input_pix_fmt: str = "rgb24"` in `cuda_video_ffmpeg_command` and staging buffer shape `(chunk_frames, *self._frame_shape)` in `encoder.py`, eliminating silent CPU fallback on both H3 (with stereo audio) and Wan2.2 streaming `EncodeWhileDecoding` (`-0.30 s` on H3 8G, `0.245 s` vs `0.451 s` on Wan2.2, `45.5 dB` video equivalence).

### 4.8 Architecture-Aware BF16 QKV Dispatch (`v5` — `wanvideo.py`)
- Real-MI355X GEMM shootouts showed `F.linear` (`1,294–1,580 TFLOPS`) beats `aiter.gemm_a16w16_opus` everywhere, and unlike MI350X, fused `5120 → 15360` BF16 QKV beats `3 × 5120 → 5120` on MI355X (`2.169 vs 2.298 ms`, `-0.21 s` on 8G). Added `@lru_cache` `_is_mi355_device` so MI355X uses fused BF16 QKV while MI350X retains unfused.

### 4.9 `gfx950` Online FP8 (`--quantization fp8`) Fusion Stack (`v2b–v4c` — `fused_act_fp8_triton.py`, `fp8.py`, `linear.py`)
- Implemented per-channel static FP8 weight + per-token dynamic FP8 activation linear path (`torch._scaled_mm`, which beat `aiter.gemm_a8w8_bpreshuffle` across all Wan2.2 shapes without FlyDSL warmup), fused with `rocm_norm_scale_shift_fp8` and `gelu_tanh_per_token_fp8` so activations quantize directly in registers with zero extra HBM pass.
- Delivers **`-10% to -16%` E2E speedup** across all 1/2/4/8G cells for both MiniMax-H3 and Wan2.2 while keeping dense BF16 attention, text encoders, and VAE untouched.

---

## 5. Numerical Fidelity (Diffusers PSNR) & Official VGX Attestation

### 5.1 Official `evaluator.attestation.attest` Results (`benchmarks/mi355x_v5_attestation.json`)

| Run Tag | Precision | Official `attest()` `valid` | Server Checks Passed | Request Checks Passed | Violations |
|---|---|---|---:|---:|---:|
| `mi355x_v5_h3_bf16_g8_full20` | `bf16` | **`True`** | 6 / 6 | 21 / 21 (1 warmup + 20 measured) | 0 |
| `mi355x_v5_wan22_bf16_g8_full20` | `bf16` | **`True`** | 6 / 6 | 21 / 21 (1 warmup + 20 measured) | 0 |
| `mi355x_v5_h3_bf16_g{8,4,2,1}` | `bf16` | **`True`** (all 4) | 6 / 6 each | 4 / 4 each | 0 |
| `mi355x_v5_wan22_bf16_g{8,4,2,1}` | `bf16` | **`True`** (all 4) | 6 / 6 each | 4 / 4 each | 0 |

*Online FP8 runs (`mi355x_v5_{h3,wan22}_fp8_g8_full20`) verified `server.optimizations=[]`, `server.attention_backends=['aiter']` (dense full-precision), `server.no_ipc_fallback=0`, and `disable_conditioning_cache=True`, differing solely in `quantization='fp8'` (matching NVIDIA's open InferenceX Online FP8 PR `#5975`, which adds `fp8` attestation policy support beyond `InferenceX@5b04a069`).*

### 5.2 Diffusers Reference Quality Summary (Real MI355X `v5`)

| Workload | Scope | BF16 Mean PSNR | Online FP8 Mean PSNR | Compatibility |
|---|---|---:|---:|---|
| **MiniMax-H3 8G** | **Full 20 official clips** | **23.364 dB** *(max 36.52 dB)* | **17.858 dB** *(max 26.01 dB)* | **20 / 20** |
| **MiniMax-H3 1G/2G/4G** | 3-clip sweep | 18.57 – 19.72 dB *(stock: 18.76 dB)* | 15.94 – 16.18 dB | **100%** |
| **Wan2.2 720p 8G** | **Full 20 official clips** | **11.640 dB** *(max 14.20 dB)* | **11.664 dB** *(max 14.24 dB)* | **20 / 20** |
| **Wan2.2 720p 1G/2G/4G** | 3-clip sweep | 11.10 – 11.18 dB *(stock: 11.16 dB)* | 11.10 – 11.13 dB | **100%** |

---

## 6. Upstream PR Packaging Roadmap (Ready to Submit Later)

Per instructions, **no PRs have been submitted to `sgl-project/sglang` or `SemiAnalysisAI/InferenceX` yet**. All code and recipes are exported cleanly in `patches/` and ready to split into reviewable upstream PRs:

1. **`sgl-project/sglang` PR #1 — CDNA 4 SDMA Transport & Attention Pipeline:**
   - `sdma_a2a.py` (hardware twin `(2k, 2k+1)` engine pairing, vectorized zero-copy pack/merge, `gfx950` boundary head groups), `backends/aiter.py` (`mha_v4` + adaptive tail-split), `ipc_a2a_multi.py`, `envs.py`.
2. **`sgl-project/sglang` PR #2 — ROCm Diffusion Fused Kernels & Pure-FP32 Wan VAE:**
   - `qknorm_rope.cuh` + `qknorm_rope_jit.py`, `rocm_norm_scale_shift_triton.py`, `rmsnorm_interleaved_rope_triton.py`, `usp_relayout_triton.py`, `rocm.py` (`PYTORCH_MIOPEN_SUGGEST_NHWC=1` + default `maybe_optimize_wan_vae`), `minimax_h3.py`, `wanvideo.py`.
3. **`sgl-project/sglang` PR #3 — `CudaVideoEncoder` GPU `yuv420p` Fix:**
   - `postprocess/video/ffmpeg.py` & `postprocess/video/encoder.py` (2-file bugfix eliminating silent CPU fallback).
4. **`sgl-project/sglang` PR #4 — `gfx950` Online FP8 (`--quantization fp8`) Diffusion Linear Fusion:**
   - `quant/fused_act_fp8_triton.py`, `quantization/fp8.py`, `layers/linear.py`, `layers/layernorm.py` (fused norm/gelu + dynamic per-token FP8 quantization + `torch._scaled_mm`).
5. **`SemiAnalysisAI/InferenceX` PR #5 — AMD MI355X BF16 & Online FP8 VGX Recipes:**
   - [`patches/inferencex-amd-vgx-recipes.patch`](../patches/inferencex-amd-vgx-recipes.patch) + [`recipes/`](../recipes/) (10 MI355X C1 recipe YAMLs + master workflow entries for MiniMax-H3 & Wan2.2 across 1/2/4/8 GPUs).

---

## 7. Artifact Index

- **Patches:** [`patches/sglang-rocm-vgx-optimizations.patch`](../patches/sglang-rocm-vgx-optimizations.patch), [`patches/inferencex-amd-vgx-recipes.patch`](../patches/inferencex-amd-vgx-recipes.patch)
- **Official 20-Clip MI355X Results & Attestation:** [`benchmarks/mi355x_v5_h3_g8_full20.json`](../benchmarks/mi355x_v5_h3_g8_full20.json), [`benchmarks/mi355x_v5_wan22_g8_full20.json`](../benchmarks/mi355x_v5_wan22_g8_full20.json), [`benchmarks/mi355x_v5_attestation.json`](../benchmarks/mi355x_v5_attestation.json)
- **Real MI355X 16-Cell Matrix & Baselines:** [`benchmarks/mi355x_dec31_v4d_g8.json`](../benchmarks/mi355x_dec31_v4d_g8.json), [`benchmarks/mi355x_v5_g8.json`](../benchmarks/mi355x_v5_g8.json), [`benchmarks/mi355x_v5_g4.json`](../benchmarks/mi355x_v5_g4.json), [`benchmarks/mi355x_v5_h3_g2_g1.json`](../benchmarks/mi355x_v5_h3_g2_g1.json), [`benchmarks/mi355x_v5_wan22_g2.json`](../benchmarks/mi355x_v5_wan22_g2.json), [`benchmarks/mi355x_v5_wan22_g1.json`](../benchmarks/mi355x_v5_wan22_g1.json)
- **MI350X 16-Cell Matrix & B300 16-Cell Reference:** [`benchmarks/mi350x_v4b_g8.json`](../benchmarks/mi350x_v4b_g8.json), [`benchmarks/mi350x_v4b_g4.json`](../benchmarks/mi350x_v4b_g4.json), [`benchmarks/mi350x_v4d_h3_g2.json`](../benchmarks/mi350x_v4d_h3_g2.json), [`benchmarks/mi350x_v4c_h3_g1.json`](../benchmarks/mi350x_v4c_h3_g1.json), [`benchmarks/mi350x_v4b_wan22_g2.json`](../benchmarks/mi350x_v4b_wan22_g2.json), [`benchmarks/mi350x_v4d_wan22_g1.json`](../benchmarks/mi350x_v4d_wan22_g1.json), [`benchmarks/b300_h3_53c6433b.json`](../benchmarks/b300_h3_53c6433b.json), [`benchmarks/b300_wan22_53c6433b.json`](../benchmarks/b300_wan22_53c6433b.json)
- **Profiler Waterfalls:** [`profiles/minimax_h3_8g_profiler_waterfall.md`](../profiles/minimax_h3_8g_profiler_waterfall.md), [`profiles/wan22_8g_profiler_waterfall.md`](../profiles/wan22_8g_profiler_waterfall.md)
- **Runners & Recipes:** [`scripts/run_mi355x_exp.sh`](../scripts/run_mi355x_exp.sh), [`scripts/run_mi350x_exp.sh`](../scripts/run_mi350x_exp.sh), [`scripts/run_vgx_eval.py`](../scripts/run_vgx_eval.py), [`recipes/amd-master-vgx-entries.yaml`](../recipes/amd-master-vgx-entries.yaml)
