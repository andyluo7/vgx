# AMD VGX (VideoGenX) SGLang Diffusion Optimization Plan

**Objective:** Optimize SGLang Diffusion performance on AMD CDNA 4 (`gfx950`, developed on MI350X and targeting MI355X) to beat NVIDIA B200 and B300 on [InferenceX VGX](https://inferencex.semianalysis.com/vgx) across both **BF16** and **Online FP8 (`--quantization fp8`)** tracks while preserving Diffusers-reference PSNR and InferenceX attestation compliance.

---

## 1. Machines, Storage & Docker Images

| Role | Host | Live Status (Dec 31) | Workspace & Weights Path | Docker Strategy |
|---|---|---|---|---|
| **Primary AMD (`gfx950`)** | 8× MI350X dev node (`mi350x-node-1`) | **Idle**: 8× MI350X (0% VRAM), load avg `0.16` | `${VGX_BASE}` (`/data/vgx`, **16 TB free**) | Prune exited old containers & dangling/unused images on `/`, then pull:<br>• `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261208` (exact published VGX baseline for MI350X→MI355X calibration)<br>• `rocm/sgl-dev:v1.0.1-rocm10-mi35x-20261231` (latest ROCm 10 nightly; also evaluate `rocm724` if AITER/kernel perf differs) |
| **Backup AMD (`gfx950`)** | 8× MI350X backup node (`mi350x-node-2`) | Idle (0% VRAM, load `0.16`) | `/data` (11 TB free) | Keep as backup only unless primary node becomes contended. |
| **Reference NVIDIA (`sm_103`)** | 8× B300 SXM6 AC reference node (`b300-node`) | **Idle**: 8× B300 SXM6 AC (0% VRAM), load `0.00` | **`/data0/vgx/`** (**20 TB free**; avoid `/` which has 155 GB free) | Pull `lmsysorg/sglang-nightly:nightly-dev-20261231-53c6433b` (exact image from NVIDIA InferenceX PR `#5975`, 18.1 GB compressed). |

**Model downloads (direct from Hugging Face):**
- `MiniMaxAI/MiniMax-H3` → `/data/vgx/models/MiniMax-H3` (MI350X) and `/data0/vgx/models/MiniMax-H3` (B300)
- `Wan-AI/Wan2.2-T2V-A14B-Diffusers` @ `5be7df9619b54f4e2667b2755bc6a756675b5cd7` → `/data/vgx/models/Wan2.2-T2V-A14B-Diffusers` (MI350X) and `/data0/vgx/models/Wan2.2-T2V-A14B-Diffusers` (B300)
- Set `HF_HOME` and `HF_HUB_CACHE` onto `/data/vgx/hf-cache` and `/data0/vgx/hf-cache` respectively.

---

## 2. Priority Order & Target Benchmarks

Workloads are ordered by confirmed priority:
1. **MiniMax-H3 BF16** (`h3-v2.yaml` / `release-v2`, 1344×768, 124 frames, 24 fps, 49 steps, C1) — **1, 2, 4, 8 GPUs**
2. **Wan2.2-T2V-A14B BF16** (`wan22-v2.yaml` / `release-v1`, 1280×720, 81 frames, 16 fps, 40 steps, C1) — **1, 2, 4, 8 GPUs** (`tp1`, `cfg2`, `cfg2-ulysses2`, `cfg2-ulysses4`)
3. **Online FP8 (`--quantization fp8`)** for both **MiniMax-H3** and **Wan2.2 720p** across **1, 2, 4, 8 GPUs** — matching NVIDIA InferenceX PR `#5975` (`53c6433b`)

### Current Published VGX Numbers (Median End-to-End Seconds / Clip, BF16, C1)

| Workload | GPUs | MI355X SGLang (Dec 8) | MI355X vLLM-Omni | B200 SGLang (`v1.0.1`) | B300 SGLang (`v1.0.1`) | Immediate Target |
|---|---:|---:|---:|---:|---:|---|
| **MiniMax-H3** | 1 | 139.24 s | 157.15 s | 135.59 s | *(measure on B300)* | Beat B200/B300 (`53c6433b`) |
| **MiniMax-H3** | 2 | **87.19 s** | 112.27 s | 71.27 s | *(measure on B300)* | **Fix 22% 2-GPU scaling cliff** & beat B200/B300 |
| **MiniMax-H3** | 4 | 41.49 s | 53.67 s | 36.64 s | *(measure on B300)* | **Fix 13% 4-GPU gap** & beat B200/B300 |
| **MiniMax-H3** | 8 | 20.58 s | 29.20 s | 19.92 s | *(measure on B300)* | Beat B200/B300 (`53c6433b`) |
| **Wan2.2 720p** | 1 | *(missing)* | *(missing)* | 408.50 s | 357.01 s | Beat B200 & B300 (`53c6433b`) |
| **Wan2.2 720p** | 2 | *(missing)* | *(missing)* | 199.42 s | 180.29 s | Beat B200 & B300 (`53c6433b`) |
| **Wan2.2 720p** | 4 | *(missing)* | *(missing)* | 102.18 s | 89.83 s | Beat B200 & B300 (`53c6433b`) |
| **Wan2.2 720p** | 8 | *(missing)* | *(missing)* | 52.00 s | 46.69 s | Add 8-GPU row & beat B200/B300 |

> [!NOTE]
> **MI350X → MI355X Calibration:** Both GPUs share `gfx950` CDNA 4 architecture and 8 TB/s HBM3e, differing primarily in TDP/sustained clock (~1000W vs ~1400W). We will report both **measured MI350X s/clip** and **empirically calibrated MI355X s/clip** derived from our Phase 2 MI350X run of the exact published `994642fb` image vs published MI355X VGX numbers (139.24 / 87.19 / 41.49 / 20.58 s).

---

## 3. Phased Execution Plan

### Phase 1: Cleanup, Docker Pulls & Workspace Bootstrap
1. **Prune Docker on primary MI350X node:**
   - Remove exited old containers and dangling/unused images on `/` to reclaim disk space before pulling images.
2. **Pull images & download weights in parallel:**
   - MI350X: pull `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261208` and `rocm/sgl-dev:v1.0.1-rocm10-mi35x-20261231`; clone `SemiAnalysisAI/InferenceX` and `sgl-project/sglang` under `/data/vgx/`; download `MiniMax-H3` first, then `Wan2.2-T2V-A14B-Diffusers` @ `5be7df9619b5` into `/data/vgx/models/`.
   - B300: pull `lmsysorg/sglang-nightly:nightly-dev-20261231-53c6433b`; clone `SemiAnalysisAI/InferenceX` under `/data0/vgx/`; download `MiniMax-H3` and `Wan2.2` into `/data0/vgx/models/`.
3. **Standardize inner-loop & full-gate scripts:**
   - Fast inner loop: exact VGX `evaluator` client against 1 warmup + 3 representative prompts from `h3-v2.yaml/release-v2` (and `wan22-v2.yaml/release-v1`) + per-stage timers + PSNR check against Diffusers reference MP4s.
   - Final gate: full 20-clip C1 VGX run + `evaluator.cli score-quality` + attestation check (`evaluator/attestation.py` & `infx/srt_slurm/video.py`).

### Phase 2: Baselines & MI350X vs B300 Stage/Kernel Waterfall
1. **MiniMax-H3 BF16 (1, 2, 4, 8 GPUs):**
   - Measure MI350X on pinned `v1.0.0-rocm10-mi35x-20261208` (`994642fb`) → lock in empirical MI350X→MI355X scaling factors per GPU count.
   - Measure MI350X on `rocm/sgl-dev:v1.0.1-rocm10-mi35x-20261231` (latest `main` — captures 3 weeks of merged PRs `#56415`, `#59781`, `#59782`, `#59951`, `#61310`, `#62790`).
   - Measure B300 on `nightly-dev-20261231-53c6433b` (BF16 and Online FP8) across 1, 2, 4, 8 GPUs.
   - Capture PyTorch/ROCm traces (`torch.profiler` / `rocprofv3`) on MI350X and B300 to break down every millisecond: Text Encoder, DiT GEMMs, Attention (AITER vs CuTe-DSL/FA), Ulysses All-to-All & pipeline bubbles, Norm/RoPE/AdaLN, VAE Decode + tile assembly, and `ffmpeg`/x264 encode—specifically diagnosing the 2-GPU and 4-GPU H3 scaling cliff.
2. **Wan2.2 720p BF16 (1, 2, 4, 8 GPUs):**
   - Measure MI350X (`rocm/sgl-dev:20261231`, with and without PR `#5514` flags `SGLANG_ROCM_TRITON_NORM_SCALE_SHIFT=true` and `SGLANG_ROCM_MHA_V4=1`) vs B300 (`53c6433b`, BF16 and Online FP8) across `tp1`, `cfg2`, `cfg2-ulysses2`, and `cfg2-ulysses4`.
   - Produce the matching Wan2.2 operator/stage waterfall.

### Phase 3: Evaluate & Stack In-Flight AMD SGLang Perf PRs
Benchmark and isolate PSNR + latency impact of high-leverage open AMD PRs on top of `main` before authoring duplicate kernels:
- **MiniMax-H3 / Shared Ulysses:**
  - `#62818` — Fuse Ulysses all-to-alls into attention projections with MORI (H3)
  - `#61635` — Run Ulysses head-group pipeline on SDMA engines
  - `#62852` — Fuse 2-rank Ulysses exchanges with ROCm peer stores (directly targets 2-GPU H3)
  - `#57315` — Pipeline dense Ulysses exchange over 2 head groups
- **Wan2.2 ROCm:**
  - `#59315` — Hide Wan's V Ulysses exchange under Q|K projection GEMM
  - `#60106` / `#54124` — Fuse Q/K RMSNorm + RoPE (and inside Ulysses pack) on ROCm
  - `#60104` — Merge Ulysses output heads with ROCm Triton kernel

### Phase 4: Targeted Optimizations to Beat B200 & B300
Focus on **default-on SGLang optimizations** (clean VGX recipes, zero unreviewed env flags):
1. **MiniMax-H3 BF16 (1/2/4/8 GPUs):**
   - Eliminate 2-GPU/4-GPU Ulysses communication & wave-quantization stalls (head-group wave count tuning for `gfx950`, MORI/SDMA/peer-store A2A overlap, IPC/RCCL xGMI tuning).
   - Tune AITER dense & packed-varlen attention for H3's `H=14/28/7` heads (`MHA_V4` / FlyDSL / layout-free dispatch).
   - Tune `hipBLASLt`/AITER BF16 GEMMs (packed QKV, SwiGLU, AdaLN) and fuse remaining elementwise chains (RMSNorm+RoPE+Modulation+Residual).
   - Evaluate `torch.compile` / HIPGraph capture compatibility with VGX policy and optimize VAE tiled parallel decode + zero-copy ROCm tile assembly + `ffmpeg` pipe.
2. **Wan2.2 720p BF16 (1/2/4/8 GPUs):**
   - Optimize AITER attention (`MHA_V4` / FlyDSL) for 75.6K latent tokens; make validated ROCm norm/scale-shift & attention wins default-on where PSNR passes cleanly.
   - Optimize `cfg2-ulysses2` (4 GPUs) and `cfg2-ulysses4` (8 GPUs) overlap (V-exchange hiding, Triton head merge, QK-norm+RoPE fusion, packed GEMMs).
   - Optimize VAE & text encoder tail at 8 GPUs.
3. **Online FP8 (`--quantization fp8`) on MiniMax-H3 & Wan2.2:**
   - Enable and optimize CDNA 4 native FP8 MFMA path on `gfx950` (fused dynamic per-token FP8 activation quantization, tuned AITER/hipBLASLt FP8 GEMMs, shared-quant QKV/gate-up fusion mirroring `#59828`, avoiding redundant quant/dequant overhead).
   - Verify Diffusers-reference PSNR parity and `attestation.py` FP8 policy compliance (matching PR `#5975`).

### Phase 5: Full 20-Clip Validation & Upstream Packaging
1. Run full 20-clip C1 VGX suites on MI350X and B300 (`53c6433b`) across all winning BF16 and Online FP8 configurations (1/2/4/8 GPUs) and record PSNR scores against InferenceX Diffusers references.
2. Prepare upstream deliverables:
   - **`sgl-project/sglang` PR(s):** Default-on ROCm diffusion optimizations + SGLang Cookbook recipe updates (required by InferenceX `PR_REVIEW_CHECKLIST.md`).
   - **`SemiAnalysisAI/InferenceX` PR(s):** Updated `h3-bf16-mi355x-sglang-video`, full 1/2/4/8-GPU `wan22-bf16-mi355x-sglang-video`, and matching `h3-fp8` / `wan22-fp8` MI355X rows.
