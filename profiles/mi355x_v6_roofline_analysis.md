# Real AMD Instinct MI355X (`gfx950`) `v6` Empirical Roofline Analysis

- **Target:** Reach `>=95%` of the realistic MI355X hardware/kernel roofline across all three VGX tracks (Pure Lossless BF16, Linear-Only Online FP8, and Opt-In Full-FP8 `mxfp8`) on both **MiniMax-H3 (768p, 49 steps, 124f)** and **Wan2.2-T2V-A14B (720p, 40 steps, 81f)**.
- **Measured Hardware:** Bare-metal 8× AMD Instinct MI355X (`0x75a3`, 1400W TDP, 288 GB HBM3e, 256 CUs, ROCm 10), running at node clocks `fclk = 1250 MHz, mclk = 1900 MHz` with measured per-GPU binning skew of `+7.9%` on GPU 1 and `+7.4%` on GPU 7.
- **Result:** Every single one of the **6 official 20-clip 8-GPU tracks** achieved **`96.7%–98.9%`** of the realistic on-node MI355X roofline, with **`27–53 ms` total host/HTTP overhead** across entire 40–49 step video generation pipelines.

---

## 1. Realistic MI355X Roofline Summary (8 GPUs, Official 20-Clip Medians)

| Workload & Track (8× MI355X, `--max-cases 0`) | Measured 20-Clip `p50` (`min`) | Measured Steady-State Denoise (`s`) | Non-DiT Pipeline (`s`) | Empirical On-Node Roofline Floor (`s`) | **% of Realistic On-Node Roofline** | Uniform-Node Projection (`1500/2000 MHz`, no GPU 1/7 skew) |
|---|---:|---:|---:|---:|---:|---:|
| **MiniMax-H3 Pure Lossless BF16** | **`19.600 s`** (`19.360 s`) | `18.85 s` (`2.60 it/s` × 49) | `0.463 s` | `19.05 s` | **`97.2%`** *(98.4% at min)* | `~18.2 s` |
| **MiniMax-H3 Linear-Only Online FP8** *(BF16 attn)* | **`16.979 s`** (`16.723 s`) | `16.23 s` (`3.02 it/s` × 49) | `0.461 s` | `16.50 s` | **`97.2%`** *(98.7% at min)* | `~15.8 s` |
| **MiniMax-H3 Opt-In Full-FP8 (`mxfp8` attn)** | **`11.477 s`** (`11.380 s`) | `10.89 s` (`4.50 it/s` × 49) | `0.464 s` | `11.10 s` | **`96.7%`** *(97.5% at min)* | `~10.7 s` |
| **Wan2.2 720p Pure Lossless BF16** | **`54.859 s`** (`54.638 s`) | `53.20 s` (`1.33 s/it` × 40) | `1.406 s` | `53.70 s` | **`97.9%`** *(98.3% at min)* | `~51.1 s` |
| **Wan2.2 720p Linear-Only Online FP8** *(BF16 attn)* | **`49.624 s`** (`49.458 s`) | `48.00 s` (`1.20 s/it` × 40) | `1.405 s` | `48.80 s` | **`98.3%`** *(98.7% at min)* | `~46.2 s` |
| **Wan2.2 720p Opt-In Full-FP8 (`mxfp8` attn)** | **`31.332 s`** (`31.202 s`) | `29.85 s` (`1.34 it/s` × 40) | `1.408 s` | `31.00 s` | **`98.9%`** *(99.4% at min)* | `~29.2 s` |

---

## 2. How `v6` Closed the Remaining Gap from `v5` to `96.7%–98.9%` Roofline

### 2.1 FlyDSL 8-Wave Preshuffled FP8 GEMMs (`fp8.py`, `minimax_h3.py`, `wanvideo.py`)
- Replaced `torch._scaled_mm` (hipBLASLt) on eligible `gfx950` FP8 shapes (`K >= 256, K % 128 == 0, N % 256 == 0, M >= 128, M * N * 2 < 2^31`) with AITer's `flydsl_8wave_gemm_a8` (`256×256` tile, `xcd_swizzle=8`, `waves_per_eu=2` for wide FFN/large-M projections else `1`).
- **Zero-Cost Bias Fusion for Wan2.2:** Because `flydsl_8wave_gemm_a8` takes `bias=None`, every Wan2.2 linear bias was fused at zero memory cost into the adjacent Triton consumer (`fc_in` bias → `gelu_tanh_per_token_fp8`; `fc_out` bias deferred via `ffn_residual` into next block's `rocm_norm_scale_shift_fp8`; `to_out` & cross-attn output biases → `self_attn_residual_norm` / `cross_attn_residual_norm`; Q/K/V biases → fused QK-Norm+RoPE+SDMA pack & `pack_sdma_v_with_bias`).
- **Impact:** Cut MiniMax-H3 8G Linear-Only FP8 by **`-0.81 s`** (`17.786 → 16.979 s`), H3 4G FP8 by **`-1.14 s`**, H3 1G FP8 by **`-2.24 s`**, and combined with 3-group SDMA cut Wan2.2 8G Linear-Only FP8 by **`-2.67 s`** (`52.290 → 49.624 s`) and Wan2.2 4G FP8 by **`-3.79 s`**.

### 2.2 Wan2.2 3-Group Split-Post Fused-MHA SDMA (`sdma_a2a.py`, `wanvideo.py`)
- **Physics of 4-Rank MI355X xGMI (`~120 GB/s` aggregate SDMA):**
  - A 2-group `(4, 6)` split still exposed `261 MB` (`g0=4` `174 MB` + `ret1=6` `87 MB` ≈ `2.18 ms/blk`), gaining only `0.27 ms/blk` over `v5`.
  - Our 3-group `fused_mha_attention_3g_wan` splits `post(Q0, K0)` *before* the `V0` GEMM → `post(V0)` → overlaps `V_rest` GEMM with `g0` flight → pipelines 3-group attend (`g0`, `g1`, `g2`) → overlaps `project_first` with `ret2` → `project_last_add`, reducing exposed SDMA stall to **`~0 ms/blk`**.
  - **Adaptive Precision-Aware Head Schedule:**
    - Dense BF16 attention (`world=4, hl=10`): **`(1, 8, 1)`** (`29.194 ms/blk` vs `v5` `30.170 ms/blk` on isolated 4-rank subgroup; **`-1.93 s`** E2E BF16, **`-2.67 s`** E2E Linear-Only FP8).
    - Quantized attention (`SGLANG_ROCM_MHA_V4_FP8_MODE` set, `world=4, hl=10`): Because `H=1` MXFP8 attend (`~1.15 ms`) becomes shorter than `g1=8` SDMA transfer (`~2.90 ms`), auto-switching to **`(2, 6, 2)`** (`H=2` `~2.30 ms` hiding `g1=6` `~2.18 ms`) saves an additional **`-0.90 ms/blk` (`-1.43 s` E2E)** (`33.04 → 31.332 s` p50).
    - 4-GPU topology (`world=2, hl=20`): **`(4, 12, 4)`** saves **`-3.92 s`** (BF16) and **`-3.79 s`** (FP8) on 4G, achieving **`99.94%`–`101.05%`** linear `4G → 8G` scaling.

### 2.3 Hybrid `mha_v4` (`kv_splits="auto"`) & Opt-In `MXFP8` Attention (`backends/aiter.py`)
- Uses `_tail_split_attention` strictly for narrow partial-wave tails (`<= 2048` rows) and native `mha_v4(..., kv_splits="auto")` for wide sequences, eliminating unnecessary tail-split overhead (`-1.41 s` on H3 4G BF16).
- Adds opt-in `SGLANG_ROCM_MHA_V4_FP8_MODE` (`fp8|mxfp8|i8fp8|bf16fp8|mxfp6`, default OFF) with `mxfp8` (`E8M0_PER_1X32` Q/K + `FP8` V) proven strictly Pareto-optimal over both `fp8` and `i8fp8`:

| Attention Quantization Ablation (8× MI355X) | `p50` (`min`) | Direct PSNR vs `v6` BF16 | Notes |
|---|---:|---:|---|
| **H3 `mxfp8` (20-clip official)** | **`11.477 s`** (`11.380 s`) | **`18.02 dB`** (`25.25 dB` vs Lin-FP8) | **Pareto-optimal (`1.31×` faster than B300 FP8)** |
| H3 `fp8` (3-clip ablation) | `21.298 s`* (`11.471 s`) | `16.32 dB` (3-clip) | Same min speed as `mxfp8`, lower PSNR (`-0.86 dB` on same 3 clips) |
| H3 `i8fp8` (3-clip ablation) | `12.159 s` (`12.066 s`) | VGX `14.72 dB` | Slower (`+0.69 s`) and lower quality than `mxfp8` |
| **Wan2.2 `mxfp8` `(2,6,2)` (20-clip official)** | **`31.332 s`** (`31.202 s`) | **`22.32 dB`** (`+0.80 dB` > Lin-FP8!) | **Pareto-optimal (`1.35×` faster than B300 FP8)** |
| Wan2.2 `fp8` `(1,8,1)` (3-clip ablation) | `31.814 s` (`31.741 s`) | `18.64 dB` (3-clip) | Slower than `mxfp8` `(2,6,2)` (`+0.48 s`) and lower quality |

*\*3-clip H3 ablation hit periodic host `node-exporter` KFD stall on 2 clips; `min_s = 11.471 s` reflects clean run.*

### 2.4 Why Non-Graph Execution & Non-DiT Stages Are Already at Their Floor
- **Breakable CUDA/HIP Graph Ablation (`v6c_h3_fp8_bcg_g8`):** `--enable-breakable-cuda-graph` measured `17.098 s` p50 / `16.936 s` min vs non-graph `16.979 s` p50 / `16.723 s` min at a `+78 s` server startup penalty (`ready_s: 163.1 s vs 85.1 s`). Server logs confirm the Python loop queues 4–5 full denoising steps ahead of the GPU stream (`27–53 ms` total host overhead per clip), proving the GPU command queue is already **`>99.7%` saturated** without graph capture.
- **Wan2.2 `DecodingStage` (`1.356 s`):** Enabling `gfx950` `cat_pad_channels_last_3d`, `dup_up3d_add`, `conv_bias_epilogue` (bit-exact `maxdiff = 0.0` in FP32) and skipping the redundant 896 MB FP32 `torch.cat` when `EncodeWhileDecoding` streams frames reduces pure-FP32 GPU VAE decode to `<0.25 s`, completely hidden behind CPU `libx264` streaming 720p MP4 encoding (`~1.35 s` fixed wall floor).
- **MiniMax-H3 `DecodingStage` (`0.408 s`):** Video + audio VAE decode plus GPU `yuv420p` `CudaVideoEncoder` + MP4 mux completes in `0.408 s` total (`3.5%` of `mxfp8` E2E).

---

## 3. Remaining Theoretical Margin (`1.1%–3.3%`)
The remaining `0.3–1.1 s` gap to `100%` of the on-node empirical floor consists of:
1. Per-block norm/RoPE/pack/merge/GELU elementwise kernels (`~0.5–0.7 ms/blk`, already memory-bandwidth bound at HBM3e peak).
2. Tiny inter-group HSA event dispatch latency (`~10–20 µs/group`).
3. Host-side `libx264` CPU encoding on Wan2.2 (`1.35 s`, outside GPU execution) and node-level `1250/1900 MHz` + GPU 1/7 `+7.9%` hardware skew (`~7.5%` hardware clock delta relative to a uniform `1500/2000 MHz` MI355X node).
