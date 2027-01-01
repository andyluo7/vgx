# Wan2.2-T2V-A14B 720p 8-GPU BF16 Kernel-Level Profiler Waterfall (MI350X, `gfx950`)

- **Workload:** Wan2.2-T2V-A14B 720p (`wan22-v2.yaml` / `release-v1`), 1280×720, 81 frames, 16 fps, 40 steps, `--flow-shift 12.0`, `--ulysses-degree 4 --enable-cfg-parallel` (`L_global = 75,600`, `M_local = 18,900`, `H_total = 40`, `H_local = 10`, `D = 128`).
- **Hardware:** AMD Instinct MI350X (`gfx950`, 256 CUs, 288 GB HBM3e, ROCm 10).
- **Source traces:** 2 sustained DiT blocks profiled with `torch.profiler` (`task-1031.log` for `v3`, `task-1072.log` for `v3b`, `task-1103.log` for `v4`).

## Silicon Utilization Summary (2 DiT Blocks, `v4`)

| Category | `v3` (`task-1031`) | `v4` (`task-1103`) | Per-Block (`v4`) | Share (`v4`) |
|---|---:|---:|---:|---:|
| **Dense Attention (`aiter::fmha_fwd_hd128_bf16`, `mha_v4` + tail-split)** | 52.159 ms | **51.675 ms** | **25.838 ms** | **68.54%** |
| **Linear GEMMs (`aten::addmm`, hipBLASLt `MT320x256`/`MT256x256`)** | 18.480 ms | **18.358 ms** | **9.179 ms** | **24.35%** |
| **Total Pure MFMA Silicon Compute** | **70.639 ms** | **70.033 ms** | **35.017 ms** | **92.89%** |
| Exposed SDMA A2A Wait (`sd_wait_values`) | 4.135 ms | **2.141 ms** | 1.071 ms | 2.84% |
| Fused `_norm_scale_shift_kernel` (3 sites/block) | 0.880 ms | **0.871 ms** | 0.436 ms | 1.16% |
| SDMA Pack (`_copy_head_groups` → vectorized `_pack_sdma_qkv_kernel`) | 0.994 ms | **0.790 ms** | 0.395 ms | 1.05% |
| `aten::gelu` (FFN activation) | 0.613 ms | **0.626 ms** | 0.313 ms | 0.83% |
| SDMA Merge (zero-copy vectorized `_merge_sdma_out_kernel`) | *(incl. above)* | **0.346 ms** | 0.173 ms | 0.46% |
| Fused QK-Norm + RoPE (`_rmsnorm_interleaved_rope_qk_kernel` + cross-K) | 0.664 ms | **0.386 ms** | 0.193 ms | 0.51% |
| `Memcpy DtoD` (Device → Device copies) | 0.422 ms (16×) | **0.000 ms (0×)** | **0.000 ms** | **0.00%** |
| `_lse_merge_kernel` + `fuse_scale_shift_kernel_blc_opt` + misc | 0.155 ms | **0.204 ms** | 0.102 ms | 0.27% |
| **Total Self CUDA (2 blocks)** | **78.502 ms** | **75.397 ms** | **37.699 ms** | **100.00%** |
| **Sustained Wall Time / Block** | **39.183 ms** | **38.058 ms** | **38.058 ms** | — |

## Key Engineering Highlights
1. **92.89% Pure MFMA Silicon Compute (`1,133 TFLOPS` Sustained Attention):**
   - Each Wan2.2 720p self-attention layer performs `4 × 75,600 × 75,600 × 10 × 128 = 29.265 TFLOPs` per GPU in `25.84 ms` → **`1,133 TFLOPS` sustained BF16 MFMA throughput per MI350X GPU**.
2. **44.5× Pure-FP32 VAE Decode Speedup (`11.89 s → 0.267 s` on 8G — Faster Than B300's `0.378 s`):**
   - Setting `PYTORCH_MIOPEN_SUGGEST_NHWC=1` + enabling `maybe_optimize_wan_vae` (29 fused `channels_last_3d` RMSNorm+SiLU kernels + 3 `channels_last` upsamples) by default on `gfx950` accelerates pure-FP32 `AutoencoderKLWan` Conv3d by `1.68–1.85×` with zero precision change (`STANDARD.md` 100% lossless compliant) and zero MIOpen autotune startup stall.
3. **Boundary-Optimized SDMA Head Groups `(2, 6, 2)` (8G) & `(2, 13, 3, 2)` (4G) + Zero-Copy Vectorized `BLOCK_T` Pack/Merge:**
   - Eliminated all 16 `Memcpy DtoD` calls (`422 µs → 0 µs`), cut exposed `sd_wait_values` nearly in half (`4.135 → 2.141 ms`), and sped up `_pack_sdma_qkv_kernel` (`1.297 → 0.790 ms`, `1.64×`) and `_merge_sdma_out_kernel` (`0.488 → 0.346 ms`, `1.41×`).
4. **Online FP8 (`--quantization fp8`) Impact:**
   - Accelerates all `24.35%` linear GEMMs by `1.54×–1.73×` (`qkv`: `2.686 → 1.554 ms`, `proj`: `0.814 → 0.527 ms`, `ff1`: `2.195 → 1.362 ms`, `ff2`: `2.107 → 1.444 ms`) using `rocm_norm_scale_shift_fp8`, `gelu_tanh_per_token_fp8`, and `torch._scaled_mm`, cutting 8G E2E from `64.646 s → 58.883 s` (`-24.4%` vs stock) with nearly identical Diffusers PSNR (`11.04–11.12 dB`).

---

## Real AMD Instinct MI355X (`0x75a3`, 1400W TDP) Hardware Deep-Dive & `v5` Discoveries

Measured on a bare-metal 8× MI355X node (`rocm/sgl-dev:v1.0.1-rocm10-mi35x-20261231`):

1. **CDNA 4 Hardware Twin SDMA Engine Pairing Bug (`sdma_a2a.py` `_assign_engines` — `-1.38 s` on 8G, `-4.51 s` on 4G):**
   - On bare-metal MI355X, `hsa_amd_memory_get_preferred_copy_engine` returns a distinct **even** SDMA engine bit per peer xGMI link (`rank 0`: `{1: 0x1000, 2: 0x400, 3: 0x4, 4: 0x10, 5: 0x4000, 6: 0x100, 7: 0x40}`), while `hsa_amd_memory_copy_engine_status` returns all 14 engines (`0xfffc`, bits `2..15`).
   - Each xGMI link owns an adjacent pair `(2k, 2k+1)` on the same AID (`pref[p]` and `pref[p] << 1`). Stock `_assign_engines` scanned `avail[p]` from the lowest unused bit (`0x8, 0x20, 0x80, ...`), routing **every secondary SDMA copy across a different AID / wrong xGMI link**!
   - Pairing `secondary[p]` with the adjacent twin bit (`bit << 1` for even bits, `bit >> 1` for odd bits) eliminated cross-AID SDMA contention across all topologies:

   | Wan2.2 Topology | Stock `orig2` (Wrong-AID Secondary) | `eng1` (1 Preferred Engine) | **`v5` `twin2` (`pref` + `pref << 1`)** | `v5` Gain vs `orig2` |
   |---|---:|---:|---:|---:|
   | **8G (`cfg=2, ulysses=4`)** | 36.627 ms/blk (58.60 s) | 35.771 ms/blk (57.23 s) | **35.766 ms/blk (57.23 s)** | **`-1.38 s`** (`-1.80 s` E2E on FP8: `55.80 → 54.00 s`) |
   | **4G (`cfg=2, ulysses=2`)** | 74.949 ms/blk (119.92 s) | 72.472 ms/blk (115.96 s) | **72.129 ms/blk (115.41 s)** | **`-4.51 s`** (`-0.55 s` faster than `eng1` too!) |

2. **Real MI355X Kernel Shootout (`mha_v4` + `F.linear` + `torch._scaled_mm` Hit 1,206–1,580 TFLOPS):**
   - **Attention (`L = 75,600, D = 128`):** Our `mha_v4` + adaptive tail-split beats AITer `fmha_fwd_bf16_opus` on every head count (`H=2: 4.831 vs 5.356 ms`, `H=6: 13.869 vs 14.375 ms` = `1,264 TFLOPS`, `H=10: 22.861 vs 23.854 ms` = `1,280 TFLOPS`, `H=20: 45.306 vs 46.563 ms` = `1,292 TFLOPS`).
   - **BF16 GEMMs (`1,294–1,580 TFLOPS`):** `F.linear` beats `aiter.gemm_a16w16_opus` on every shape; unlike MI350X, fused BF16 QKV (`18900×5120 → 15360`: `2.169 ms`) beats `3 × 5120 → 5120` (`2.298 ms`) on MI355X (`-0.21 s` on 8G), enabled automatically via `_is_mi355_device` in `wanvideo.py`.
   - **FP8 GEMMs:** `torch._scaled_mm` beats `aiter.gemm_a8w8_bpreshuffle` across all Wan2.2 shapes (`qkv: 1.24 vs 1.56 ms`, `proj: 0.39 vs 0.60 ms`, `ff1: 1.07 vs 1.35 ms`, `ff2: 1.05 vs 1.27 ms`).
3. **Bare-Metal 8× MI355X Test Node Hardware Characteristics:**
   - Simultaneous 8-GPU `mha_v4(L=75600, H=6)` measured `14.058 ms` on GPU 0 vs `15.164 ms` on GPU 1 (`+7.9%` clock/binning skew) and `15.100 ms` on GPU 7 (`+7.4%`), with node clocks `fclk = 1250 MHz, mclk = 1900 MHz`. That `1.11 ms` per-call rank skew adds `~3.0 s` of unavoidable hardware barrier wait on Wan2.2 8G compared to a uniform-binned production MI355X node.

