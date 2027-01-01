# MiniMax-H3 8-GPU BF16 Kernel-Level Profiler Waterfall (MI350X, `gfx950`)

- **Workload:** MiniMax-H3 (`h3-v2.yaml` / `release-v2`), 1344×768, 124 frames, 24 fps, 49 steps, `--ulysses-degree 8` (`M_local = 4736` packed tokens/rank, `H_total = 56`, `H_local = 7`, `D = 128`).
- **Hardware:** AMD Instinct MI350X (`gfx950`, 256 CUs, 288 GB HBM3e, ROCm 10).
- **Source trace:** 5 sustained DiT blocks profiled with `torch.profiler` (`task-839.log`, SGLang `vgx-rocm-opt`, 100% default-on).

## Silicon Utilization Summary (5 DiT Blocks)

| Category | Self CUDA (5 blocks) | Per-Block Avg | Share of GPU Time |
|---|---:|---:|---:|
| **Dense Attention (`aiter::fmha_fwd_hd128_bf16`, `mha_v4` + adaptive tail-split)** | **24.365 ms** | **4.873 ms** | **54.42%** |
| **Preshuffled ASM GEMM (`aiter::bf16gemm_bf16_tn_256x256_bpreshuffle`)** | **14.637 ms** | **2.927 ms** | **32.69%** |
| **hipBLASLt Split `out_proj` GEMM (`aten::mm` + `aten::addmm`)** | **2.164 ms** | **0.433 ms** | **4.83%** |
| **Total Pure MFMA Silicon Compute** | **41.166 ms** | **8.233 ms** | **91.94%** |
| Exposed SDMA A2A Wait (`sd_wait_values`) | 1.370 ms | 0.274 ms | 3.06% |
| Single-Launch HIP `fused_qknorm_rope_pack_sdma_qkv` | 0.798 ms | 0.160 ms | 1.78% |
| Fused `indexed_gate_rmsnorm_scale_shift` (`norm2` + cross-block `next_norm1`) | 0.434 ms | 0.087 ms | 0.97% |
| Fused SwiGLU `act_and_mul_kernel` | 0.409 ms | 0.082 ms | 0.91% |
| Zero-Copy Triton `_merge_sdma_out_kernel` | 0.357 ms | 0.071 ms | 0.80% |
| Residual DtoD / StreamWrite / Fill | 0.291 ms | 0.058 ms | 0.65% |

## Key Engineering Highlights
1. **91.94% Pure MFMA Silicon Compute:** Nearly every non-MFMA kernel has been fused or overlapped with SDMA A2A (`ENGINES_PER_PEER=2`, head groups `(4, 3)` on 8G / `(7, 7)` on 4G / `(7, 7, 7, 7)` on 2G).
2. **Single-Launch Bit-Exact HIP `QKNormRopePackSdmaQKVKernel`:** `79.8 µs/call` (`3.3×` faster than Triton + separate copies) fuses per-head Q/K RMSNorm, NeoX RoPE, and strided SDMA send-buffer packing directly into peer slots.
3. **`SDMA_A2A.fused_mha_attention` QKV/OUT Split Overlap:** Produces head group `0` (`4` heads on 8G) first to fire SDMA immediately while computing `qkv_rest`, and projects group `0` output while the last group's inverse SDMA is in flight — cutting exposed SDMA wait to just `0.274 ms/block`.
4. **Online FP8 (`--quantization fp8`) Impact:** Accelerates the `37.5%` linear GEMM budget (`qkv_proj`, `out_proj`, `fc1`, `fc2`) via `aiter.per_token_quant_hip` + rowwise `torch._scaled_mm`, plus `silu_mul_per_token_fp8` (for `fc2`) and gated `indexed_gate_rmsnorm_scale_shift_fp8_` (`M >= 16384` for 1G/2G) — cutting 8G E2E from `23.103 s → 19.985 s` (`-13.5%` over optimized BF16, `-16.5%` over stock).
5. **GPU `rgb24 → yuv420p` (`CudaVideoEncoder`):** Cuts post-decode MP4 encode latency by `-0.30 s` (`23.402 → 23.103 s` BF16, `20.210 → 19.985 s` FP8) with `45.4 dB` equivalence vs CPU `libswscale`.
