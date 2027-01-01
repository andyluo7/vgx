# Upstream `sgl-project/sglang` PR Tracker (AMD CDNA 4 / `gfx950` VGX `v6` Optimizations)

All **6 clean, standalone, `ruff`-verified, and real-MI355X `pytest`-verified PRs** covering the full `v6` MI355X roofline optimization stack (`96.7%–98.9%` realistic roofline across all 6 official 20-clip VGX C1 tracks) are live against `sgl-project/sglang` `main`, with **strictly zero CUDA runtime footprint** (every active branch is gated to AMD ROCm / `gfx950`).

Already-open community PRs were intentionally excluded to avoid overlap or duplication:
- **`#62079`** (`richardhuo-nv`, `[Perf] diffusion: Convert x264 video output to yuv420p on the GPU`): Already includes both the `input_pix_fmt: str = "rgb24"` signature fix in `ffmpeg.py` and the `(self._chunk_frames, *self._frame_shape)` unpack fix in `encoder.py`, plus unit test `test_gpu_yuv420p_conversion_matches_ffmpeg`.
- **`#60106`** (`rmsnorm_interleaved_rope_triton.py`): Left untouched; PR 5 (`#63989`) isolates its 3-group Wan2.2 SDMA pack/merge Triton kernels in a new dedicated module `rocm_wan_sdma_pack_triton.py` for zero merge conflict.
- **`#54300`**, **`#60104`**, **`#52448`**: Left untouched.
- **`#62561` / `#62745`** (`sdma_a2a.py` base): Already merged on `main`.

---

## Live PRs on `sgl-project/sglang` (All 6 Strictly Zero-CUDA-Footprint)

| # | PR | Branch (`andyluo7/sglang`) | Scope | Diff | Real MI355X `pytest` Verification | Mergeable |
|---|---|---|---|---:|---|---|
| **PR 1** | **[#63920](https://github.com/sgl-project/sglang/pull/63920)** *(updated to `v6`)* | `vgx-pr1-gfx950-mha-v4-nhwc-vae` (`af2bdc4da3`) | Default-on hybrid `mha_v4` (`_TAIL_MAX_SPLIT_ROWS=2048` + `kv_splits="auto"`), pure-FP32 NHWC Wan VAE + `gfx950` native ops & ROCm zero-cat `EncodeWhileDecoding` streaming, and ROCm Triton norm on `gfx950` (100% lossless BF16) | 7 files (`+335/-40`) | **31 passed, 5 subtests passed** (`test_rocm_gfx950_defaults.py`, `test_rocm_env_registry.py`, `attention/test_aiter_attention_impl.py`, `test_wan_vae_native_spatial_padding.py`) | `MERGEABLE` |
| **PR 2** | **[#63919](https://github.com/sgl-project/sglang/pull/63919)** | `vgx-pr2-cdna4-sdma-twin-engines` (`39e8159376`) | Pair CDNA 4 SDMA twin engines `(2k, 2k+1)`, zero-copy Triton pack/merge, and `gfx950` head-group schedules (`(4,3)/(7,7)/(7,7,7,7)`) | 4 files (`+671/-122`) | **10 passed** (`test_sdma_a2a_engine_pairing.py`, `test_rocm_ulysses_head_group_pipeline_gate.py`) | `MERGEABLE` |
| **PR 3** | **[#63922](https://github.com/sgl-project/sglang/pull/63922)** | `vgx-pr3-h3-rocm-fused-mha-sdma` (`53d39dbd6f`) | Single-launch bit-exact HIP QK-Norm+RoPE+SDMA pack kernel (`QKNormRopePackSdmaQKVKernel`), SDMA fused-MHA overlap for MiniMax-H3 (`world >= 2`), ROCm-gated cross-block `norm1` fusion, and capped ROCm packed alignment | 6 files (`+1290/-26`) | **2 passed** (`test_minimax_h3_rocm_fused_mha.py`) | `MERGEABLE` |
| **PR 4** | **[#63921](https://github.com/sgl-project/sglang/pull/63921)** *(updated to `v6`)* | `vgx-pr4-gfx950-online-fp8` (`51c72b6e07`) | Fused Online FP8 linear (**FlyDSL 8-wave preshuffled `flydsl_8wave_gemm_a8`** + `torch._scaled_mm` fallback) and **zero-cost bias-fused Triton activation & norm+FP8 quantization kernels** on `gfx950` | 7 files (`+1287/-58`) | **55 passed, 2 skipped** (`test_gfx950_online_fp8.py` GPU cosine sim `>0.999` FlyDSL / `>0.995` Triton, `test_wan_fp8_qkv_fusion.py`, `test_kernels_namespace.py`) | `MERGEABLE` |
| **PR 5** | **[#63989](https://github.com/sgl-project/sglang/pull/63989)** *(new `v6`)* | `vgx-pr5-wan-rocm-3g-fused-mha` (`4ef085a846`) | Wan2.2 3-group split-post SDMA fused-MHA overlap (`(1,8,1)` BF16 / `(2,6,2)` quantized on 8G; `(4,12,4)` on 4G) in standalone modules (`sdma_wan3g_a2a.py`, `rocm_wan_sdma_pack_triton.py`) with zero conflict against `#63919`/`#63922`/`#60106` | 4 files (`+1772/-14`) | **43 passed** (`test_wan_rocm_fused_mha.py` exact GPU Triton verification + `test_kernels_namespace.py`) | `MERGEABLE` |
| **PR 6** | **[#63990](https://github.com/sgl-project/sglang/pull/63990)** *(new `v6`)* | `vgx-pr6-rocm-mha-v4-mxfp8` (`bd4e1ee718`) | Explicit opt-in quantized `mha_v4` attention (`SGLANG_ROCM_MHA_V4_FP8_MODE=mxfp8\|fp8\|i8fp8\|bf16fp8\|mxfp6`, strictly default OFF) on `gfx950`, decoupled from lossless BF16 `#63920` with zero conflict | 3 files (`+219/-0`) | **20 passed** (`test_rocm_mha_v4_fp8_mode.py` real-MI355X `mxfp8`/`fp8` GPU accuracy `>0.99` + `attention/test_aiter_attention_impl.py`) | `MERGEABLE` |

---

## Per-PR File Manifest

### PR 1 — [#63920](https://github.com/sgl-project/sglang/pull/63920)
- `python/sglang/multimodal_gen/runtime/layers/attention/backends/aiter.py`
- `python/sglang/multimodal_gen/runtime/layers/layernorm.py`
- `python/sglang/multimodal_gen/runtime/models/dits/wanvideo.py`
- `python/sglang/multimodal_gen/runtime/models/vaes/wanvae.py`
- `python/sglang/multimodal_gen/runtime/pipelines_core/stages/encode_while_decoding.py`
- `python/sglang/multimodal_gen/runtime/platforms/rocm.py`
- `python/sglang/multimodal_gen/test/unit/test_rocm_gfx950_defaults.py`

### PR 2 — [#63919](https://github.com/sgl-project/sglang/pull/63919)
- `python/sglang/multimodal_gen/envs.py`
- `python/sglang/multimodal_gen/runtime/distributed/device_communicators/ipc_a2a_multi.py`
- `python/sglang/multimodal_gen/runtime/distributed/device_communicators/sdma_a2a.py`
- `python/sglang/multimodal_gen/test/unit/test_sdma_a2a_engine_pairing.py`

### PR 3 — [#63922](https://github.com/sgl-project/sglang/pull/63922)
- `python/sglang/kernels/jit/csrc/diffusion/qknorm_rope.cuh`
- `python/sglang/kernels/ops/diffusion/rope/qknorm_rope_jit.py`
- `python/sglang/multimodal_gen/runtime/distributed/device_communicators/sdma_a2a.py`
- `python/sglang/multimodal_gen/runtime/models/dits/minimax_h3.py`
- `python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/packed_sequence.py`
- `python/sglang/multimodal_gen/test/unit/test_minimax_h3_rocm_fused_mha.py`

### PR 4 — [#63921](https://github.com/sgl-project/sglang/pull/63921)
- `python/sglang/kernels/ops/diffusion/norm/rmsnorm_scale_shift_triton.py`
- `python/sglang/kernels/ops/diffusion/norm/rocm_norm_scale_shift_triton.py`
- `python/sglang/kernels/ops/diffusion/quantization/fused_act_fp8_triton.py`
- `python/sglang/multimodal_gen/runtime/layers/quantization/fp8.py`
- `python/sglang/multimodal_gen/runtime/models/dits/minimax_h3.py`
- `python/sglang/multimodal_gen/runtime/models/dits/wanvideo.py`
- `python/sglang/multimodal_gen/test/unit/test_gfx950_online_fp8.py`

### PR 5 — [#63989](https://github.com/sgl-project/sglang/pull/63989)
- `python/sglang/kernels/ops/diffusion/rope/rocm_wan_sdma_pack_triton.py`
- `python/sglang/multimodal_gen/runtime/distributed/device_communicators/sdma_wan3g_a2a.py`
- `python/sglang/multimodal_gen/runtime/models/dits/wanvideo.py`
- `python/sglang/multimodal_gen/test/unit/test_wan_rocm_fused_mha.py`

### PR 6 — [#63990](https://github.com/sgl-project/sglang/pull/63990)
- `python/sglang/multimodal_gen/runtime/layers/attention/backends/aiter.py`
- `python/sglang/multimodal_gen/runtime/layers/attention/backends/aiter_mha_v4.py`
- `python/sglang/multimodal_gen/test/unit/test_rocm_mha_v4_fp8_mode.py`

---

## Follow-Up (Staged, Not Yet Submitted)
- **`SemiAnalysisAI/InferenceX` VGX Recipes (`patches/inferencex-amd-vgx-recipes.patch`)**: Ready for submission once the 6 upstream SGLang PRs (`#63920`, `#63919`, `#63922`, `#63921`, `#63989`, `#63990`) and `#62079` are merged into the SGLang release image used by VGX CI.
