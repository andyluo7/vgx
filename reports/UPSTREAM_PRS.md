# Upstream `sgl-project/sglang` PR Tracker (AMD CDNA 4 / `gfx950` VGX Optimizations)

All 4 clean, standalone, `ruff`-verified, and real-MI355X `pytest`-verified PRs derived from the `v5` patch (`patches/sglang-rocm-vgx-optimizations.patch`) have been opened against `sgl-project/sglang` `main` (`fdcc10c123`), with **strictly zero CUDA runtime footprint** (every active branch is gated to AMD ROCm / `gfx950`).

Already-open community PRs were intentionally excluded to avoid overlap or duplication:
- **`#62079`** (`richardhuo-nv`, `[Perf] diffusion: Convert x264 video output to yuv420p on the GPU`): Verified directly against `gh pr diff 62079` — updated `2027-01-01T03:31:16Z` and **already includes** both the `input_pix_fmt: str = "rgb24"` signature fix in `ffmpeg.py` and the `(self._chunk_frames, *self._frame_shape)` unpack fix in `encoder.py`, plus unit test `test_gpu_yuv420p_conversion_matches_ffmpeg`. No duplicate PR or patch needed.
- **`#54300`** (`linear.py`, `lora/pipeline.py`, `weights_updater.py`), **`#60106`** (`rmsnorm_interleaved_rope_triton.py`), **`#60104`** (`usp_relayout_triton.py`), **`#52448`** (`gated_residual_fp32_triton.py`): Left untouched.
- **`#62561` / `#62745`** (`sdma_a2a.py` base): Already merged on `main`, so PR 2 and PR 3 target `main` directly without depending on older draft `#61635`.

---

## Opened PRs on `sgl-project/sglang`

| # | PR | Branch (`andyluo7/sglang`) | Scope | Diff | Real MI355X `pytest` Verification | Mergeable |
|---|---|---|---|---:|---|---|
| **PR 1** | **[#63920](https://github.com/sgl-project/sglang/pull/63920)** | `vgx-pr1-gfx950-mha-v4-nhwc-vae` (`90fa56fd3a`) | Default-on `mha_v4` adaptive tail-split, pure-FP32 NHWC Wan VAE (`44.5×` VAE speedup), and ROCm Triton norm on `gfx950` | 5 files (`+205/-23`) | **29 passed, 5 subtests passed** (`test_rocm_gfx950_defaults.py`, `test_rocm_env_registry.py`, GPU `test_aiter_attention_impl.py`, `test_wan_vae_native_spatial_padding.py`) | `MERGEABLE` |
| **PR 2** | **[#63919](https://github.com/sgl-project/sglang/pull/63919)** | `vgx-pr2-cdna4-sdma-twin-engines` (`39e8159376`) | Pair CDNA 4 SDMA twin engines `(2k, 2k+1)`, zero-copy Triton pack/merge, and `gfx950` head-group schedules (`(4,3)/(7,7)/(7,7,7,7)`) | 4 files (`+671/-122`) | **10 passed** (`test_sdma_a2a_engine_pairing.py`, `test_rocm_ulysses_head_group_pipeline_gate.py`) | `MERGEABLE` |
| **PR 3** | **[#63922](https://github.com/sgl-project/sglang/pull/63922)** | `vgx-pr3-h3-rocm-fused-mha-sdma` (`53d39dbd6f`) | Single-launch bit-exact HIP QK-Norm+RoPE+SDMA pack kernel (`QKNormRopePackSdmaQKVKernel`), SDMA fused-MHA overlap for MiniMax-H3 (`world >= 2`), ROCm-gated cross-block `norm1` fusion, and capped ROCm packed alignment | 6 files (`+1290/-26`) | **2 passed** (`test_minimax_h3_rocm_fused_mha.py`); verified zero merge conflicts with `#63920` + `#63919` | `MERGEABLE` |
| **PR 4** | **[#63921](https://github.com/sgl-project/sglang/pull/63921)** | `vgx-pr4-gfx950-online-fp8` (`44acc19e3c`) | Fused Online FP8 linear (`aiter` PTPC `gemm_a8w8_bpreshuffle`) and activation quantization (fused RMSNorm/LayerNorm+AdaLN+FP8 & SiLU-Mul+FP8 Triton kernels) on `gfx950` | 7 files (`+909/-47`) | **53 passed, 2 skipped** (`test_gfx950_online_fp8.py` GPU cosine similarity > 0.995, `test_wan_fp8_qkv_fusion.py`, all 40+ tests in `test_kernels_namespace.py`) | `MERGEABLE` |

---

## Per-PR File Manifest

### PR 1 — [#63920](https://github.com/sgl-project/sglang/pull/63920)
- `python/sglang/multimodal_gen/runtime/layers/attention/backends/aiter.py`
- `python/sglang/multimodal_gen/runtime/layers/layernorm.py`
- `python/sglang/multimodal_gen/runtime/models/dits/wanvideo.py`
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

---

## Follow-Up (Staged, Not Yet Submitted)
- **`SemiAnalysisAI/InferenceX` VGX Recipes (`patches/inferencex-amd-vgx-recipes.patch`)**: Ready for submission once the 4 upstream SGLang PRs (`#63920`, `#63919`, `#63922`, `#63921`) and `#62079` are merged into the SGLang release image used by VGX CI.
