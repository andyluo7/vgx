# AMD VGX (VideoGenX) SGLang Diffusion Optimization

Optimization repository for **SGLang Diffusion** on AMD CDNA 4 (`gfx950`: Instinct MI350X & **real Instinct MI355X**) targeting [SemiAnalysis InferenceX VGX](https://inferencex.semianalysis.com/vgx) against NVIDIA B200 and B300.

> **Full analysis, engineering breakdown, Diffusers PSNR, and official `attestation.py` verification:** [`reports/FINAL_REPORT.md`](reports/FINAL_REPORT.md)

## Headline Results — Real AMD Instinct MI355X (`v5`, Zero Extra Env Vars)

### Official 20-Clip VGX C1 (`--max-cases 0`, 8 GPUs)

| Workload (8 GPUs, C1) | Same-Node Stock MI355X `dec31` | **Real MI355X `v5` 20-Clip Median (`p50`)** | Speedup vs Stock | 20-Clip Diffusers PSNR | Published B200 BF16 | Measured B300 BF16 | Official `attestation.py` |
|---|---:|---:|---:|---:|---:|---:|---|
| **MiniMax-H3 BF16** | 23.212 s | **19.629 s** *(min 19.480 s)* | **-15.4%** | 23.364 dB (20/20) | 19.92 s (**MI355X wins -1.5%**) | 17.17 s | **`valid=True`** |
| **MiniMax-H3 Online FP8** | 23.212 s | **17.786 s** *(min 17.532 s)* | **-23.4%** | 17.858 dB (20/20) | 19.92 s (**MI355X wins -10.7%**) | 17.17 s *(+3.6%)* | Dense attn, 0 lossy opts |
| **Wan2.2 720p BF16** | 66.238 s | **56.787 s** *(min 56.679 s)* | **-14.3%** | 11.640 dB (20/20) | 52.00 s | 45.25 s | **`valid=True`** |
| **Wan2.2 720p Online FP8** | 66.238 s | **52.290 s** *(min 52.119 s)* | **-21.1%** | 11.664 dB (20/20) | 52.00 s *(+0.55% w/ node skew)* | 45.25 s | Dense attn, 0 lossy opts |

### Full 1 / 2 / 4 / 8-GPU Real MI355X `v5` Matrix (`p50` seconds/clip)

| Model | GPUs | Real MI355X `v5` BF16 | Real MI355X `v5` Online FP8 | Published B200 BF16 | Measured B300 BF16 | Measured B300 FP8 |
|---|---:|---:|---:|---:|---:|---:|
| **MiniMax-H3** | **1** | **132.64 s** *(beats B200 -2.2%)* | **114.09 s** *(beats B200 -15.9% & B300 BF16 -5.7%)* | 135.59 s | 120.99 s | 109.26 s |
| **MiniMax-H3** | **2** | **76.63 s** | **64.59 s** *(beats B200 -9.4%)* | 71.27 s | 61.81 s | 55.94 s |
| **MiniMax-H3** | **4** | **38.58 s** | **33.83 s** *(beats B200 -7.7%)* | 36.64 s | 32.38 s | 28.29 s |
| **MiniMax-H3** | **8** | **19.63 s** *(20-clip; beats B200 -1.5%)* | **17.79 s** *(20-clip; beats B200 -10.7%)* | 19.92 s | 17.17 s | 15.04 s |
| **Wan2.2 720p** | **1** | **404.57 s** | **363.47 s** | — | 347.61 s | 320.26 s |
| **Wan2.2 720p** | **2** | **218.53 s** | **198.10 s** | — | 174.85 s | 161.25 s |
| **Wan2.2 720p** | **4** | **113.57 s** | **104.08 s** *(matches B200 ~104 s)* | ~104 s | 89.85 s | 83.07 s |
| **Wan2.2 720p** | **8** | **56.79 s** *(20-clip)* | **52.29 s** *(20-clip; matches B200 52.0 s)* | 52.00 s | 45.25 s | 42.14 s |

## Layout
- [`reports/FINAL_REPORT.md`](reports/FINAL_REPORT.md) — Complete final engineering report, scoreboards, hardware findings, attestation & PR roadmap
- [`reports/UPSTREAM_PRS.md`](reports/UPSTREAM_PRS.md) — Live upstream `sgl-project/sglang` PR tracker ([PR #63920](https://github.com/sgl-project/sglang/pull/63920), [PR #63919](https://github.com/sgl-project/sglang/pull/63919), [PR #63922](https://github.com/sgl-project/sglang/pull/63922), [PR #63921](https://github.com/sgl-project/sglang/pull/63921)) & `#62079` audit
- [`patches/sglang-rocm-vgx-optimizations.patch`](patches/sglang-rocm-vgx-optimizations.patch) — Combined `v5` SGLang ROCm patch (split into the 4 live upstream PRs above)
- [`patches/inferencex-amd-vgx-recipes.patch`](patches/inferencex-amd-vgx-recipes.patch) — AMD MI355X BF16 & Online FP8 InferenceX VGX recipe patch (staged for post-merge submission)
- [`benchmarks/`](benchmarks/) — Complete JSON results across Real MI355X (16-cell + 4 full 20-clip + attestation), MI350X (16-cell), and NVIDIA B300 (16-cell)
- [`profiles/`](profiles/) — `torch.profiler` kernel waterfalls (`91.94%` H3 & `92.89%` Wan2.2 pure MFMA) and real-MI355X hardware analysis
- [`recipes/`](recipes/) — Ready-to-merge MI355X VGX recipe YAMLs
- [`scripts/`](scripts/) — Reproducible benchmark runners (`run_mi355x_exp.sh`, `run_mi350x_exp.sh`, `run_vgx_eval.py`)

## Status
- [x] Phase 0: Hardware reconnaissance, VGX baseline audit, and plan approval
- [x] Phase 1: Machine bootstrap (B300, MI350X, real MI355X), Docker pulls, pinned HF weights & 40 Diffusers reference MP4s
- [x] Phase 2: Baselines & MI350X/MI355X vs B300 operator waterfalls
- [x] Phase 3: Evaluate & stack AMD SGLang diffusion perf optimizations (`v1–v4d`)
- [x] Phase 4: Novel `gfx950` / MI355X optimizations (`v5`: CDNA 4 SDMA twin-engine pairing, `mha_v4` tail-split, HIP QK-Norm+RoPE+SDMA pack, pure-FP32 NHWC Wan VAE `44.5×`, GPU `yuv420p` encoder fix, fused Online FP8)
- [x] Phase 5: Full 16-cell real-MI355X matrix + 4 official 20-clip VGX C1 runs + Diffusers PSNR + `10/10` BF16 `attestation.py` (`valid=True`) + clean patch packaging
- [x] Phase 6: Upstream `sgl-project/sglang` PRs opened & real-MI355X verified ([#63920](https://github.com/sgl-project/sglang/pull/63920), [#63919](https://github.com/sgl-project/sglang/pull/63919), [#63922](https://github.com/sgl-project/sglang/pull/63922), [#63921](https://github.com/sgl-project/sglang/pull/63921))
