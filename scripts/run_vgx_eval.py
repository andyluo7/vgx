#!/usr/bin/env python3
"""Run an exact SemiAnalysis InferenceX VGX C1 evaluation against a live SGLang video server.

Supports full 20-clip official runs (--max-cases 0) or fast inner-loop runs (--max-cases 3)
while keeping the exact InferenceX plan, prompts, seeds, H.264 ultrafast CRF 18 policy,
media validation, and optional Diffusers-reference PSNR scoring.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import statistics
import sys
import time
import urllib.request
from pathlib import Path


def wait_for_server(endpoint: str, timeout_s: float = 1800.0) -> float:
    t0 = time.monotonic()
    base = endpoint.rstrip("/")
    urls = [f"{base}/health", f"{base}/v1/models"]
    last_err = None
    while time.monotonic() - t0 < timeout_s:
        for url in urls:
            try:
                with urllib.request.urlopen(url, timeout=5) as resp:
                    if resp.status == 200:
                        return time.monotonic() - t0
            except Exception as exc:
                last_err = exc
        time.sleep(2.0)
    raise RuntimeError(f"Server at {endpoint} not ready after {timeout_s}s: {last_err}")


def _find_media_path(output_dir: Path, record: dict) -> Path | None:
    for cand in (
        record.get("media_path"),
        record.get("path"),
        (record.get("media") or {}).get("path"),
        (record.get("artifact") or {}).get("path"),
    ):
        if cand:
            p = Path(cand)
            if not p.is_absolute():
                p = output_dir / p
            if p.exists():
                return p
    slot_id = record.get("slot_id")
    if slot_id:
        for p in output_dir.rglob(f"*{slot_id}*.mp4"):
            return p
    return None


def score_psnr_against_refs(output_dir: Path, run: dict, ref_dir: Path) -> dict[str, object]:
    """Compute per-case decoded RGB PSNR against Diffusers reference MP4s."""
    from evaluator.media import compare_media

    results = {}
    psnrs = []
    for rec in run.get("records", []):
        if rec.get("phase") != "measurement":
            continue
        case_id = rec.get("case_id")
        if not case_id:
            continue
        cand_path = _find_media_path(output_dir, rec)
        ref_path = ref_dir / f"{case_id}.mp4"
        if cand_path is None or not cand_path.exists() or not ref_path.exists():
            results[case_id] = {
                "error": f"missing cand={cand_path} ref={ref_path.exists()}"
            }
            continue
        cmp = compare_media(ref_path, cand_path)
        results[case_id] = cmp
        if isinstance(cmp, dict):
            metrics = cmp.get("metrics") or {}
            val = (
                metrics.get("video_psnr_db")
                or cmp.get("psnr_db")
                or cmp.get("mean_psnr_db")
                or (cmp.get("video") or {}).get("psnr_db")
                or (cmp.get("rgb") or {}).get("psnr_db")
            )
            if isinstance(val, (int, float)):
                psnrs.append(float(val))
            results[case_id] = {
                "compatible": cmp.get("compatible"),
                "video_psnr_db": metrics.get("video_psnr_db"),
                "video_mae": metrics.get("video_mae"),
                "audio_spectral_cosine": metrics.get("audio_spectral_cosine"),
            }
    return {
        "mean_psnr_db": round(statistics.mean(psnrs), 3) if psnrs else None,
        "min_psnr_db": round(min(psnrs), 3) if psnrs else None,
        "cases": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--infx-video-dir", required=True, help="Path to InferenceX/video-generation")
    parser.add_argument("--spec", required=True, help="Spec filename under specs/ (e.g. h3-v2.yaml)")
    parser.add_argument("--set", dest="set_id", required=True, help="Set name (e.g. release-v2)")
    parser.add_argument("--endpoint", default="http://127.0.0.1:30283")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--runtime", default="sglang")
    parser.add_argument("--runtime-revision", default="0" * 40)
    parser.add_argument("--hardware-label", required=True)
    parser.add_argument("--max-cases", type=int, default=0, help="0 = all 20 cases; N>0 = first N cases")
    parser.add_argument("--warmup-runs", type=int, default=None)
    parser.add_argument("--wait-timeout", type=float, default=1800.0)
    parser.add_argument("--flow-shift", type=float, default=None, help="Recorded server --flow-shift for Wan2.2")
    parser.add_argument("--ref-dir", default=None, help="Optional directory of Diffusers reference MP4s")
    args = parser.parse_args()

    vg_dir = Path(args.infx_video_dir).resolve()
    sys.path.insert(0, str(vg_dir))

    from evaluator.runner import run_plan
    from specs.video_spec import load_spec, plan_for

    spec = load_spec(vg_dir / "specs" / args.spec)
    plan = plan_for(spec, args.set_id, warmup_runs=args.warmup_runs)
    if args.max_cases > 0 and args.max_cases < len(plan["cases"]):
        plan["cases"] = plan["cases"][: args.max_cases]
        plan["plan_id"] = f"{plan['plan_id']}-n{args.max_cases}"

    ready_s = wait_for_server(args.endpoint, timeout_s=args.wait_timeout)
    print(
        f"[vgx_eval] Server ready in {ready_s:.1f}s; running {len(plan['cases'])} measured + {plan['warmup_runs']} warmup clips",
        flush=True,
    )

    rev = args.runtime_revision
    if len(rev) != 40:
        rev = hashlib.sha256(rev.encode()).hexdigest()[:40]

    numerical_identity = None
    if args.flow_shift is not None:
        numerical_identity = {
            "runtime_revision": rev,
            "image_digest": "0" * 64,
            "server_argv": ["sglang", "serve", "--flow-shift", str(args.flow_shift)],
            "server_environment": {"VGX_LOCAL_EVAL": "1"},
            "gpu_topology": {"gpu_uuids": ["local-gpu-0"]},
        }

    out_dir = Path(args.output_dir)
    if out_dir.exists() and not (out_dir / "vgx_summary.json").exists():
        shutil.rmtree(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)

    run = run_plan(
        plan,
        out_dir,
        endpoint=args.endpoint,
        runtime=args.runtime,
        runtime_revision=rev,
        hardware_label=args.hardware_label,
        serving_concurrency=1,
        numerical_identity=numerical_identity,
    )

    meas_lat = []
    warm_lat = []
    for rec in run.get("records", []):
        lat = rec.get("submit_to_media_seconds")
        if lat is None:
            continue
        if rec.get("phase") == "warmup":
            warm_lat.append(lat)
        elif rec.get("phase") == "measurement" and (rec.get("media") or {}).get("valid") is True:
            meas_lat.append(lat)

    s = run.get("summary") or {}
    summary = {
        "hardware_label": args.hardware_label,
        "spec": args.spec,
        "set": args.set_id,
        "max_cases": args.max_cases,
        "runtime_revision": rev,
        "ready_s": round(ready_s, 2),
        "status": run.get("status"),
        "scheduled": s.get("scheduled"),
        "completed": s.get("completed"),
        "valid": s.get("valid"),
        "failed": s.get("failed"),
        "warmup_s": [round(x, 3) for x in warm_lat],
        "measured_s": [round(x, 3) for x in meas_lat],
        "p50_s": round(statistics.median(meas_lat), 3) if meas_lat else None,
        "min_s": round(min(meas_lat), 3) if meas_lat else None,
        "max_s": round(max(meas_lat), 3) if meas_lat else None,
    }

    if args.ref_dir and Path(args.ref_dir).is_dir():
        try:
            summary["psnr"] = score_psnr_against_refs(out_dir, run, Path(args.ref_dir))
        except Exception as exc:
            summary["psnr_error"] = str(exc)

    (out_dir / "vgx_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("VGX_SUMMARY_JSON:" + json.dumps(summary), flush=True)
    return 0 if summary["failed"] == 0 and summary["valid"] == len(plan["cases"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
