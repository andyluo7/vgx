#!/usr/bin/env bash
# Fast experiment runner on MI350X (mounts editable sglang-dev + persistent JIT/FlyDSL caches)
# Usage:
#   run_mi350x_exp.sh <tag> <model:h3|wan22> <gpus> <max_cases> <prec:bf16|fp8> [extra_sglang_args...]
# Pass extra container env vars via EXTRA_DOCKER_ENV="-e FOO=1 -e BAR=2"
# Pass USE_DEV_SGLANG=0 to use stock image sglang instead of $VGX_BASE/sglang-dev
set -euo pipefail

TAG="$1"
MODEL="$2"
GPUS="$3"
MAX_CASES="${4:-3}"
PREC="${5:-bf16}"
shift 5 || true
EXTRA_ARGS=("$@")

BASE="${VGX_BASE:-/data/vgx}"
IMG="${SGLANG_IMG:-rocm/sgl-dev:v1.0.1-rocm10-mi35x-20261231}"
REV="${RUNTIME_REV:-7ea45bc4fe807276b7729af2cd73d3f72151521f}"
CACHE_KEY="${CACHE_KEY:-dec31}"
USE_DEV_SGLANG="${USE_DEV_SGLANG:-1}"
PORT="${PORT:-30283}"
FORCE="${FORCE:-0}"

OUT_DIR="$BASE/results/$TAG"
SRV_LOG="$BASE/logs/${TAG}_server.log"
CLI_LOG="$BASE/logs/${TAG}_client.log"

if [ "$FORCE" != "1" ] && [ -f "$OUT_DIR/vgx_summary.json" ]; then
  echo "[SKIP] $TAG already exists:"
  cat "$OUT_DIR/vgx_summary.json"
  exit 0
fi

rm -rf "$OUT_DIR"
mkdir -p "$BASE/caches/flydsl" "$BASE/logs" "$BASE/results"

DEVS=$(seq -s, 0 $((GPUS - 1)))

MODEL_FLAGS=()
EVAL_FLAGS=()
if [ "$MODEL" = "h3" ]; then
  MODEL_FLAGS=(
    --model-path "$BASE/models/MiniMax-H3"
    --model-id "MiniMaxAI/MiniMax-H3"
    --revision "42ed227ee7df40d41602854ae760620d6eb651fe"
    --model-variant fl2va
    --warmup-resolutions 1344x768
  )
  EVAL_FLAGS=(
    --spec h3-v2.yaml
    --set release-v2
    --ref-dir "$BASE/references/h3-v2-release-v2"
  )
elif [ "$MODEL" = "wan22" ]; then
  MODEL_FLAGS=(
    --model-path "$BASE/models/Wan2.2-T2V-A14B-Diffusers"
    --model-id "Wan-AI/Wan2.2-T2V-A14B-Diffusers"
    --revision "5be7df9619b54f4e2667b2755bc6a756675b5cd7"
    --flow-shift 12.0
    --warmup-resolutions 1280x720
  )
  EVAL_FLAGS=(
    --spec wan22-v2.yaml
    --set release-v1
    --flow-shift 12.0
    --ref-dir "$BASE/references/wan22-v2-blackwell"
  )
else
  echo "Unknown model: $MODEL" >&2
  exit 1
fi

PREC_FLAGS=()
if [ "$PREC" = "fp8" ]; then
  PREC_FLAGS=(--quantization fp8)
fi

DEV_MOUNT=()
if [ "$USE_DEV_SGLANG" = "1" ]; then
  DEV_MOUNT=(-v "$BASE/sglang-dev/python/sglang:/sgl-workspace/sglang/python/sglang")
fi

# Parse EXTRA_DOCKER_ENV into array safely
ENV_ARGS=()
if [ -n "${EXTRA_DOCKER_ENV:-}" ]; then
  # shellcheck disable=SC2206
  ENV_ARGS=($EXTRA_DOCKER_ENV)
fi

echo "============================================================"
echo "[START] $TAG model=$MODEL gpus=$GPUS prec=$PREC max_cases=$MAX_CASES dev=$USE_DEV_SGLANG"
echo "  EXTRA_ARGS=${EXTRA_ARGS[*]:-}"
echo "  EXTRA_DOCKER_ENV=${EXTRA_DOCKER_ENV:-}"
echo "============================================================"

docker rm -f vgx_mi350x_srv vgx_mi350x_cli >/dev/null 2>&1 || true

docker run -d --name vgx_mi350x_srv \
  --network=host --ipc=host --shm-size=64g \
  --device=/dev/kfd --device=/dev/dri --group-add video \
  --cap-add=SYS_PTRACE --security-opt seccomp=unconfined \
  -v "$BASE:$BASE" \
  "${DEV_MOUNT[@]}" \
  -v "$BASE/caches/aiter-jit-$CACHE_KEY:/sgl-workspace/aiter/aiter/jit" \
  -v "$BASE/caches/triton:/root/.triton/cache" \
  -v "$BASE/caches/miopen:/root/.config/miopen" \
  -v "$BASE/caches/sglang-jit:/root/.cache/sglang" \
  -v "$BASE/caches/flydsl:/root/.flydsl" \
  -e HIP_VISIBLE_DEVICES="$DEVS" \
  -e ROCR_VISIBLE_DEVICES="$DEVS" \
  -e HF_HOME="$BASE/hf-cache" \
  -e HF_HUB_OFFLINE=1 \
  -e TRANSFORMERS_OFFLINE=1 \
  -e PYTHONUNBUFFERED=1 \
  -e SGLANG_USE_AITER=1 \
  -e ROCM_QUICK_REDUCE_QUANTIZATION=NONE \
  "${ENV_ARGS[@]}" \
  --entrypoint "" \
  "$IMG" \
  /opt/venv/bin/sglang serve \
    --model-type diffusion \
    "${MODEL_FLAGS[@]}" \
    --num-gpus "$GPUS" \
    --tp-size 1 \
    --attention-backend aiter \
    --encoder-parallel auto \
    --disable-conditioning-cache \
    --log-requests --log-requests-level 1 \
    --performance-mode speed \
    --host 0.0.0.0 --port "$PORT" \
    --enable-torch-compile false \
    --dit-cpu-offload false \
    "${PREC_FLAGS[@]}" \
    "${EXTRA_ARGS[@]}" >/dev/null

docker logs -f vgx_mi350x_srv > "$SRV_LOG" 2>&1 &
LOG_PID=$!

set +e
docker run --rm --name vgx_mi350x_cli --network=host --entrypoint "" \
  -v "$BASE:$BASE" \
  -e PYTHONUNBUFFERED=1 \
  "$IMG" \
  /opt/venv/bin/python3 "$BASE/scripts/run_vgx_eval.py" \
    --infx-video-dir "$BASE/repos/InferenceX/video-generation" \
    "${EVAL_FLAGS[@]}" \
    --endpoint "http://127.0.0.1:$PORT" \
    --output-dir "$OUT_DIR" \
    --runtime sglang \
    --runtime-revision "$REV" \
    --hardware-label "$TAG" \
    --max-cases "$MAX_CASES" \
    --wait-timeout 1800 \
    > "$CLI_LOG" 2>&1
RC=$?
set -e

kill "$LOG_PID" 2>/dev/null || true
docker rm -f vgx_mi350x_srv vgx_mi350x_cli >/dev/null 2>&1 || true

echo "[DONE] $TAG rc=$RC"
tail -n 12 "$CLI_LOG" || true
if [ "$RC" -ne 0 ]; then
  echo "--- SERVER LOG TAIL ---"
  tail -n 40 "$SRV_LOG" || true
fi
exit "$RC"
