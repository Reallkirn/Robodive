#!/usr/bin/env bash
# Linux, one visible CUDA GPU. Simulation and inference may use separate Python environments.
set -euo pipefail
umask 077
root="$(cd "$(dirname "$0")/.." && pwd)"
sim="${SIM_PY:-python}"
vlm="${VLM_PY:-python}"
export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false USE_TF=0 USE_FLAX=0
unset OPENAI_API_KEY NOVITA_API_KEY ASTRA_API_KEY
for arg in "$@"; do
    case "$arg" in
        -h|--help) exec "$sim" -m local_qwen.evaluate --help ;;
        --output|--output=*) echo "Use OUTPUT_ROOT to choose a parent directory." >&2; exit 2 ;;
    esac
done
: "${QWEN_DIR:?Set QWEN_DIR to a local Qwen3-VL-4B-Instruct checkpoint}"
[[ -d "$QWEN_DIR" ]] || { echo "Cannot find QWEN_DIR." >&2; exit 2; }
export QWEN_DIR
command -v ffmpeg >/dev/null || { echo "Install ffmpeg with libx264." >&2; exit 2; }
parent="${OUTPUT_ROOT:-$root/outputs/local_qwen}"
mkdir -p "$parent"
out="$(mktemp -d "$parent/run-XXXXXXXX")"
work="$(mktemp -d /tmp/robodive-XXXXXXXX)"
export RD_SOCK="$work/service"
pid=
cleanup() {
    if [[ -n "$pid" ]]; then
        kill -TERM "$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
    fi
    rm -f -- "$RD_SOCK"
    rmdir -- "$work" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
echo "Output directory $out"
PYTHONPATH="$root/src" OMP_NUM_THREADS=4 "$vlm" -u -m local_qwen.worker >"$out/worker.log" 2>&1 &
pid=$!
for ((i=0;i<240;i++)); do
    if [[ -S "$RD_SOCK" ]] || ! kill -0 "$pid" 2>/dev/null; then break; fi
    sleep 1
done
if [[ ! -S "$RD_SOCK" ]]; then
    tail -20 "$out/worker.log" >&2
    echo "Worker could not start." >&2
    exit 1
fi
# Warm up text and vision without using any task observation.
"$sim" - <<'PY' >"$out/warmup.log"
import socket
import numpy as np
from local_qwen.bridge import request, stream

image = request("rgb", np.zeros((240, 404, 3), np.uint8), [], "Describe the color", [], 0, {})
image.update(system="Reply with one word.", limit=3)
for data in [dict(system="Answer briefly.", user="Say hello.", limit=3), image]:
    with socket.socket(socket.AF_UNIX) as client:
        for msg in stream(client, data):
            if msg.get("done"):
                print(msg)
PY
"$sim" -u -m local_qwen.evaluate --video "$@" --output "$out" 2>&1 | tee "$out/eval.log"
"$sim" -m local_qwen.summarize "$out" | tee "$out/summary.csv"
echo "Saved to $out"
