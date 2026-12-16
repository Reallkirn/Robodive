#!/usr/bin/env bash
# Run any unmodified Robodive client against a temporary local model server.
set -euo pipefail
umask 077
if (( $# == 0 )); then
    echo 'Usage: MODEL_DIR=... [VLM_PY=...] bash scripts/with_local_responses.sh COMMAND [ARG ...]' >&2
    exit 2
fi
: "${MODEL_DIR:?set MODEL_DIR to a local model checkpoint}"
here="$(cd "$(dirname "$0")" && pwd)"
vlm="${VLM_PY:-python}"
model="$(realpath -- "$MODEL_DIR")"
token="$("$vlm" -c 'import secrets; print(secrets.token_hex(32))')"
work="$(mktemp -d)"
pid=
cleanup() {
    if [[ -n "$pid" ]]; then
        kill -TERM "$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
    fi
    rm -f -- "$work/url"
    rmdir -- "$work" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
unset NOVITA_API_KEY OPENAI_API_KEY ASTRA_API_KEY
LOCAL_RESPONSES_TOKEN="$token" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    PYTHONPATH="" "$vlm" -u "$here/serve_local_responses.py" \
    --model-dir "$model" --ready-file "$work/url" >&2 &
pid=$!
for ((i=0;i<300;i++)); do
    if [[ -s "$work/url" ]] || ! kill -0 "$pid" 2>/dev/null; then break; fi
    sleep 1
done
if [[ ! -s "$work/url" ]]; then
    echo 'Local Responses server did not start.' >&2
    exit 1
fi
endpoint="$(cat "$work/url")"
[[ "$endpoint" =~ ^http://127\.0\.0\.1:[0-9]+/v1/responses$ ]] || exit 1
export ASTRA_RESPONSES_URL="$endpoint" ASTRA_PROXY=off ASTRA_MODEL="${model##*/}" ASTRA_API_KEY="$token"
export PYTHONPATH="$here/../src${PYTHONPATH:+:$PYTHONPATH}"
"$@"
