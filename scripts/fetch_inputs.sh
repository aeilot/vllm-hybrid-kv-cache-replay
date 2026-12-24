#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

revision=e5515106efc2cbdd51c84a5428062c6b5db90566
trace=qwen_traceB_blksz_16.jsonl
mkdir -p upstream data
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT

if [[ ! -f upstream/vllm-$revision/vllm/v1/core/kv_cache_planning.py ]]; then
    curl -fLsS --retry 2 -o "$scratch/vllm.tar.gz" \
        "https://codeload.github.com/vllm-project/vllm/tar.gz/$revision"
    tar -xzf "$scratch/vllm.tar.gz" -C upstream
fi

if [[ ! -f data/$trace ]]; then
    curl -fLsS --retry 2 -o "$scratch/$trace" \
        "https://media.githubusercontent.com/media/alibaba-edu/qwen-bailian-usagetraces-anon/main/$trace"
    python3 scripts/prepare_trace.py "$scratch/$trace" data/rfc71516-window.jsonl
    mv -- "$scratch/$trace" "data/$trace"
else
    python3 scripts/prepare_trace.py "data/$trace" data/rfc71516-window.jsonl
fi
