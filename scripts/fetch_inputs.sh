#!/usr/bin/env bash
# Usage: fetch_inputs.sh [--all]
#   default: vLLM reference revision + Bailian Trace B and the RFC window
#   --all:   also the other Bailian traces and Mooncake FAST25 traces in data/traces/
#            and the HF configs static_layouts.py reads in data/hf/
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

revision=e5515106efc2cbdd51c84a5428062c6b5db90566
trace=qwen_traceB_blksz_16.jsonl
bailian=https://media.githubusercontent.com/media/alibaba-edu/qwen-bailian-usagetraces-anon/main
mooncake=https://raw.githubusercontent.com/kvcache-ai/Mooncake/main/FAST25-release/traces
mkdir -p upstream data
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT

if [[ ! -f upstream/vllm-$revision/vllm/v1/core/kv_cache_planning.py ]]; then
    curl -fLsS --retry 2 -o "$scratch/vllm.tar.gz" \
        "https://codeload.github.com/vllm-project/vllm/tar.gz/$revision"
    tar -xzf "$scratch/vllm.tar.gz" -C upstream
fi

if [[ ! -f data/$trace ]]; then
    curl -fLsS --retry 2 -o "$scratch/$trace" "$bailian/$trace"
    python3 scripts/prepare_trace.py "$scratch/$trace" data/rfc71516-window.jsonl
    mv -- "$scratch/$trace" "data/$trace"
else
    python3 scripts/prepare_trace.py "data/$trace" data/rfc71516-window.jsonl
fi

[[ ${1:-} == --all ]] || exit 0

# name  url  sha256
extra=(
    "qwen_traceA_blksz_16.jsonl $bailian/qwen_traceA_blksz_16.jsonl 07cedc9ed8aff301994ac68ed4aede8123b7603673575eeba9dd677de663db17"
    "qwen_coder_blksz_16.jsonl $bailian/qwen_coder_blksz_16.jsonl 3d74974cebb7bccb69b1ca6ea210a44d9a3033443c0271ed015327284dea1aff"
    "qwen_thinking_blksz_16.jsonl $bailian/qwen_thinking_blksz_16.jsonl 41ac36d9d1b54d084eeb6b05e9d142ba9d02f8bf79cfc9fff418d8ab7cdee906"
    "mooncake_conversation_trace.jsonl $mooncake/conversation_trace.jsonl b8cbb061a85206d729d91cdc2981f43c9e0d99209dce588d3af5f7934408b9df"
    "mooncake_toolagent_trace.jsonl $mooncake/toolagent_trace.jsonl 48a2db1a13d3bc05e6330140c64f604ba366df20d3c9e128b5c35a01c1fa5f71"
)
mkdir -p data/traces
ln -sf "../$trace" "data/traces/$trace"
for entry in "${extra[@]}"; do
    read -r name url sha <<<"$entry"
    if [[ ! -f data/traces/$name ]]; then
        curl -fLsS --retry 2 -o "$scratch/$name" "$url"
        mv -- "$scratch/$name" "data/traces/$name"
    fi
    echo "$sha  data/traces/$name" | sha256sum --quiet -c -
done

# HF configs for scripts/static_layouts.py (ungated mirrors).
mkdir -p data/hf
for model in openai/gpt-oss-120b unsloth/gemma-3-27b-it; do
    out="data/hf/${model//\//_}.json"
    [[ -f $out ]] || curl -fLsS --retry 2 -o "$out" "https://huggingface.co/$model/resolve/main/config.json"
done
