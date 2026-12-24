"""Summarize a hash-block trace and estimate hybrid GDN block-size effects.

Reports arrivals, lengths, the busiest 10-second window, the prefix-reuse upper
bound (infinite cache), and how a coarse hybrid attention block changes
last-block waste and usable prefix hits relative to the trace's hash block.
"""
import argparse
import bisect
import json
import math
from collections import Counter
from pathlib import Path

# Qwen3-Next-80B-A3B (HF config.json): 2 KV heads x 256, 32 V / 16 K linear
# heads of dim 128, conv kernel 4, BF16.
QWEN3_NEXT = dict(kv_heads=2, head_dim=256, v_heads=32, k_heads=16,
                  k_dim=128, v_dim=128, conv_kernel=4, dtype_bytes=2)


def qwen3_next_block_tokens(tp, kernel_multiple):
    """Attention block size after vLLM pads attention pages to the GDN state."""
    m = QWEN3_NEXT
    b = m["dtype_bytes"]
    attn_per_token = 2 * max(1, m["kv_heads"] // tp) * m["head_dim"] * b
    ssm = (m["v_heads"] // tp) * m["k_dim"] * m["v_dim"] * b
    conv_dim = (2 * m["k_heads"] * m["k_dim"] + m["v_heads"] * m["v_dim"]) // tp
    conv = conv_dim * (m["conv_kernel"] - 1) * b
    state = ssm + conv
    tokens = math.ceil(state / attn_per_token / kernel_multiple) * kernel_multiple
    return {"tp": tp, "state_bytes": state, "attn_bytes_per_token": attn_per_token,
            "block_tokens": tokens}


def percentile(sorted_values, p):
    return sorted_values[min(len(sorted_values) - 1, int(p * len(sorted_values)))]


def summarize(path, hash_block, time_scale, hybrid_block):
    rows = [json.loads(line) for line in path.open()]
    rows.sort(key=lambda r: r["timestamp"])
    times = [r["timestamp"] * time_scale for r in rows]
    inputs = sorted(r["input_length"] for r in rows)
    outputs = sorted(r["output_length"] for r in rows)

    peak = (0, 0.0)
    for i, t in enumerate(times):
        peak = max(peak, (bisect.bisect_left(times, t + 10) - i, t))

    seen = set()
    prompt_tokens = hit_fine = hit_coarse = 0
    used = slots_fine = slots_coarse = 0
    for r in rows:
        leading = 0
        for block in r["hash_ids"]:
            if block not in seen:
                break
            leading += 1
        seen.update(r["hash_ids"])
        n = r["input_length"]
        hit = min(leading * hash_block, n)
        total = n + r["output_length"]
        prompt_tokens += n
        hit_fine += hit
        hit_coarse += hit // hybrid_block * hybrid_block
        used += total
        slots_fine += math.ceil(total / hash_block) * hash_block
        slots_coarse += math.ceil(total / hybrid_block) * hybrid_block

    span = times[-1] - times[0]
    return {
        "file": path.name,
        "requests": len(rows),
        "span_s": round(span, 1),
        "rate_per_s": round(len(rows) / span, 2),
        "peak_10s_requests": peak[0],
        "peak_10s_start_s": round(peak[1], 3),
        "input_p50_p90_p99_max": [percentile(inputs, p) for p in (.5, .9, .99)] + [inputs[-1]],
        "output_p50_p90_p99": [percentile(outputs, p) for p in (.5, .9, .99)],
        "multi_turn_fraction": round(sum(r.get("turn", 1) > 1 for r in rows) / len(rows), 3),
        "input_lt_2k_fraction": round(sum(r["input_length"] < 2048 for r in rows) / len(rows), 3),
        "types": dict(Counter(r.get("type", "-") for r in rows).most_common(5)),
        "hash_block_tokens": hash_block,
        "hybrid_block_tokens": hybrid_block,
        "prefix_hit_upper_bound": {
            "hash_block": round(hit_fine / prompt_tokens, 3),
            "hybrid_block": round(hit_coarse / prompt_tokens, 3),
        },
        "attention_tail_waste": {
            "hash_block": round(1 - used / slots_fine, 3),
            "hybrid_block": round(1 - used / slots_coarse, 3),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path, nargs="+")
    parser.add_argument("--hash-block", type=int, default=16,
                        help="tokens per hash_ids entry (Bailian 16, Mooncake 512)")
    parser.add_argument("--time-scale", type=float, default=1.0,
                        help="multiply timestamps to get seconds (Mooncake: 0.001)")
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--kernel-multiple", type=int, default=16)
    args = parser.parse_args()
    layout = qwen3_next_block_tokens(args.tp, args.kernel_multiple)
    print(json.dumps({"qwen3_next_layout": layout}))
    for trace in args.traces:
        print(json.dumps(summarize(trace, args.hash_block, args.time_scale,
                                   layout["block_tokens"])))


if __name__ == "__main__":
    main()
