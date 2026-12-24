# vllm-hybrid-kv-cache-replay

CPU-only fixed-trace evaluation for [vLLM RFC #71516](https://github.com/vllm-project/vllm/issues/71516). Compare how the current packed pool, an optimized fixed stride, and an ideal shared-byte pool fit the same KV admission decisions.

## Reproduce the setup

Use Python 3.11 or later, Bash, curl, and tar. The scripts use the Python standard library and need no model weights or accelerator drivers.

```bash
bash scripts/fetch_inputs.sh
python3 scripts/replay.py configs/synthetic.json fixtures/synthetic-decisions.jsonl
```

The fetch script extracts the RFC's [vLLM reference revision](https://github.com/vllm-project/vllm/tree/e5515106efc2cbdd51c84a5428062c6b5db90566) under `upstream/`. It downloads the [official Bailian Trace B](https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon) from GitHub LFS and checks its SHA-256 before extracting the RFC workload. The half-open measurement interval [3713.948, 3723.948) contains 385 requests. The preceding two seconds contain 54 warm-up requests. The extracted JSONL preserves the original input, output and 16-token hash fields. Data and upstream source stay local through `.gitignore`.

## Results

| File | Status |
| --- | --- |
| [Trace window](results/trace-window.json) | Counts verified against the public Trace B file |
| [Synthetic replay](results/synthetic.json) | Smoke test using illustrative page sizes and admission snapshots |

## Replay inputs

The layout JSON gives each group's aligned allocation size in bytes, both common strides, and the budget and reserved bytes per rank and layout. Include the null block and any scheduler headroom when accounting for reserved capacity. Budget and reservation must refer to the same physical bytes. Use the optimized fixed layout only when it can use the same group counts as the baseline. A layout that changes group membership or allocation granularity needs new snapshots mapped to that layout.

Each JSONL record represents one KV capacity check for an otherwise eligible request. It contains `request_id`, `timestamp_s`, `warmup`, `baseline_kv_blocked`, and `ranks`. The rank dictionary contains `live` and `demand` maps from group name to allocation count. Include all ranks participating in the check. KV admission fits only if every participating rank fits.

- Record `live` at the actual capacity check, after any retirement the scheduler applies at that point. Count physical allocations once even when shared. Exclude reclaimable free-queue blocks and reserved slots already charged separately.
- Record `demand` as the additional capacity consumed by the attempt. Account for new pages and for prefix hits that pin previously reclaimable pages. Preserve recurrent checkpoints and SWA retirement through the scheduler's actual state transitions.
- The replay validates the observed baseline outcome before counting alternatives. Group byte peaks cover sampled states at measured decisions. Recoverable counts show what could fit at the same state, and distinct-request counts deduplicate retries. Estimating queueing or earlier start times after accepting those requests requires a scheduling model.

## Collect real KV decisions

Trace B supplies arrivals, lengths and hash IDs. The replay also needs planner output and scheduler admission snapshots from the same model/backend configuration. The RFC reference revision gives the implementation points to inspect.

- Obtain the actual per-rank budget, packed stride and group layout from [the planner](https://github.com/vllm-project/vllm/blob/e5515106efc2cbdd51c84a5428062c6b5db90566/vllm/v1/core/kv_cache_planning.py#L420). Use backend alignment and the exact byte budget for each rank. The approximately 1.49 GiB quoted in the RFC discussion is a workload reference.
- Capture the per-group demand in [the coordinator](https://github.com/vllm-project/vllm/blob/e5515106efc2cbdd51c84a5428062c6b5db90566/vllm/v1/core/kv_cache_coordinator.py#L146) before summation. Sample live pages and the admission result at [the manager's capacity check](https://github.com/vllm-project/vllm/blob/e5515106efc2cbdd51c84a5428062c6b5db90566/vllm/v1/core/kv_cache_manager.py#L622).
- The first recorded run should use the DeepSeek-V4.1-Flash Ascend configuration described in the [RFC discussion](https://github.com/vllm-project/vllm/issues/71516#issuecomment-7983954919), including BF16 KV, TP=4, DP=2, 128 tokens per block, 128 maximum sequences and 4096 maximum batched tokens. Record the Ascend revision, DP routing and scheduler options with the event trace.

A runtime exporter and the complete Ascend layout are pending. The synthetic report exercises the replay and carries no DeepSeek capacity estimate.
