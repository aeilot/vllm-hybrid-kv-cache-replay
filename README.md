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
| [Bailian trace stats](results/trace-stats-bailian.jsonl), [Mooncake trace stats](results/trace-stats-mooncake.jsonl) | Trace profiles from `scripts/trace_stats.py` |
| [Simulator vs vLLM](results/validation.md) | Step-by-step check of the packed simulator against the reference scheduler |
| [RFC window, 10 seeds](results/qwen3-next-traceB.md) | Packed vs ideal: KV budget × step-time sweep, ±1 ms arrival jitter |
| [Five busiest windows, 3 seeds each](results/qwen3-next-traceB-windows.md) | Packed vs ideal across windows |

`bash scripts/fetch_inputs.sh --all` also downloads Bailian Trace A, Coder and Thinking and the Mooncake FAST25 traces into `data/traces/` and checks their SHA-256. The Bailian stats use the Qwen3-Next TP=4 layout described below (`--tp 4 --kernel-multiple 64`). The Mooncake stats were generated with the script defaults. The prefix-hit figures assume an unbounded cache and are upper bounds.

## Scheduler simulation: Qwen3-Next on Trace B

`scripts/simulate.py` is a standard-library, step-level simulator of one vLLM v1 engine. It runs the same arrivals under two layouts with the same byte budget per rank. The model is Qwen3-Next-80B-A3B in BF16 at TP=4: 12 full-attention layers and 36 GDN layers, grouped as one attention group and three GDN groups of 12 layers each.

- **packed** is the upstream default. With prefix caching and the Triton GDN prefill on CUDA, `_align_hybrid_block_size` aligns the block size to lcm(16, 64). Attention blocks therefore hold 320 tokens, so that one slot (327,680 B per layer) covers a GDN state (274,432 B per layer). States are padded by 19.4%.
- **ideal_shared_bytes** charges each allocation its own bytes: 16-token attention blocks, unpadded states, and free compaction. It is an upper bound with no relocation cost. GDN checkpoints stay on the same 320-token grid, so only the allocation granularity changes.

For GDN, the best fixed stride equals the packed stride, because the stride must cover a state and is already at the alignment minimum.

```bash
bash scripts/fetch_inputs.sh
python3 -m unittest tests/test_simulate.py
python3 scripts/simulate.py configs/qwen3-next-traceB.json data/rfc71516-window.jsonl > results/qwen3-next-traceB.jsonl
python3 scripts/summarize_sim.py results/qwen3-next-traceB.jsonl
python3 scripts/busiest_windows.py data/qwen_traceB_blksz_16.jsonl data/windows -k 5
python3 scripts/simulate.py configs/qwen3-next-traceB-windows.json data/windows/*.jsonl > results/qwen3-next-traceB-windows.jsonl
python3 scripts/summarize_sim.py --by-window results/qwen3-next-traceB-windows.jsonl
```

### Modeled behavior

These semantics were taken from the reference revision and checked against it (see below).

- **Scheduling.** FCFS admission runs after the running requests. Chunked prefill uses `max_num_batched_tokens`, and `max_num_seqs` caps running requests. When memory runs out, the engine preempts from the tail of the running list and recomputes.
- **Chunk splitting.** A prefill chunk that stops before the prefill end is floored to a block boundary. A running request whose chunk floors to zero is skipped. A waiting request whose chunk floors to zero ends admission for the step. Chunks also stop at the shared-prefix junction, where the attention hit extends past the last GDN checkpoint.
- **Prefix cache.** It is an LRU cache. Evictable entries count as free capacity. Prefix hits pin the pages they reuse. A hybrid hit needs both the attention pages and a GDN checkpoint at the same block boundary, and it is capped at prompt length − 1.
- **GDN states.** These follow the default sparse retention (`prefix_cache_retention_interval=0`, prefill checkpoint alignment 64):
  - One live state per running request.
  - A new state block when a chunk crosses a block boundary. The old block is released at the next step.
  - Each prefill chunk writes an internal checkpoint at the last block boundary strictly below its end. This is an extra block, cached when the step ends.
  - A chunk ending on a block boundary keeps its end state cached when that state is released.
- **Hashes.** Trace hashes are per-block content hashes, so the simulator chains them into prefix keys.
- **Fixed-state check.** At every KV-blocked decision in the packed run, the simulator re-costs the same live pages and demand under the ideal layout.

### Not modeled

- Speculative decoding.
- `reserved_blocks` and the watermark (set to 0).
- DP routing.
- Decode-state retention and partial-block caching.
- vLLM's rule that blocks cached in the current step cannot be hit until the next step.
- Relocation cost.
- GDN states are evicted as one unit, while vLLM evicts the three group blocks independently.

The step-time coefficients in the config are uncalibrated placeholders, so results are reported at 0.5×, 1× and 2× of them. The per-rank budgets (1 to 6 GiB) are deliberately small to put one engine under memory pressure, as in the RFC's 1.49 GiB setup. Bailian traces come from an unnamed Qwen deployment, not from a GDN model.

### Validation against vLLM

`scripts/validate_upstream.py` drives the reference `Scheduler` and `KVCacheManager` in-process. It uses the same four-group KV config, prefill checkpoint alignment 64, the same arrivals and the same step-time model. A fake runner samples one token per finished prefill or decode. The script compares every step's schedule and free-block count, plus per-request TTFT and prefix hits, with the simulator's packed layout. It needs the vLLM Python dependencies (not the compiled extensions) in `.venv`:

```bash
PYTHONPATH=upstream/vllm-e5515106efc2cbdd51c84a5428062c6b5db90566 \
  .venv/bin/python scripts/validate_upstream.py configs/qwen3-next-traceB.json data/rfc71516-window.jsonl --budget-gib 1.5
python3 scripts/summarize_validation.py results/validation/*.json
```

[Across nine window and budget combinations](results/validation.md), the simulator's mean TTFT is within −2.9% to +1.5% of vLLM's, and p90 and p99 are within ±4.4%. Prefix hits match for 92% to 99% of requests. Without memory pressure (6 GiB), 3050 of 3054 steps match exactly in both schedule and free blocks. Under pressure, the remaining differences come from eviction order: vLLM can evict one of a checkpoint's three group blocks, while the simulator evicts the whole state.

The ideal layout has no vLLM counterpart. It reuses the validated scheduling and caching code and changes only the allocation costs.

### Findings so far

- **Live bytes.** At KV-blocked decisions, packed live bytes are about 1.15× the ideal cost of the same state. The gap is 19.4% state padding plus last-block waste in 320-token attention blocks.
- **Fixed-state recovery is not informative here.** The median shortfall of a blocked request is about 15 MiB, while the ideal layout frees a median of 130 to 420 MiB. Almost every blocked decision would fit, so the recovery rate is close to 100% whenever memory is tight.
- **Closed loop.** Averaged over the five busiest Trace B windows, the ideal layout lowers mean TTFT by 14% to 18% at 1× step time and by 6% to 8% at 2×, for budgets of 1 to 3 GiB per rank. 39 of 40 window-configuration pairs improve; the exception is +0.7%. Two effects add up:
  - More requests fit when admission is KV-limited.
  - Freed bytes keep more prefix cache. For example, at 3 GiB and 1× step time, prefix-hit tokens rise from 12% to 21%. At 4 GiB and 1× on the RFC window, admission is never KV-limited, yet mean TTFT still falls 11% because more prompts hit the cache and need less prefill.
- **Little effect when memory is plentiful or compute is fast.** At 1.5 GiB or more with 0.5× step time, and at 6 GiB, mean TTFT differs by at most 1.5% between the layouts. Tail percentiles differ by up to 5% in either direction. At 1 GiB with 0.5× step time, the ideal layout still lowers mean TTFT by 46%, but from a small base: packed mean TTFT is 0.14 s.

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
