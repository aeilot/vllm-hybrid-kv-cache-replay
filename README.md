# vllm-hybrid-kv-cache-replay

CPU-only fixed-trace evaluation for [vLLM RFC #71516](https://github.com/vllm-project/vllm/issues/71516). Compare how the current packed pool, an optimized fixed stride, and an ideal shared-byte pool fit the same KV admission decisions.

Discussion in the RFC thread: [first results](https://github.com/vllm-project/vllm/issues/71516#issuecomment-8020679885); the reporters' [A2 run settings](https://github.com/vllm-project/vllm/issues/71516#issuecomment-8137001059); [A2 and Qwen3-Next with DP=2](https://github.com/vllm-project/vllm/issues/71516#issuecomment-8193667511) and its [correction](https://github.com/vllm-project/vllm/issues/71516#issuecomment-8200767885) (pooled DP engines, validation against c410543d).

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
| [Static layouts](results/static-layouts.md) | vLLM planner groups, packed stride and slot waste for gpt-oss-120b and Gemma 3 27B |
| [DeepSeek-V4.1-Flash layouts](results/dsv41-layouts.md), [A2 layout](results/dsv41-layout-a2.json) | Groups and physical slots from vllm-ascend's planner for Ascend A3 (BF16) and A5 (packed) at 9d4d8d8, and for A2 at v0.32.0rc1 (identical to A3) |
| [Simulator vs vLLM](results/validation.md) | 89 step-by-step checks of the packed simulator against the reference scheduler, plus 28 against c410543d (the RFC reporters' revision) |
| [Acceptance report](results/acceptance.md) | Acceptance criteria and their outcome |
| Control traces (Trace A, Coder, Thinking; two busiest windows each, 3 seeds) | [Qwen3-Next](results/qwen3-next-traceB-controls.md), [Gemma 3](results/gemma3-27b-traceB-controls.md), [gpt-oss](results/gpt-oss-120b-traceB-controls.md), [DeepSeek-V4.1-Flash A3](results/dsv41-flash-a3-traceB-controls.md), [DeepSeek-V4.1-Flash A5](results/dsv41-flash-a5-traceB-controls.md), [two-group illustration](results/dsv4-like-traceB-controls.md) |
| DeepSeek-V4.1-Flash on A2 with the RFC run's settings (DP=2) | [RFC window, 10 seeds](results/dsv41-flash-a2-traceB.md), [five busiest windows, 3 seeds](results/dsv41-flash-a2-traceB-windows.md) |
| Qwen3-Next with DP=2 `trace_row_id % 2` routing | [RFC window, 10 seeds](results/qwen3-next-dp2-traceB.md), [five busiest windows, 3 seeds](results/qwen3-next-dp2-traceB-windows.md) |
| Figures (`scripts/plot_results.py`, needs matplotlib) | [Overview: gain vs KV-limited time per layout](results/figures/overview.png), [RFC setup with DP=2](results/figures/rfc-dp2.png), [packed byte waste](results/figures/byte-waste.png) |
| Packed vs ideal, RFC window, 10 seeds | [Qwen3-Next](results/qwen3-next-traceB.md), [Gemma 3](results/gemma3-27b-traceB.md), [gpt-oss](results/gpt-oss-120b-traceB.md), [DeepSeek-V4.1-Flash A3](results/dsv41-flash-a3-traceB.md), [DeepSeek-V4.1-Flash A5](results/dsv41-flash-a5-traceB.md), [two-group illustration](results/dsv4-like-traceB.md) |
| Packed vs ideal, five busiest windows, 3 seeds | [Qwen3-Next](results/qwen3-next-traceB-windows.md), [Gemma 3](results/gemma3-27b-traceB-windows.md), [gpt-oss](results/gpt-oss-120b-traceB-windows.md), [DeepSeek-V4.1-Flash A3](results/dsv41-flash-a3-traceB-windows.md), [DeepSeek-V4.1-Flash A5](results/dsv41-flash-a5-traceB-windows.md), [two-group illustration](results/dsv4-like-traceB-windows.md) |

`bash scripts/fetch_inputs.sh --all` also downloads Bailian Trace A, Coder and Thinking and the Mooncake FAST25 traces into `data/traces/` (checking their SHA-256), the gpt-oss-120b and Gemma 3 HF configs into `data/hf/` for `scripts/static_layouts.py`, and vllm-ascend (pinned to 9d4d8d8) with the DeepSeek-V4.1-Flash config for `scripts/dsv4_layout.py`. It also fetches vllm-ascend v0.32.0rc1 (24487f4) and vLLM c410543d, the revisions of the RFC reporters' A2 run; run the planner against them with `VLLM_VERSION=0.33.0`. The Bailian stats use the Qwen3-Next TP=4 layout (`--tp 4 --kernel-multiple 64`); the Mooncake stats use the script defaults. Their prefix-hit figures assume an unbounded cache and are upper bounds.

## Scheduler simulation on Trace B

`scripts/simulate.py` is a standard-library, step-level simulator of one vLLM v1 engine. It replays the same arrivals under two layouts with the same byte budget per rank:

- **packed**: vLLM's shared pool. Every group allocation takes one slot sized by the widest group.
- **ideal_shared_bytes**: every allocation is charged its own bytes, with free compaction. It is an upper bound with no relocation cost, and it keeps each layout's block and checkpoint grid, so only allocation granularity changes.

Seven layouts. All are TP=4; the KV dtype is noted per layout:

| Config | Groups | Packed slot waste | Notes |
| --- | --- | --- | --- |
| `qwen3-next-traceB` | 1 full attention + 3 GDN groups of 12 layers | GDN states padded 19.4%, attention blocks of 320 tokens | `_align_hybrid_block_size` aligns blocks to lcm(16, 64) with prefix caching and the Triton GDN prefill |
| `gemma3-27b-traceB` | 6 SWA groups (9/9/9/9/8/8 layers) + 1 full group (10 layers), window 1024 | 10% to 20% per SWA slot, 11.4% over all group slots | From the vLLM planner (`static_layouts.py`) |
| `gpt-oss-120b-traceB` | 1 SWA group + 1 full group of 18 layers, window 128 | 0% | Control: packed and ideal must coincide |
| `dsv41-flash-a3-traceB` | DeepSeek-V4.1-Flash on Ascend A3, BF16 KV: 1 MLA group (long KV + indexer of the 4 KV-source layers, 360.625 KiB), 1 compressor ring group (3 layers, 384 KiB), 10 bounded-replay SWA groups (4 layers, 512 KiB each), window 128, 128-token blocks | Every block ID reserves one page in each of the 4 physical slots (528.25 KiB): MLA 32%, ring 27%, SWA 3% | From vllm-ascend's planner (`dsv4_layout.py`); draft layers left out |
| `dsv41-flash-a5-traceB` | The same model on Ascend A5 with packed FP8/FP4 KV: MLA 129.75 KiB, ring 384 KiB, SWA 272 KiB per group | 452 KiB per block ID: MLA 71%, ring 15%, SWA 40% | Same source |
| `dsv41-flash-a2-traceB` | The A3 groups on Ascend A2 (910B3), as in the RFC reporters' run: vllm-ascend v0.32.0rc1 on vLLM c410543d, `swa_bounded_replay=False`, retention interval 0, no drafts, DP=2 with `trace_row_id % 2` routing | As A3 | The reporters' local build pairs SWA layers (256 KiB groups); that slot placement is not public, so this uses the stock grouping |
| `dsv4-like-traceB` | 1 history group (360.625 KiB slot) + 1 bounded-replay SWA group (256 KiB), window 128, 128-token blocks | 29% per SWA slot | The two-group picture from the RFC text; kept as an illustration |

For GDN, the best fixed stride equals the packed stride, because it must cover a state and is already at the alignment minimum. For gpt-oss the packed stride is already exact.

```bash
bash scripts/fetch_inputs.sh
python3 scripts/busiest_windows.py data/qwen_traceB_blksz_16.jsonl data/windows -k 5
python3 -m unittest tests/test_simulate.py
for n in qwen3-next-traceB gemma3-27b-traceB gpt-oss-120b-traceB dsv4-like-traceB; do
  python3 scripts/simulate.py configs/$n.json data/rfc71516-window.jsonl --jobs 8 > results/$n.jsonl
  python3 scripts/simulate.py configs/$n-windows.json data/windows/*.jsonl --jobs 8 > results/$n-windows.jsonl
  python3 scripts/summarize_sim.py results/$n.jsonl > results/$n.md
  python3 scripts/summarize_sim.py --by-window results/$n-windows.jsonl > results/$n-windows.md
done
```

### Modeled behavior

All of the following follows the reference revision with default settings. The validation below checks it step by step.

- **Scheduling.**
  - FCFS admission runs after the running requests.
  - Chunked prefill uses `max_num_batched_tokens`, and `max_num_seqs` caps running requests.
  - `scheduler_reserve_full_isl`: a new request's whole sequence must fit, with SWA demand capped at the window plus in-flight tokens.
  - When memory runs out, the engine preempts from the tail of the running list and recomputes.
  - Superseded GDN states and out-of-window SWA blocks are freed only when their request reaches allocation in a step.
- **Prefix cache.**
  - Every full block is cached, including blocks holding a request's own output tokens, which only that request can hit (after preemption).
  - A key may have several copies.
  - Eviction is LRU, and blocks are released group by group, highest block first, as vLLM's free queue orders them.
  - Each group's block is a separate cache entry; a hybrid hit needs all of them.
- **Retention.** Sparse retention (`prefix_cache_retention_interval=0`, the default) is the main mode; dense retention (`None`) is also supported.
  - Sparse SWA caches only the window tail before the resend point, the prompt end and the shared-prefix junction.
  - Sparse GDN caches states only on those boundaries, writes the prefill checkpoint only in the final chunk, and holds the latest decode-boundary state.
  - Dense retention caches every full block and state.
  - After preemption, a request's recompute uses vLLM's prefill end (`max(prompt, num_tokens - 1)`). A recompute chunk stops at the last cacheable boundary when the prefill checkpoint cannot be exported. A state past the prompt's last block (a recompute checkpoint, a recompute hit, or the live state when the request stops exactly on a boundary) is held or cached for decode resume, under a key only that request can hit.
- **GDN.**
  - Prefill chunks floor to block boundaries and stop at the shared-prefix junction.
  - A state cached in the current step cannot be hit until the next step.
- **Bounded replay (DeepSeek-V4.1 SWA).**
  - The SWA group is not prefix cached.
  - A hit is rewound by the window and that span is recomputed.
  - A hit no longer than the window is dropped.
- **Ring groups (DeepSeek-V4.1 compressor state).** Each request holds one block for its lifetime (vLLM `CircularBufferManager`). Ring blocks are not prefix cached.
- **Hashes.** Trace hashes are per-block content hashes, so the simulator chains them into prefix keys.

### Not modeled

- Speculative decoding.
- `reserved_blocks` for async KV loads and the watermark (set to 0).
- DP coordination. `sweep.dp_size` routes rows by `chat_id % dp_size` and replays each DP engine independently, with its own cache and budget.
- Partial-block (sub-block) prefix hits.
- KV connectors.
- Relocation cost.
- DeepSeek-V4.1 draft (MTP/DSpark) layers.

The step-time coefficients are uncalibrated placeholders, so results are reported at 0.5×, 1× and 2× of them. The per-rank budgets are deliberately small to put one engine under memory pressure, as in the RFC's 1.49 GiB setup. Bailian traces come from an unnamed Qwen deployment.

### Validation against vLLM

`scripts/validate_upstream.py` drives the reference `Scheduler` and `KVCacheManager` in-process. Its KV groups mirror the packed layout's group counts, kinds, windows and replay flags, and it uses the same retention setting, arrivals and step-time model. A fake runner samples one token per finished prefill or decode. The script compares every step's schedule and free-block count, plus per-request TTFT and prefix hits. It needs the vLLM Python dependencies (not the compiled extensions) in `.venv`; `scripts/upstream_env.py` bypasses the CPU platform hook, which needs triton-cpu and only tunes worker settings.

```bash
PYTHONPATH=upstream/vllm-e5515106efc2cbdd51c84a5428062c6b5db90566 \
  .venv/bin/python scripts/validate_upstream.py configs/qwen3-next-traceB.json data/rfc71516-window.jsonl --budget-gib 1.5 [--dense] [--dp-rank R] [--step-scale S]
python3 scripts/summarize_validation.py results/validation/*.json
```

`--dp-rank` replays one DP engine's rows (`trace_row_id % sweep.dp_size`) on both sides; `--step-scale` scales the step-time model as the sweep does. Point `PYTHONPATH` at `upstream/vllm-c410543d…` to check against the RFC reporters' revision, which builds KV groups from specs; the script handles both.

[87 of 89 checks](results/validation.md) against the reference revision match vLLM exactly: the same schedule and free-block count at every step, and the same TTFT and prefix hit for every request, over 366,634 steps in total. They cover the seven layouts, sparse and dense retention, the five busiest Trace B windows at several budgets, one window each of Trace A, Coder and Thinking, and 28 DP=2 runs (DeepSeek-V4.1-Flash A2 and Qwen3-Next, both DP ranks, 1× and 2× step time). The two exceptions are Qwen3-Next on the Coder and Thinking windows (1.5 GiB), which are long-prompt or long-output runs with many preemptions:

- Every request's prefix hit matches.
- Coder: 18,680 of 18,696 steps are identical, and mean TTFT is off by +0.71%.
- Thinking: the first 27,396 of 48,955 steps are identical, and mean TTFT is off by −0.02%.

The remaining difference is in eviction after preemption and is not yet identified.

Against c410543d, the revision of the RFC reporters' A2 run, the same 28 DP=2 runs give:

- **DeepSeek-V4.1-Flash A2: 14 of 14 match exactly.** Its full-attention, ring and SWA groups behave the same in both revisions.
- **Qwen3-Next: none match exactly.** The free-block count first differs at step 67 to 115, before any schedule difference, and the simulator's mean TTFT is off by −1% to +57%. GDN state-block accounting changed between c410543d and the reference revision; the simulator follows the reference revision.

The ideal layout has no vLLM counterpart. It reuses the validated code and changes only allocation costs.

### Findings

- **Control traces gain too.** At the same budgets, Trace A (chat), Coder (long prompts) and Thinking (long outputs) are under more KV pressure than Trace B, and the ideal pool helps at least as much. The table shows Δ mean TTFT at 1× step time over the budgets where packed admission is KV-limited at least 20% of the time, with the per-window range in parentheses. Thinking runs at these budgets are deeply overloaded (packed mean TTFT of minutes), so their extremes, up to −99%, reflect queue collapse rather than typical gains. The concern that Trace B was cherry-picked does not hold. These traces also do not show smaller gains at low pressure, because they are not at low pressure.

  | Layout | Trace A | Coder | Thinking |
  | --- | --- | --- | --- |
  | Qwen3-Next | −7% to −16% (−1% to −25%) | −8% to −11% (−4% to −19%) | −13% to −34% (−3% to −58%) |
  | Gemma 3 27B | −13% to −18% (−11% to −19%) | −11% to −14% (−10% to −17%) | −6% to −51% (−4% to −96%) |
  | DeepSeek-V4.1-Flash A3 | −25% to −28% | −31% to −42% | −11% to −50% (0% to −99%) |
  | DeepSeek-V4.1-Flash A5 | −79% to −82% | −86% | −50% to −99% (0% to −100%) |
  | Two-group illustration | −5% to −7% | −5% to −7% | −3% to −24% |
  | gpt-oss-120b | 0% | 0% | 0% |

- **gpt-oss-120b is the counterexample the RFC asked for.** Its full and SWA groups have identical pages, so packing wastes nothing, and the packed and ideal runs are identical in every configuration.
- **Short requests near saturation gain.** When admission is KV-limited for 18% to 72% of the time, the ideal pool lowers mean TTFT, averaged over the five busiest windows. Every window improves; the smallest change is shown below.

  | Layout | Packed live bytes / ideal at blocked decisions | Δ mean TTFT, 1× step time | Δ mean TTFT, 2× step time | Smallest per-window change |
  | --- | --- | --- | --- | --- |
  | Qwen3-Next | 1.15 to 1.16 | −14% to −24% | −7% to −10% | −3.2% |
  | Gemma 3 27B | 1.12 | −13% to −23% | −7% to −12% | −3.9% |
  | DeepSeek-V4.1-Flash, A3 BF16 | 1.13 to 1.14 | −13% to −18% | −5% to −12% | −3.9% |
  | DeepSeek-V4.1-Flash, A5 packed | 1.89 to 1.95 | −20% to −62% | −8% to −36% | −3.2% |
  | Two-group illustration | 1.05 to 1.07 | −8% to −11% | −3% to −4% | −1.7% |
  | gpt-oss-120b | 1.00 | 0% | 0% | 0% |

- **Two effects add up.** More requests fit when admission is KV-limited, and freed bytes keep more prefix cache. For example, at 4 GiB with 1× step time, Qwen3-Next is never KV-limited, yet mean TTFT falls 8% because more prompts hit the cache.
- **Without KV pressure, only the prefix-cache effect remains.** At 1× step time it is up to 8% (Qwen3-Next, 4 GiB) and 7% (Gemma 3, 12 GiB). At 0.5× step time with no KV-limited time, mean TTFT differs by at most 1.3%.
- **Fixed-state recovery says little.** The check uses the same two tests as admission: this chunk and the whole sequence. The median shortfall of a blocked request is small next to what the ideal layout frees, so most blocked decisions would fit. Recovery is 99% to 100% for Qwen3-Next and DeepSeek-V4.1 A5, and at least 64% to 84% for the other layouts, where the whole-sequence test often binds. The closed-loop numbers are the useful ones.
- **On A2 with the RFC run's settings, the outcome hinges on step time.** DP=2 halves each engine's load. At 1.49 GiB per rank, packed admission is never KV-limited at 1× step time, and the layouts coincide. At 2× it is KV-limited 11% to 12% of the time on average over the two engines (17% to 23% on the busier one), and the ideal pool lowers mean TTFT by 17.2% on the RFC window and by 15.3% (13.3% to 17.2%) over the five busiest windows. TTFT pools both engines' requests; `trace_row_id % 2` routing is uneven (on the RFC window, engine 0 gets 26% more prompt tokens and the only 14k-token prompt). A calibrated step time is needed to settle it.
- **Qwen3-Next under the same DP=2 routing stays under pressure longer.** At 1.49 GiB per rank, packed admission is KV-limited 1% of the time at 1× step time (Δ mean TTFT −3.9% on the RFC window, −6.6% over the five busiest windows) and 29% to 30% at 2× (−19.4% and −17.7%). At 1 GiB and 1× it is KV-limited 12% to 20% of the time (−35.9% and −23.6%).
- **On Ascend, the packing cost depends on the chip generation.** On A5 the packed formats shrink the MLA pages far more than the SWA and ring pages, so a block ID wastes about half its bytes on average. On A3 the waste is 12% to 14%.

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
