# Acceptance report

These criteria were fixed before the SWA and DeepSeek-V4.1-like work started.

| # | Criterion | Standard | Result | Evidence |
| --- | --- | --- | --- | --- |
| A1 | Static layouts | Run the vLLM planner on gpt-oss-120b and Gemma 3 27B; report group bytes, packed stride and slot waste | **Met** | [static-layouts.md](static-layouts.md): gpt-oss 0% at TP 1 to 8. Gemma 3 has 7 groups (SWA 9/9/9/9/8/8 layers, full 10), 8 padding layers out of 70, 10% to 20% waste per SWA slot and 11.4% over all group slots. The same holds for the BLHNC and LBHNC layouts at every TP. |
| A2 | DeepSeek-V4.1-like layout | Reproduce the RFC's 360.625 KiB slot and 256 KiB group | **Met for 360.625 KiB; 256 KiB explained, not reproduced** | [dsv41-layouts.md](dsv41-layouts.md): vllm-ascend 9d4d8d8's planner, run on the published DeepSeek-V4.1-Flash config, gives an MLA group of exactly 360.625 KiB on A3 (BF16, 128-token blocks). That is the long KV plus indexer of the four KV-source layers. The RFC's 256 KiB matches two BF16 SWA layers per group, but this revision groups four (512 KiB), so the RFC likely used a different revision. The real layouts for A3 and A5 (1 MLA, 1 compressor ring and 10 bounded-replay SWA groups) replace the two-group illustration, which is kept for reference. Draft layers are left out. |
| B1 | SWA semantics vs vLLM | Mean TTFT error ≤ ±5% and equal prefix hit for ≥ 90% of requests; ≥ 95% identical steps without memory pressure | **Exceeded** | [validation.md](validation.md): 87 of 89 runs match exactly (366,634 steps in total), with the same schedule and free blocks at every step and the same TTFT and prefix hit for every request. The two exceptions are Qwen3-Next on the Coder and Thinking control windows, both preemption-heavy. In those, every prefix hit matches and mean TTFT is off by +0.71% and −0.02%. Both are well within the ±5% standard. This covers gpt-oss, Gemma 3, the two-group bounded-replay illustration, and the real DeepSeek-V4.1-Flash A3 and A5 layouts, whose compressor ring groups are checked against `CircularBufferManager`. |
| B2 | GDN regression | Unit tests pass; GDN agreement does not get worse | **Exceeded** | 10/10 unit tests pass. The 11 Qwen3-Next runs went from ±3% (previous commit) to exact at every step. |
| B3 | Ledger invariants | No assertion failure with `--check` | **Met** | 288 runs with `--check`: six layouts × sparse and dense retention × every budget and step-time scale of each sweep, seed 0, RFC window. All exited cleanly. |
| D | Control traces | Replay Trace A, Coder and Thinking as controls for the choice of Trace B | **Done** | Six layouts × two busiest windows per trace × the robustness sweep, with 3 seeds. At the same budgets these traces are under more pressure than Trace B and gain at least as much, and gpt-oss stays at 0. See the README findings and `results/*-controls.md`. |
| C | Replay | Re-run the GDN, full + SWA and DeepSeek-V4.1-like sweeps with the accepted model | **Done** | [README findings](../README.md#findings), with per-layout tables linked from the README results table. |

## What the validation does and does not show

The validation shows that the packed simulator reproduces vLLM's scheduler and KV manager at this revision on these traces. That covers scheduling, chunking, admission (including the full-sequence gate), prefix caching under sparse and dense retention, eviction order, GDN checkpoints and SWA bounded replay.

For DeepSeek-V4.1 the layout comes from vllm-ascend's planner and the scheduling from upstream vLLM at the reference revision. The Ascend-specific schedulers and managers (for example `AscendCircularBufferManager`, which only adds page zeroing) were not run.

It does not validate the ideal layout, which has no vLLM implementation; that layout changes only allocation costs. It also does not validate the step-time model, which is an uncalibrated placeholder. Finally, it does not validate behavior that the harness turns off: speculative decoding, KV connectors, DP routing and the watermark.

## Model errors found by the validation

Each of these changed the results compared with earlier drafts.

1. With prefix caching and the Triton GDN prefill, the Qwen3-Next block is 320 tokens, not 272, so states are padded 19.4%.
2. A bare `KVCacheConfig` defaults to dense retention, while the engine defaults to sparse retention. The first GDN validation had unknowingly used dense retention.
3. vLLM caches output-token blocks and keeps duplicate copies of a block. Both take evictable space and make eviction start earlier.
4. Superseded states and out-of-window SWA blocks are freed only when their request reaches allocation. The prefill checkpoint is held until then too.
5. vLLM releases blocks group by group, and each group's block is a separate cache entry.
6. A GDN state cached in the current step cannot be hit in that step.
7. Several rules are needed for exact agreement:
   - Decode-boundary states are held only past the prompt's last block.
   - Block hashes cover a request's own output tokens.
   - Bounded replay drops hits no longer than the window.
8. The fixed-state counterfactual now applies both admission checks (this chunk and the whole sequence). It previously checked only the chunk, which gave negative shortfalls when the whole-sequence check was the one that blocked.
9. Recompute after preemption, found on the control traces:
   - vLLM's prefill end is `max(prompt, num_tokens - 1)`.
   - A recompute chunk stops at the last cacheable boundary when the checkpoint cannot be exported.
   - States past the prompt's last block are held or cached for decode resume: a recompute checkpoint, a recompute hit, and the live state when the request stops on a boundary. They are cached under keys that only the request itself can hit.
