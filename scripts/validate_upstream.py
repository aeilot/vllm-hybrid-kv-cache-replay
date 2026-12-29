"""Step-by-step differential check of simulate.py's packed engine against vLLM.

Drives the real v1 `Scheduler` (reference revision under upstream/) with KV
groups that mirror the packed layout: full-attention, sliding-window and GDN
groups sharing one block pool, prefix caching on, GDN prefill checkpoints with
the Triton alignment (64). A fake model runner samples one token per finished
prefill or decode. The simulator replays the same arrivals with the same
step-time model, and the two step logs are compared.

Run with the venv and upstream on PYTHONPATH:
  PYTHONPATH=upstream/vllm-<rev> .venv/bin/python scripts/validate_upstream.py \
      configs/qwen3-next-traceB.json data/rfc71516-window.jsonl --budget-gib 1.5
"""
import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import upstream_env  # noqa: E402,F401  (must precede vllm imports)
import simulate as S  # noqa: E402

import torch  # noqa: E402
from vllm.sampling_params import SamplingParams  # noqa: E402
from vllm.utils.hashing import sha256  # noqa: E402
from vllm.v1.core.kv_cache_utils import (  # noqa: E402
    get_request_block_hasher, init_none_hash)
from vllm.v1.core.sched.scheduler import Scheduler  # noqa: E402
from vllm.v1.core.single_type_kv_cache_manager import (  # noqa: E402
    CircularBufferManager, FullAttentionManager, MambaManager, SlidingWindowManager)
from vllm.v1.kv_cache_interface import (  # noqa: E402
    AttentionSpec, KVCacheConfig, MambaSpec)

try:  # e5515106: groups are built from per-manager layer configs.
    from vllm.v1.kv_cache_interface import KVCacheGroup  # noqa: E402
except ImportError:  # c410543d (the RFC reporters' revision): groups take specs.
    KVCacheGroup = None
    from vllm.v1.kv_cache_interface import (  # noqa: E402
        CircularBufferSpec, FullAttentionSpec, KVCacheGroupSpec, SlidingWindowMLASpec,
        SlidingWindowSpec)
from vllm.v1.outputs import ModelRunnerOutput  # noqa: E402
from vllm.v1.request import Request  # noqa: E402
from vllm.v1.structured_output import StructuredOutputManager  # noqa: E402

GDN_CHECKPOINT_ALIGNMENT = 64   # FLA_CHUNK_SIZE, Triton GDN prefill on CUDA


def group(name, layer_config):
    return KVCacheGroup.from_layers({name: layer_config})


def spec_groups(layout, vllm_config):
    """The same groups as build_scheduler, for revisions that build groups from specs."""
    B, f32 = layout.block_tokens, torch.float32
    attn = dict(num_kv_heads=1, head_size=1, dtype=f32)
    groups = [KVCacheGroupSpec([f"attn{i}"], FullAttentionSpec(block_size=B, **attn))
              for i in range(layout.attn_cost)]
    groups += [KVCacheGroupSpec([f"ring{i}"], CircularBufferSpec(block_size=32, **attn))
               for i in range(layout.ring_cost)]
    for i in range(layout.swa_cost):
        if layout.swa_replay:
            swa = SlidingWindowMLASpec(block_size=B, sliding_window=layout.swa_window,
                                       bounded_replay=True, **attn)
        else:
            swa = SlidingWindowSpec(block_size=B, sliding_window=layout.swa_window, **attn)
        groups.append(KVCacheGroupSpec([f"swa{i}"], swa))
    if layout.state_cost:
        vllm_config.cache_config.mamba_block_size = B
        vllm_config.cache_config.mamba_cache_mode = "align"
    groups += [KVCacheGroupSpec([f"gdn{i}"], MambaSpec(
                   block_size=B, shapes=((1, 1),), dtypes=(f32,), mamba_cache_mode="align",
                   num_speculative_blocks=0, num_prefill_checkpoint_blocks=1,
                   prefill_checkpoint_alignment=GDN_CHECKPOINT_ALIGNMENT))
               for i in range(layout.state_cost)]
    return groups


def build_scheduler(layout, sched, model_name):
    """vLLM Scheduler whose KV groups mirror the packed layout's group counts."""
    B = layout.block_tokens
    vllm_config = upstream_env.make_vllm_config(
        B, max_num_seqs=sched["max_num_seqs"],
        max_num_batched_tokens=sched["max_num_batched_tokens"],
        watermark=sched.get("watermark", 0.0), model=model_name)
    if KVCacheGroup is None:
        return finish_scheduler(vllm_config, spec_groups(layout, vllm_config), layout, sched)
    spec = AttentionSpec(block_size=B, num_kv_heads=1, head_size=1, dtype=torch.float32)
    groups = [group(f"attn{i}", FullAttentionManager.layer_config(spec))
              for i in range(layout.attn_cost)]
    ring_spec = AttentionSpec(block_size=32, num_kv_heads=1, head_size=1,
                              dtype=torch.float32)
    groups += [group(f"ring{i}", CircularBufferManager.layer_config(ring_spec))
               for i in range(layout.ring_cost)]
    groups += [group(f"swa{i}", SlidingWindowManager.layer_config(
                   spec, sliding_window=layout.swa_window,
                   bounded_replay=layout.swa_replay))
               for i in range(layout.swa_cost)]
    if layout.state_cost:
        vllm_config.cache_config.mamba_block_size = B
    for i in range(layout.state_cost):
        groups.append(group(f"gdn{i}", MambaManager.layer_config(
            MambaSpec(block_size=B, shapes=((1, 1),), dtypes=(torch.float32,)),
            enable_prefix_caching=True, num_speculative_blocks=0,
            num_prefill_checkpoint_blocks=1,
            prefill_checkpoint_alignment=GDN_CHECKPOINT_ALIGNMENT)))
    return finish_scheduler(vllm_config, groups, layout, sched)


def finish_scheduler(vllm_config, groups, layout, sched):
    num_blocks = layout.capacity + 1          # + null block
    # The engine copies the retention setting from the cache config (default 0,
    # sparse); a bare KVCacheConfig would default to dense (None).
    retention = sched.get("prefix_cache_retention_interval", 0)
    vllm_config.cache_config.prefix_cache_retention_interval = retention
    kv_cache_config = KVCacheConfig(num_blocks=num_blocks, kv_cache_tensors=[],
                                    kv_cache_groups=groups,
                                    prefix_cache_retention_interval=retention)
    vllm_config.cache_config.num_gpu_blocks = num_blocks
    # c410543d's Scheduler takes `log_stats`; e5515106 renamed it `collect_stats`.
    stats = {"log_stats" if KVCacheGroup is None else "collect_stats": False}
    return Scheduler(vllm_config=vllm_config, kv_cache_config=kv_cache_config,
                     block_size=layout.block_tokens, **stats,
                     structured_output_manager=StructuredOutputManager(vllm_config))


def tokens_for(row):
    """16 identical tokens per content hash, so equal hashes mean equal blocks."""
    n, out = row["input_length"], []
    for i, h in enumerate(row["hash_ids"]):
        out.extend([h] * min(S.HASH_BLOCK, n - i * S.HASH_BLOCK))
    return out


def upstream_run(window, layout, config, model_name, dp=None, scale=1.0):
    init_none_hash(sha256)
    scheduler = build_scheduler(layout, config["scheduler"], model_name)
    hasher = get_request_block_hasher(layout.block_tokens, sha256)
    with window.open() as lines:
        rows = sorted((json.loads(line) for line in lines), key=lambda r: r["timestamp"])
    if dp is not None:   # the same DP routing as simulate.load_requests
        rows = [r for r in rows if r["chat_id"] % dp[0] == dp[1]]
    pending = [(float(r["timestamp"]), r) for r in rows]
    step_time = dict(config["step_time"], scale=scale)
    now, i, log, reqs = 0.0, 0, [], {}
    first_token, hits = {}, {}
    while i < len(pending) or scheduler.has_unfinished_requests():
        while i < len(pending) and pending[i][0] <= now:
            row = pending[i][1]
            params = SamplingParams(max_tokens=max(1, row["output_length"]),
                                    ignore_eos=True)
            params.update_from_generation_config({}, eos_token_id=None)
            req = Request(request_id=str(row["chat_id"]),
                          prompt_token_ids=tokens_for(row), sampling_params=params,
                          pooling_params=None, block_hasher=hasher)
            req.arrival_s = pending[i][0]
            reqs[req.request_id] = req
            scheduler.add_request(req)
            i += 1
        if not scheduler.has_unfinished_requests():
            now = pending[i][0]
            continue
        out = scheduler.schedule()
        if out.total_num_scheduled_tokens == 0:
            if i < len(pending):
                now = max(now, pending[i][0])
                continue
            raise RuntimeError("upstream scheduler made no progress")
        free = scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
        new_hits = {d.req_id: d.num_computed_tokens for d in out.scheduled_new_reqs}
        log.append((dict(out.num_scheduled_tokens), free, new_hits))
        for rid, hit in new_hits.items():
            hits.setdefault(rid, hit)
        prefill = decode = 0
        sampled = []
        for rid, n in out.num_scheduled_tokens.items():
            r = reqs[rid]
            # schedule() has already advanced num_computed_tokens by n.
            start = r.num_computed_tokens - n
            pending_token = 1 if r.num_output_tokens > 0 else 0
            if start < r.num_tokens - pending_token:
                prefill += n
            else:
                decode += 1
            sampled.append([0] if r.num_computed_tokens >= r.num_tokens else [])
        s_ = step_time
        now += s_["scale"] * (s_["base_s"] + s_["per_prefill_token_s"] * prefill
                              + s_["per_decode_seq_s"] * decode)
        for rid, tok in zip(out.num_scheduled_tokens, sampled):
            if tok:
                first_token.setdefault(rid, now)
        scheduler.update_from_output(out, ModelRunnerOutput(
            req_ids=list(out.num_scheduled_tokens), sampled_token_ids=sampled))
    measured = {str(r["chat_id"]): float(r["timestamp"]) for _, r in pending
                if not r["warmup"]}
    ttft = {rid: first_token[rid] - t for rid, t in measured.items()}
    return log, ttft, {rid: hits.get(rid, 0) for rid in measured}


def sim_run(window, layout, config, dp=None, scale=1.0):
    engine = S.Engine(layout, config["scheduler"], dict(config["step_time"], scale=scale))
    reqs = S.load_requests(window, dp=dp)
    done = engine.run(reqs)
    ttft = {r.rid: r.first_token - r.arrival for r in done if r.measured}
    return engine.step_log, ttft, {r.rid: r.hit_tokens for r in done if r.measured}


def distribution(ttft):
    v = sorted(ttft.values())
    pick = lambda p: round(v[min(len(v) - 1, int(p * len(v)))], 4)  # noqa: E731
    return {"mean": round(sum(v) / len(v), 4), "p50": pick(.5), "p90": pick(.9),
            "p99": pick(.99)}


def request_level(up_ttft, up_hits, sim_ttft, sim_hits):
    rids = sorted(up_ttft)
    diffs = sorted(abs(sim_ttft[r] - up_ttft[r]) for r in rids)
    return {
        "ttft_upstream": distribution(up_ttft),
        "ttft_sim": distribution(sim_ttft),
        "requests_same_ttft_within_1ms": sum(d < 1e-3 for d in diffs),
        "requests": len(rids),
        "abs_ttft_diff_p50_p90_max_s": [round(diffs[len(diffs) // 2], 4),
                                        round(diffs[int(.9 * len(diffs))], 4),
                                        round(diffs[-1], 4)],
        "prefix_hit_tokens_upstream": sum(up_hits.values()),
        "prefix_hit_tokens_sim": sum(sim_hits.values()),
        "requests_same_hit": sum(up_hits[r] == sim_hits[r] for r in rids),
    }


def compare(up, sim, layout, limit):
    first, matched_sched, matched_free = None, 0, 0
    first_sched = next((k for k, (u, s) in enumerate(zip(up, sim)) if u[0] != s[0]), None)
    for k, (u, s) in enumerate(zip(up, sim)):
        same_sched = u[0] == s[0]
        same_free = u[1] == s[1]
        matched_sched += same_sched
        matched_free += same_sched and same_free
        if first is None and not (same_sched and same_free):
            first = k
    report = {"upstream_steps": len(up), "sim_steps": len(sim),
              "steps_compared": min(len(up), len(sim)),
              "identical_schedule_steps": matched_sched,
              "identical_schedule_and_free_steps": matched_free,
              "first_divergence_step": first,
              "first_schedule_divergence_step": first_sched}
    if first_sched is not None:
        details = []
        for k in range(first_sched, min(first_sched + limit, len(up), len(sim))):
            u, s = up[k], sim[k]
            details.append({
                "step": k,
                "only_upstream": {r: n for r, n in u[0].items() if s[0].get(r) != n},
                "only_sim": {r: n for r, n in s[0].items() if u[0].get(r) != n},
                "free_upstream": u[1], "free_sim": s[1],
                "upstream_new_hits": u[2]})
        report["divergence"] = details
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path)
    parser.add_argument("window", type=Path)
    parser.add_argument("--budget-gib", type=float, default=1.5)
    parser.add_argument("--model", default="facebook/opt-125m",
                        help="any small HF config; only its scheduler-facing fields are read")
    parser.add_argument("--show", type=int, default=3, help="divergent steps to print")
    parser.add_argument("--dense", action="store_true",
                        help="dense prefix-cache retention (interval None) instead of "
                             "the default sparse retention (0)")
    parser.add_argument("--dp-rank", type=int,
                        help="replay only this DP engine's rows (config sweep.dp_size)")
    parser.add_argument("--step-scale", type=float, default=1.0,
                        help="step-time scale, as in simulate.py's sweep")
    args = parser.parse_args()
    logging.disable(logging.WARNING)
    config = json.loads(args.config.read_text())
    if args.dense:
        config["scheduler"] = dict(config["scheduler"], prefix_cache_retention_interval=None)
    _, packed, _ = S.build_layouts(config["model"], int(args.budget_gib * S.GIB))
    dp = None if args.dp_rank is None else (config["sweep"]["dp_size"], args.dp_rank)
    up, up_ttft, up_hits = upstream_run(args.window, packed, config, args.model, dp,
                                        args.step_scale)
    sim, sim_ttft, sim_hits = sim_run(args.window, packed, config, dp, args.step_scale)
    extra = {} if dp is None else {"dp_size": dp[0], "dp_rank": dp[1]}
    if args.step_scale != 1.0:
        extra["step_time_scale"] = args.step_scale
    import vllm
    revision = Path(vllm.__file__).resolve().parent.parent.name.removeprefix("vllm-")[:8]
    if revision != "e5515106":   # the reference revision; older reports omit it
        extra["vllm_revision"] = revision
    print(json.dumps({"config": args.config.stem, "window": args.window.name,
                      "retention": "dense" if args.dense else "sparse",
                      "budget_gib": args.budget_gib, **extra,
                      "capacity_blocks": packed.capacity,
                      **request_level(up_ttft, up_hits, sim_ttft, sim_hits),
                      **compare(up, sim, packed, args.show)}, indent=1))


if __name__ == "__main__":
    main()
