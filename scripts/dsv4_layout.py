"""DeepSeek-V4.1 KV layout from vllm-ascend's own cache planner.

Builds the backbone's cache specs with vllm-ascend's production factories
(`make_*_cache_spec`, the compressor ring spec) for a given Ascend device
generation, then runs its grouping (`group_cache_specs`) and slot placement
(`_get_worker_layer_tuples`, or `get_layer_tuples` on v0.32.0rc1). Reports every physical slot, its members'
unpadded pages, and the scheduler groups with their bytes per block: the input
simulate.py needs. Draft (MTP/DSpark) layers are left out.

  PYTHONPATH=upstream/vllm-<rev>:upstream/vllm-ascend-<ascend-rev> .venv/bin/python \
      scripts/dsv4_layout.py data/hf-dsv4/deepseek-v4.1-flash.json --device A3 --block-size 128
"""
import argparse
import json
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def load_planner(device):
    # vllm-ascend reads the device generation from a build-time module.
    build_info = types.ModuleType("vllm_ascend._build_info")
    build_info.__device_type__ = device
    sys.modules["vllm_ascend._build_info"] = build_info
    # v0.32.0rc1's cache_config imports vllm_ascend.utils, which imports
    # torch_npu at load time; the planner itself never calls it.
    import importlib.machinery
    torch_npu = types.ModuleType("torch_npu")
    torch_npu.__spec__ = importlib.machinery.ModuleSpec("torch_npu", None)
    sys.modules.setdefault("torch_npu", torch_npu)
    import upstream_env  # noqa: F401  (must precede vllm imports)
    import torch
    try:
        from vllm_ascend.core.kv_cache_compat import CircularBufferSpec
    except ImportError:  # v0.32.0rc1 uses the vLLM spec directly
        from vllm.v1.kv_cache_interface import CircularBufferSpec
    from vllm_ascend.core.kv_cache_interface import (
        AscendCircularBufferSpec, AscendMLAAttentionSpec, AscendSlidingWindowMLASpec)
    from vllm_ascend.models.deepseek_v41 import cache_config as cc
    return types.SimpleNamespace(
        torch=torch, cc=cc,
        CircularBufferSpec=CircularBufferSpec, AscendCircularBufferSpec=AscendCircularBufferSpec,
        MLA=AscendMLAAttentionSpec, SWA=AscendSlidingWindowMLASpec)


def layer_roles(text):
    """The fields of vllm-ascend's build_layer_plan this layout needs (its
    model module imports torch_npu): per backbone layer, the compression ratio,
    whether it is a KV source and whether it is the candidate source."""
    ratios = list(text.compress_ratios)[: text.num_hidden_layers]
    return [types.SimpleNamespace(layer_idx=i, compress_ratio=r,
                                  is_kv_source=i in text.kv_source_layer_ids,
                                  is_candidate_source=i == text.candidate_source_layer_id)
            for i, r in enumerate(ratios)]


def build_specs(P, text, block_size, bounded_replay):
    """Backbone cache specs, mirroring DeepseekV41 attention/indexer/compressor."""
    cc, torch = P.cc, P.torch
    a5 = cc.uses_a5_packed_cache()
    specs = {}
    for role in layer_roles(text):
        prefix = f"model.layers.{role.layer_idx}.self_attn"
        specs[f"{prefix}.swa_cache"] = cc.make_swa_cache_spec(
            block_size=block_size, window_size=text.sliding_window, head_size=text.head_dim,
            dtype=torch.bfloat16, cache_dtype="auto", bounded_replay=bounded_replay)
        if not role.is_kv_source:
            continue
        specs[f"{prefix}.long_kv_cache"] = cc.make_mla_cache_spec(
            block_size=block_size, head_size=text.head_dim, compress_ratio=role.compress_ratio)
        specs[f"{prefix}.indexer.k_cache"] = cc.make_index_cache_spec(
            block_size=block_size, head_size=text.index_head_dim,
            compress_ratio=role.compress_ratio)
        if a5 and role.is_candidate_source:
            specs[f"{prefix}.indexer.k_cache_folded"] = cc.make_folded_index_cache_spec(
                block_size=block_size)
        if role.compress_ratio == 2:
            ring = P.AscendCircularBufferSpec if a5 else P.CircularBufferSpec
            specs[f"{prefix}.compressor.state_cache"] = ring(
                block_size=cc.STATE_RING_ROWS, num_kv_heads=1, head_size=2 * text.head_dim,
                dtype=torch.float32, head_size_v=0)
    return specs


def kind(P, spec):
    if isinstance(spec, P.CircularBufferSpec):
        return "compressor_state"
    if isinstance(spec, P.SWA):
        return "swa"
    return "mla"


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("hf_config", type=Path)
    parser.add_argument("--device", default="A3", help="AscendDeviceType name, e.g. A2, A3, A5")
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--bounded-replay", action="store_true")
    args = parser.parse_args()
    P = load_planner(args.device)
    text = types.SimpleNamespace(**json.loads(args.hf_config.read_text())["text_config"])
    specs = build_specs(P, text, args.block_size, args.bounded_replay)
    groups = P.cc.make_cache_groups(P.cc.group_cache_specs(specs))
    # 9d4d8d8 calls the slot placement `_get_worker_layer_tuples`; v0.32.0rc1
    # calls it `get_layer_tuples` and takes per-layer specs.
    if hasattr(P.cc, "_get_worker_layer_tuples"):
        slot_pages, slot_layers = P.cc._get_worker_layer_tuples(groups)
    else:
        slot_pages, slot_layers = P.cc.get_layer_tuples(specs)
    stride = sum(slot_pages)
    slots = [{"page_bytes": page,
              "members": [{"layer": n, "kind": kind(P, specs[n]),
                           "unpadded_bytes": specs[n].unpadded_page_size_bytes}
                          for n in names]}
             for page, names in zip(slot_pages, slot_layers)]
    sched = []
    for g in groups:
        names = g.layer_names
        kinds = {kind(P, specs[n]) for n in names}
        assert len(kinds) == 1, kinds
        sched.append({"kind": kinds.pop(), "layers": len(names),
                      "block_tokens": specs[names[0]].block_size,
                      "page_bytes": sum(specs[n].unpadded_page_size_bytes for n in names)})
    print(json.dumps({
        "device": args.device, "a5_packed_cache": P.cc.uses_a5_packed_cache(),
        "block_size": args.block_size, "bounded_replay": args.bounded_replay,
        "stride_bytes": stride, "slots": slots, "scheduler_groups": sched}, indent=1))


if __name__ == "__main__":
    main()
