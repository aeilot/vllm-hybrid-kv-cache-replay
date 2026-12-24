"""Group layouts and packed-slot waste from the reference vLLM planner.

For each model and TP size, builds per-layer KV specs from the HF config, runs
vLLM's `get_kv_cache_groups`, and reports each group's page bytes, the packed
stride (`_get_kv_cache_bytes_per_block`) for the block-outermost (BLHNC, packed
path) and layer-outermost (LBHNC) layouts and the share
of every slot a group leaves unused. Padding layers added to equalize group
sizes show up as `padding_layers`.

  PYTHONPATH=upstream/vllm-<rev> .venv/bin/python scripts/static_layouts.py data/hf
"""
import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import upstream_env  # noqa: E402  (must precede vllm imports)

import torch  # noqa: E402
from vllm.v1.core import kv_cache_planning as planning  # noqa: E402
from vllm.v1.core.single_type_kv_cache_manager import (  # noqa: E402
    FullAttentionManager, SlidingWindowManager)
from vllm.v1.kv_cache_interface import AttentionSpec  # noqa: E402
from vllm.v1.kv_cache_layout import KVCacheLayout  # noqa: E402


def layer_types(cfg):
    text = cfg.get("text_config", cfg)
    n = text["num_hidden_layers"]
    if text.get("layer_types"):
        return ["swa" if t == "sliding_attention" else "full" for t in text["layer_types"]]
    pattern = text.get("sliding_window_pattern")
    if pattern:   # Gemma 3: every `pattern`-th layer is global
        return ["full" if (i + 1) % pattern == 0 else "swa" for i in range(n)]
    return ["full"] * n


def layer_configs(cfg, tp, block_size):
    text = cfg.get("text_config", cfg)
    heads = max(1, text["num_key_value_heads"] // tp)
    spec = AttentionSpec(block_size=block_size, num_kv_heads=heads,
                         head_size=text["head_dim"], dtype=torch.bfloat16)
    out = {}
    for i, kind in enumerate(layer_types(cfg)):
        out[f"layer{i}"] = (
            SlidingWindowManager.layer_config(spec, sliding_window=text["sliding_window"])
            if kind == "swa" else FullAttentionManager.layer_config(spec))
    return out


def analyze(name, cfg, tp, block_size, layout):
    vllm_config = upstream_env.make_vllm_config(block_size)
    vllm_config.cache_config.kv_cache_layout = layout
    configs = layer_configs(cfg, tp, block_size)
    groups = planning.get_kv_cache_groups(vllm_config, configs)
    stride = planning._get_kv_cache_bytes_per_block(groups, KVCacheLayout[layout])
    real_layers = sum(len(g.layer_names) for g in groups)
    slots = max(len(g.layer_names) for g in groups) * len(groups) if groups else 0
    out = []
    for g in groups:
        kind = "swa" if any(n in configs and layer_types(cfg)[int(n[5:])] == "swa"
                            for n in g.layer_names) else "full"
        out.append({"kind": kind, "layers": len(g.layer_names),
                    "block_tokens": g.block_size, "page_bytes": g.page_size_bytes,
                    "slot_waste": round(1 - g.page_size_bytes / stride, 4)})
    return {"model": name, "tp": tp, "layout": layout, "groups": len(groups), "stride_bytes": stride,
            "layers": len(configs), "group_layer_slots": slots,
            "padding_layers": slots - real_layers, "per_group": out}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("hf_dir", type=Path)
    parser.add_argument("--tp", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--block-size", type=int, default=16)
    args = parser.parse_args()
    logging.disable(logging.WARNING)
    for path in sorted(args.hf_dir.glob("*.json")):
        cfg = json.loads(path.read_text())
        for layout in ("BLHNC", "LBHNC"):
            for tp in args.tp:
                print(json.dumps(analyze(path.stem, cfg, tp, args.block_size, layout)))


if __name__ == "__main__":
    main()
