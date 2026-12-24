"""Tabulate static_layouts.py output: groups, stride and packed-slot waste."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layouts", type=Path)
    args = parser.parse_args()
    print("| model | layout | TP | groups (kind × layers) | padding layers | stride per block | "
          "slot waste per group | waste over all group slots |")
    print("|" + "---|" * 8)
    for line in args.layouts.open():
        r = json.loads(line)
        groups = ", ".join(f"{g['kind']}×{g['layers']}" for g in r["per_group"])
        waste = ", ".join(f"{100 * g['slot_waste']:.0f}%" for g in r["per_group"])
        total = sum(g["page_bytes"] for g in r["per_group"])
        overall = 1 - total / (r["stride_bytes"] * len(r["per_group"]))
        print(f"| {r['model']} | {r['layout']} | {r['tp']} | {groups} | "
              f"{r['padding_layers']} of {r['group_layer_slots']} | "
              f"{r['stride_bytes'] / 1024:g} KiB | {waste} | {100 * overall:.1f}% |")


if __name__ == "__main__":
    main()
