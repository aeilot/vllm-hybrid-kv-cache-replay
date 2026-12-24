"""Compare three KV layouts at recorded baseline admission decisions."""
import argparse
from collections import Counter
import json
from pathlib import Path

LAYOUTS = ("packed", "optimized_fixed", "ideal_shared_bytes")
ALTERNATIVES = LAYOUTS[1:]


def integer(value, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"expected an integer >= {minimum}, got {value!r}")
    return value


def bytes_used(counts, costs):
    return sum(count * costs[group] for group, count in counts.items())


def compare(config, decisions):
    groups = config["group_bytes"]
    if not groups:
        raise ValueError("at least one KV group is required")
    packed = integer(config["packed_stride_bytes"], 1)
    optimized = integer(config["optimized_stride_bytes"], 1)
    if not max(integer(size, 1) for size in groups.values()) <= optimized <= packed:
        raise ValueError("strides must satisfy max(group_bytes) <= optimized <= packed")
    costs = {
        "packed": dict.fromkeys(groups, packed),
        "optimized_fixed": dict.fromkeys(groups, optimized),
        "ideal_shared_bytes": groups,
    }
    ranks = config["ranks"]
    if not ranks:
        raise ValueError("at least one rank is required")
    if config["input_kind"] not in {"synthetic", "recorded"}:
        raise ValueError("input_kind must be synthetic or recorded")
    budgets = {rank: integer(spec["budget_bytes"], 1) for rank, spec in ranks.items()}
    reserved = {
        rank: {name: integer(spec["reserved_bytes"][name]) for name in LAYOUTS}
        for rank, spec in ranks.items()
    }
    blocked = set()
    blocked_count = 0
    measured = 0
    recovered = {name: set() for name in ALTERNATIVES}
    recovered_counts = Counter()
    peaks = {
        rank: {name: dict.fromkeys(groups, 0) for name in LAYOUTS}
        for rank in ranks
    }
    blocked_decisions = []

    for decision in decisions:
        request = decision["request_id"]
        snapshots = decision["ranks"]
        if not snapshots or snapshots.keys() - ranks.keys():
            raise ValueError(f"{request}: missing or unknown participating ranks")
        warmup = decision["warmup"]
        observed = decision["baseline_kv_blocked"]
        if type(warmup) is not bool or type(observed) is not bool:
            raise ValueError(f"{request}: expected Boolean flags")

        per_rank = {}
        for rank, snapshot in snapshots.items():
            live, demand = snapshot["live"], snapshot["demand"]
            for counts in (live, demand):
                if counts.keys() - groups.keys():
                    raise ValueError(f"{request}/{rank}: unknown KV group")
                for count in counts.values():
                    integer(count)

            per_rank[rank] = {}
            for name, layout_cost in costs.items():
                used = reserved[rank][name] + bytes_used(live, layout_cost)
                if used > budgets[rank]:
                    raise ValueError(f"{request}/{rank}: {name} live bytes exceed budget")
                if not warmup:
                    for group, count in live.items():
                        group_bytes = count * layout_cost[group]
                        peaks[rank][name][group] = max(peaks[rank][name][group], group_bytes)
                required = bytes_used(demand, layout_cost)
                per_rank[rank][name] = {
                    "live_group_bytes": bytes_used(live, layout_cost),
                    "required_bytes": required,
                    "shortfall_bytes": max(0, used + required - budgets[rank]),
                }

        fits = {
            name: all(values[name]["shortfall_bytes"] == 0 for values in per_rank.values())
            for name in LAYOUTS
        }
        if observed == fits["packed"]:
            raise ValueError(f"{request}: observed baseline disagrees with packed accounting")
        if warmup:
            continue
        measured += 1
        if observed:
            blocked.add(request)
            blocked_count += 1
            for name in ALTERNATIVES:
                if fits[name]:
                    recovered[name].add(request)
                    recovered_counts[name] += 1
            blocked_decisions.append({
                "request_id": request,
                "timestamp_s": decision["timestamp_s"],
                "fits": fits,
                "memory_by_rank": per_rank,
                "group_counts_by_rank": snapshots,
            })

    return {
        "input_kind": config["input_kind"],
        "measured_decisions": measured,
        "baseline_blocked_decisions": blocked_count,
        "baseline_blocked_requests": len(blocked),
        "alternatives": {
            name: {
                "recoverable_decisions": recovered_counts[name],
                "recoverable_requests": len(recovered[name]),
                "recovery_rate": recovered_counts[name] / blocked_count if blocked_count else None,
            }
            for name in ALTERNATIVES
        },
        "peak_live_bytes_by_rank_layout_group_at_measured_decisions": peaks,
        "blocked_decisions": blocked_decisions,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("decisions", type=Path)
    args = parser.parse_args()
    try:
        config = json.loads(args.config.read_text())
        with args.decisions.open() as decisions:
            result = compare(config, (json.loads(line) for line in decisions))
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
