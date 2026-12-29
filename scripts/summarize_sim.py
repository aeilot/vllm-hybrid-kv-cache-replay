"""Tabulate paired packed vs ideal results from simulate.py output."""
import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simulate import pct  # noqa: E402

LAYOUTS = ("packed", "ideal_shared_bytes")


def pool_dp(rows):
    """Merge the DP engines of one run into a deployment-level record.

    TTFT statistics come from the pooled per-request values, so a lightly loaded
    engine does not dilute a loaded one. Counts add up. KV-limited time is the
    mean over engines (`kv_limited_max` keeps the busier one).
    """
    if not any("dp_rank" in r for r in rows):
        return rows
    runs = defaultdict(dict)
    for r in rows:
        key = (r["window"], r["budget_gib"], r["step_time_scale"], r["seed"],
               r["ideal_ckpt_tokens"])
        runs[key][r["dp_rank"]] = r
    pooled = []
    for ranks in runs.values():
        parts = [ranks[k] for k in sorted(ranks)]
        assert len(parts) == parts[0]["dp_size"], "missing DP rank"
        out = {k: v for k, v in parts[0].items() if k not in LAYOUTS + ("dp_rank",)}
        for name in LAYOUTS:
            summaries = [p[name] for p in parts]
            ttft = [t for s in summaries for t in s["ttft_values_s"]]
            kv = [s["admission_stop_time_fraction"].get("kv", 0) for s in summaries]
            merged = {
                "ttft_s": {"mean": statistics.fmean(ttft), "p50": pct(ttft, .5),
                           "p90": pct(ttft, .9), "p99": pct(ttft, .99)},
                "admission_stop_time_fraction": {"kv": statistics.fmean(kv)},
                "kv_limited_max": max(kv),
            }
            for count in ("measured_requests", "kv_blocked_decisions", "preemptions"):
                merged[count] = sum(s[count] for s in summaries)
            fixed = [s["fixed_state_ideal"] for s in summaries if "fixed_state_ideal" in s]
            if fixed:
                merged["fixed_state_parts"] = fixed
            out[name] = merged
        pooled.append(out)
    return pooled


def fixed_state(p):
    """Per-engine fixed-state summaries (one for a single engine, several for pooled DP)."""
    if "fixed_state_parts" in p:
        return p["fixed_state_parts"]
    return [p["fixed_state_ideal"]] if "fixed_state_ideal" in p else []


def kv_cell(P):
    """Mean KV-limited time; pooled DP runs also show the busier engine."""
    kv = statistics.fmean(p["admission_stop_time_fraction"].get("kv", 0) for p in P)
    if "kv_limited_max" not in P[0]:
        return f"{100 * kv:.0f}%"
    return f"{100 * kv:.0f}% (busier engine {100 * statistics.fmean(p['kv_limited_max'] for p in P):.0f}%)"


def mean_se(values):
    m = statistics.fmean(values)
    se = statistics.stdev(values) / len(values) ** 0.5 if len(values) > 1 else 0.0
    return m, se


def traces_table(rows):
    """Paired deltas per source trace (window file prefix before "-w")."""
    per = defaultdict(list)
    for r in rows:
        per[(r["window"].split("-w")[0], r["budget_gib"], r["step_time_scale"])].append(r)
    print("| trace | KV budget/rank | step-time scale | runs | packed: time KV-limited | "
          "packed TTFT mean | Δ TTFT mean | Δ TTFT p90 | per-window range |")
    print("|" + "---|" * 9)
    for (trace, budget, scale), runs in sorted(per.items()):
        rel = lambda pct: [100 * (r["ideal_shared_bytes"]["ttft_s"][pct]  # noqa: E731
                                  / r["packed"]["ttft_s"][pct] - 1) for r in runs]
        by_window = defaultdict(list)
        for r, d in zip(runs, rel("mean")):
            by_window[r["window"]].append(d)
        means = [statistics.fmean(v) for v in by_window.values()]
        kv = statistics.fmean(r["packed"]["admission_stop_time_fraction"].get("kv", 0)
                              for r in runs)
        m, se = mean_se(rel("mean"))
        m90, se90 = mean_se(rel("p90"))
        print(f"| {trace} | {budget:g} GiB | {scale:g}× | {len(runs)} | {100 * kv:.0f}% | "
              f"{statistics.fmean(r['packed']['ttft_s']['mean'] for r in runs):.2f} s | "
              f"{m:+.1f}% ± {se:.1f} | {m90:+.1f}% ± {se90:.1f} | "
              f"{min(means):+.1f}% … {max(means):+.1f}% |")


def windows_table(rows):
    """Per-window mean of paired deltas, then the spread across windows."""
    per = defaultdict(lambda: defaultdict(list))
    for r in rows:
        per[(r["budget_gib"], r["step_time_scale"])][r["window"]].append(r)
    print("| KV budget/rank | step-time scale | windows | packed: time KV-limited | "
          "Δ TTFT mean (across windows) | window min … max | Δ TTFT p90 (across windows) |")
    print("|" + "---|" * 7)
    for (budget, scale), windows in sorted(per.items()):
        means, p90s, kv, kv_max = [], [], [], []
        for runs in windows.values():
            means.append(statistics.fmean(
                100 * (r["ideal_shared_bytes"]["ttft_s"]["mean"]
                       / r["packed"]["ttft_s"]["mean"] - 1) for r in runs))
            p90s.append(statistics.fmean(
                100 * (r["ideal_shared_bytes"]["ttft_s"]["p90"]
                       / r["packed"]["ttft_s"]["p90"] - 1) for r in runs))
            kv.append(statistics.fmean(
                r["packed"]["admission_stop_time_fraction"].get("kv", 0) for r in runs))
            kv_max.append(statistics.fmean(
                r["packed"].get("kv_limited_max", 0) for r in runs))
        m, se = mean_se(means)
        m90, se90 = mean_se(p90s)
        kv_text = f"{100 * statistics.fmean(kv):.0f}%"
        if "kv_limited_max" in next(iter(windows.values()))[0]["packed"]:
            kv_text += f" (busier engine {100 * statistics.fmean(kv_max):.0f}%)"
        print(f"| {budget:g} GiB | {scale:g}× | {len(windows)} | "
              f"{kv_text} | {m:+.1f}% ± {se:.1f} | "
              f"{min(means):+.1f}% … {max(means):+.1f}% | {m90:+.1f}% ± {se90:.1f} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--by-window", action="store_true",
                        help="aggregate seeds within each window, then across windows")
    parser.add_argument("--by-trace", action="store_true",
                        help="group windows by source trace (control traces)")
    args = parser.parse_args()
    with args.results.open() as lines:
        rows = pool_dp([json.loads(line) for line in lines])
    if any("dp_size" in r for r in rows):
        print(f"DP={rows[0]['dp_size']}: each run pools both DP engines' requests; "
              "KV-limited time is the mean over engines.\n")
    if args.by_window:
        windows_table(rows)
        return
    if args.by_trace:
        traces_table(rows)
        return
    groups = defaultdict(list)
    for r in rows:
        groups[(r["budget_gib"], r["step_time_scale"], r["ideal_ckpt_tokens"])].append(r)

    print("| KV budget/rank | step-time scale | runs | packed: time KV-limited | "
          "packed: KV-blocked decisions | median shortfall vs ideal saving (MiB) | "
          "packed TTFT mean | Δ TTFT mean | Δ TTFT p90 | Δ TTFT p99 | Δ preemptions |")
    print("|" + "---|" * 11)
    for (budget, scale, _), runs in sorted(groups.items()):
        P = [r["packed"] for r in runs]
        I = [r["ideal_shared_bytes"] for r in runs]
        def rel(stat):
            return mean_se([100 * (i["ttft_s"][stat] / p["ttft_s"][stat] - 1)
                            for p, i in zip(P, I)])
        blocked = statistics.fmean(p["kv_blocked_decisions"] for p in P)
        fs = [f for p in P for f in fixed_state(p)]
        gap = (f"{statistics.median(f['median_shortfall_mib'] for f in fs):.1f} vs "
               f"{statistics.median(f['median_ideal_saving_mib'] for f in fs):.0f}"
               if fs else "–")
        dp = mean_se([i["preemptions"] - p["preemptions"] for p, i in zip(P, I)])
        cells = [f"{budget:g} GiB", f"{scale:g}×", str(len(runs)), kv_cell(P),
                 f"{blocked:.0f}", gap,
                 f"{statistics.fmean(p['ttft_s']['mean'] for p in P):.2f} s"]
        for stat in ("mean", "p90", "p99"):
            m, se = rel(stat)
            cells.append(f"{m:+.1f}% ± {se:.1f}")
        cells.append(f"{dp[0]:+.1f} ± {dp[1]:.1f}")
        print("| " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
