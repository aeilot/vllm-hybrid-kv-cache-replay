"""Tabulate paired packed vs ideal results from simulate.py output."""
import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path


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
        means, p90s, kv = [], [], []
        for runs in windows.values():
            means.append(statistics.fmean(
                100 * (r["ideal_shared_bytes"]["ttft_s"]["mean"]
                       / r["packed"]["ttft_s"]["mean"] - 1) for r in runs))
            p90s.append(statistics.fmean(
                100 * (r["ideal_shared_bytes"]["ttft_s"]["p90"]
                       / r["packed"]["ttft_s"]["p90"] - 1) for r in runs))
            kv.append(statistics.fmean(
                r["packed"]["admission_stop_time_fraction"].get("kv", 0) for r in runs))
        m, se = mean_se(means)
        m90, se90 = mean_se(p90s)
        print(f"| {budget:g} GiB | {scale:g}× | {len(windows)} | "
              f"{100 * statistics.fmean(kv):.0f}% | {m:+.1f}% ± {se:.1f} | "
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
        rows = [json.loads(line) for line in lines]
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
        def rel(key, pct):
            return mean_se([100 * (i["ttft_s"][pct] / p["ttft_s"][pct] - 1)
                            for p, i in zip(P, I)])
        kv = statistics.fmean(p["admission_stop_time_fraction"].get("kv", 0) for p in P)
        blocked = statistics.fmean(p["kv_blocked_decisions"] for p in P)
        fs = [p["fixed_state_ideal"] for p in P if "fixed_state_ideal" in p]
        gap = (f"{statistics.median(f['median_shortfall_mib'] for f in fs):.1f} vs "
               f"{statistics.median(f['median_ideal_saving_mib'] for f in fs):.0f}"
               if fs else "–")
        dp = mean_se([i["preemptions"] - p["preemptions"] for p, i in zip(P, I)])
        cells = [f"{budget:g} GiB", f"{scale:g}×", str(len(runs)), f"{100 * kv:.0f}%",
                 f"{blocked:.0f}", gap,
                 f"{statistics.fmean(p['ttft_s']['mean'] for p in P):.2f} s"]
        for pct in ("mean", "p90", "p99"):
            m, se = rel("ttft_s", pct)
            cells.append(f"{m:+.1f}% ± {se:.1f}")
        cells.append(f"{dp[0]:+.1f} ± {dp[1]:.1f}")
        print("| " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
