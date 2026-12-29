"""Tabulate validate_upstream.py reports (simulator vs vLLM scheduler)."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    args = parser.parse_args()
    print("| model config | vLLM | retention | window | KV budget/rank | vLLM TTFT mean | simulator | "
          "error mean / p90 / p99 | median per-request \\|Δ TTFT\\| | "
          "requests with equal prefix hit | steps with identical schedule and free blocks |")
    print("|" + "---|" * 11)
    reports = [json.loads(p.read_text()) for p in args.reports]
    reports.sort(key=lambda r: (r.get("config", ""), r.get("vllm_revision", "e5515106"),
                                r.get("retention", ""), r["window"], r["budget_gib"],
                                r.get("step_time_scale", 1.0), r.get("dp_rank", -1)))
    for r in reports:
        u, s = r["ttft_upstream"], r["ttft_sim"]
        err = " / ".join(f"{100 * (s[k] / u[k] - 1):+.1f}%" for k in ("mean", "p90", "p99"))
        window = r["window"].removesuffix(".jsonl")
        if "dp_rank" in r:
            window += f", DP rank {r['dp_rank']}/{r['dp_size']}"
        if r.get("step_time_scale", 1.0) != 1.0:
            window += f", {r['step_time_scale']:g}× step time"
        print(f"| {r.get('config', '')} | {r.get('vllm_revision', 'e5515106')} | "
              f"{r.get('retention', '')} | {window} | {r['budget_gib']:g} GiB | "
              f"{u['mean']:.3f} s | {s['mean']:.3f} s | {err} | "
              f"{1000 * r['abs_ttft_diff_p50_p90_max_s'][0]:.0f} ms | "
              f"{r['requests_same_hit']}/{r['requests']} | "
              f"{r['identical_schedule_and_free_steps']}/{r['steps_compared']} |")


if __name__ == "__main__":
    main()
