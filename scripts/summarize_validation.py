"""Tabulate validate_upstream.py reports (simulator vs vLLM scheduler)."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    args = parser.parse_args()
    print("| window | KV budget/rank | vLLM TTFT mean | simulator | error mean / p90 / p99 | "
          "median per-request \\|Δ TTFT\\| | requests with equal prefix hit | "
          "steps with identical schedule and free blocks |")
    print("|" + "---|" * 8)
    for path in sorted(args.reports):
        r = json.loads(path.read_text())
        u, s = r["ttft_upstream"], r["ttft_sim"]
        err = " / ".join(f"{100 * (s[k] / u[k] - 1):+.1f}%" for k in ("mean", "p90", "p99"))
        print(f"| {r['window'].removesuffix('.jsonl')} | {r['budget_gib']:g} GiB | "
              f"{u['mean']:.3f} s | {s['mean']:.3f} s | {err} | "
              f"{1000 * r['abs_ttft_diff_p50_p90_max_s'][0]:.0f} ms | "
              f"{r['requests_same_hit']}/{r['requests']} | "
              f"{r['identical_schedule_and_free_steps']}/{r['steps_compared']} |")


if __name__ == "__main__":
    main()
