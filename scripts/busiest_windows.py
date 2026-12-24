"""Write the k busiest non-overlapping windows of a Bailian trace, with warm-up."""
import argparse
import bisect
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--window", type=float, default=10.0)
    parser.add_argument("--warmup", type=float, default=2.0)
    parser.add_argument("--label", default="traceB", help="file name prefix")
    args = parser.parse_args()
    with args.trace.open() as lines:
        rows = [json.loads(line) for line in lines]
    rows.sort(key=lambda r: r["timestamp"])
    times = [r["timestamp"] for r in rows]
    counts = sorted(((bisect.bisect_left(times, t + args.window) - i, t)
                     for i, t in enumerate(times)), reverse=True)
    chosen = []
    for count, start in counts:
        if all(abs(start - s) >= args.window + args.warmup for _, s in chosen):
            chosen.append((count, start))
        if len(chosen) == args.k:
            break
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for rank, (count, start) in enumerate(chosen, 1):
        path = args.out_dir / f"{args.label}-w{rank}-{start:.3f}.jsonl"
        with path.open("w") as out:
            for r in rows:
                if start - args.warmup <= r["timestamp"] < start + args.window:
                    out.write(json.dumps(dict(r, warmup=r["timestamp"] < start),
                                         separators=(",", ":")) + "\n")
        print(json.dumps({"window": path.name, "start_s": start, "requests": count}))


if __name__ == "__main__":
    main()
