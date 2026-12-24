"""Extract the RFC workload, retaining the original Bailian fields."""
import argparse
import hashlib
import json
from decimal import Decimal
from pathlib import Path

TRACE_SHA256 = "68e3f98e2d601d60d0abf4b89bc8a3654372abab7b1cde6373a13d0054379d59"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("window", type=Path)
    args = parser.parse_args()
    if args.source.resolve() == args.window.resolve():
        parser.error("source and window must be different files")

    with args.source.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    if digest != TRACE_SHA256:
        parser.error(f"unexpected Trace B SHA-256: {digest}")

    start, end, warmup = map(Decimal, ("3713.948", "3723.948", "3711.948"))
    rows = []
    with args.source.open() as source:
        for line_number, line in enumerate(source, 1):
            row = json.loads(line)
            timestamp = Decimal(str(row["timestamp"]))
            if warmup <= timestamp < end:
                row["source_line"] = line_number
                row["warmup"] = timestamp < start
                rows.append(row)
    rows.sort(key=lambda row: (row["timestamp"], row["source_line"]))
    measured = sum(not row["warmup"] for row in rows)
    if measured != 385:
        parser.error(f"expected 385 measured requests, found {measured}")

    args.window.parent.mkdir(parents=True, exist_ok=True)
    with args.window.open("w") as window:
        for row in rows:
            window.write(json.dumps(row, separators=(",", ":")) + "\n")
    print(json.dumps({
        "source_sha256": digest,
        "warmup_start_s": str(warmup),
        "measurement_start_s": str(start),
        "measurement_end_exclusive_s": str(end),
        "warmup_requests": len(rows) - measured,
        "measured_requests": measured,
    }, indent=2))


if __name__ == "__main__":
    main()
