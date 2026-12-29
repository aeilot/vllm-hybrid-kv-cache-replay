"""Figures for the packed vs ideal results (five busiest Trace B windows).

Needs matplotlib, unlike the other scripts:

  python3 scripts/plot_results.py results/figures
"""
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize_sim import fixed_state, pool_dp  # noqa: E402

RESULTS = Path(__file__).resolve().parent.parent / "results"

# Reference palette (light mode): surface, ink, and the first categorical slots.
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
BLUE, ORANGE = "#2a78d6", "#eb6834"
SCALE_COLOR = {1.0: BLUE, 2.0: ORANGE}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": GRID,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False,
})


def aggregate(key):
    """Per (budget, step scale): window-mean Δ mean TTFT, its range, KV-limited time, byte ratio."""
    per = defaultdict(lambda: defaultdict(list))
    rows = pool_dp([json.loads(line) for line in (RESULTS / f"{key}-traceB-windows.jsonl").open()])
    for r in rows:   # DP runs are pooled across engines first
        per[(r["budget_gib"], r["step_time_scale"])][r["window"]].append(r)
    out = {}
    for cell, windows in sorted(per.items()):
        delta = [statistics.fmean(100 * (r["ideal_shared_bytes"]["ttft_s"]["mean"]
                                         / r["packed"]["ttft_s"]["mean"] - 1) for r in runs)
                 for runs in windows.values()]
        kv = [statistics.fmean(r["packed"]["admission_stop_time_fraction"].get("kv", 0)
                               for r in runs) for runs in windows.values()]
        ratio = [f["mean_packed_to_ideal_live_ratio"]
                 for runs in windows.values() for r in runs for f in fixed_state(r["packed"])]
        out[cell] = {"delta": statistics.fmean(delta), "lo": min(delta), "hi": max(delta),
                     "kv": 100 * statistics.fmean(kv),
                     "ratio": statistics.fmean(ratio) if ratio else None}
    return out


LAYOUTS = [  # (results key, label), ordered by packed byte waste
    ("gpt-oss-120b", "gpt-oss-120b (control)"),
    ("dsv4-like", "Two-group illustration"),
    ("gemma3-27b", "Gemma 3 27B"),
    ("dsv41-flash-a3", "DeepSeek-V4.1-Flash A3"),
    ("qwen3-next", "Qwen3-Next-80B-A3B"),
    ("dsv41-flash-a5", "DeepSeek-V4.1-Flash A5"),
]


def byte_ratio(agg):
    vals = [c["ratio"] for c in agg.values() if c["ratio"]]
    return statistics.fmean(vals) if vals else 1.0


def fig_overview(path):
    data = {key: aggregate(key) for key, _ in LAYOUTS}
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.2), sharex=True, sharey=True)
    for ax, (key, label) in zip(axes.flat, LAYOUTS):
        agg = data[key]
        for scale, color in SCALE_COLOR.items():
            pts = [(c["kv"], c["delta"], c["lo"], c["hi"]) for (b, s), c in agg.items() if s == scale]
            if not pts:
                continue
            x, y, lo, hi = zip(*pts)
            ax.vlines(x, lo, hi, color=color, alpha=0.35, linewidth=2)
            ax.scatter(x, y, s=46, color=color, edgecolor=SURFACE, linewidth=1.5, zorder=3,
                       label=f"{scale:g}× step time")
        ax.axhline(0, color=MUTED, linewidth=1)
        ax.set_title(label)
        ax.text(0.03, 0.05, f"bytes ×{byte_ratio(agg):.2f}", transform=ax.transAxes,
                ha="left", va="bottom", color=INK2, fontsize=9.5)
    for ax in axes[-1]:
        ax.set_xlabel("packed: time admission is KV-limited (%)")
    fig.supylabel("Δ mean TTFT, ideal vs packed (%)", color=INK2, fontsize=10, x=0.01)
    axes[0, 0].set_xlim(-3, 78)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", ncol=2, fontsize=9.5, bbox_to_anchor=(0.005, 0.9))
    fig.suptitle("Gain needs both byte waste and KV pressure", x=0.01, ha="left",
                 fontsize=12.5, fontweight="bold")
    fig.text(0.01, 0.955, "Five busiest Trace B windows, single engine, 3 seeds. One dot per KV "
             "budget: mean across windows; bar: window range.\nBytes: packed / ideal live bytes at KV-blocked decisions.", va="top",
             color=INK2, fontsize=9.5)
    fig.tight_layout(rect=(0.015, 0, 1, 0.87))
    fig.savefig(path, dpi=200)


def fig_rfc(path):
    series = [("dsv41-flash-a2", "DeepSeek-V4.1-Flash A2", BLUE),
              ("qwen3-next-dp2", "Qwen3-Next", ORANGE)]
    data = {key: aggregate(key) for key, _, _ in series}
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), sharex=True, sharey="row")
    for col, scale in enumerate((1.0, 2.0)):
        top, bottom = axes[0, col], axes[1, col]
        for key, label, color in series:
            cells = sorted((b, c) for (b, s), c in data[key].items() if s == scale and b != 1.5)
            b = [x for x, _ in cells]
            top.fill_between(b, [c["lo"] for _, c in cells], [c["hi"] for _, c in cells],
                             color=color, alpha=0.12, linewidth=0)
            top.plot(b, [c["delta"] for _, c in cells], color=color, linewidth=2, marker="o",
                     markersize=6, markeredgecolor=SURFACE, label=label)
            bottom.plot(b, [c["kv"] for _, c in cells], color=color, linewidth=2, marker="o",
                        markersize=6, markeredgecolor=SURFACE, label=label)
        for ax in (top, bottom):
            ax.axvline(1.49, color=MUTED, linewidth=1, linestyle=(0, (3, 3)))
        top.axhline(0, color=MUTED, linewidth=1)
        bottom.text(1.53, 0.97, "RFC budget 1.49 GiB", transform=bottom.get_xaxis_transform(),
                    va="top", fontsize=8.5, color=INK2)
        top.set_title(f"{scale:g}× step time: Δ mean TTFT, ideal vs packed")
        bottom.set_title(f"{scale:g}× step time: KV-limited time, mean of engines")
        bottom.set_xlabel("KV cache budget per rank (GiB)")
    axes[0, 0].set_ylabel("Δ mean TTFT (%)")
    axes[1, 0].set_ylabel("time KV-limited (%)")
    axes[0, 0].legend(loc="lower right", fontsize=9)
    fig.suptitle("RFC setup (DP=2, trace_row_id % 2): the answer turns on step time",
                 x=0.01, ha="left", fontsize=12.5, fontweight="bold")
    fig.text(0.01, 0.935, "Five busiest Trace B windows, each DP engine replayed separately, "
             "3 seeds. TTFT pools both engines' requests. Band: range across windows.",
             color=INK2, fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.935))
    fig.savefig(path, dpi=200)


def fig_waste(path):
    rows = [(label, byte_ratio(aggregate(key))) for key, label in LAYOUTS]
    rows.append(("DeepSeek-V4.1-Flash A2 (DP=2)", byte_ratio(aggregate("dsv41-flash-a2"))))
    rows.sort(key=lambda r: r[1])
    fig, ax = plt.subplots(figsize=(8, 3.6))
    labels, ratios = zip(*rows)
    waste = [100 * (1 - 1 / r) for r in ratios]
    ax.barh(labels, waste, color=BLUE, height=0.6)
    for y, (w, r) in enumerate(zip(waste, ratios)):
        ax.text(w + 0.8, y, f"{w:.0f}%  (×{r:.2f})", va="center", fontsize=9, color=INK)
    ax.set_xlim(0, 60)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("packed live bytes the ideal pool would not need (%)")
    ax.set_title("Packed byte waste at KV-blocked admission decisions", fontsize=12, x=-0.42)
    fig.tight_layout()
    fig.savefig(path, dpi=200)


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else RESULTS / "figures")
    out.mkdir(parents=True, exist_ok=True)
    fig_overview(out / "overview.png")
    fig_rfc(out / "rfc-dp2.png")
    fig_waste(out / "byte-waste.png")


if __name__ == "__main__":
    main()
