"""Step-level scheduler simulator for hybrid full-attention + GDN KV layouts.

Models a single vLLM-v1-style engine: FCFS admission after running requests,
chunked prefill under a token budget, a max_num_seqs cap, recompute preemption
from the tail of the running list, and an LRU prefix cache whose evictable
entries count as free capacity. Two layouts share the same byte budget:

  packed              one pool of fixed slots. Attention blocks hold
                      `block_tokens` tokens, chosen so a slot covers a GDN
                      state; states are padded to the slot.
  ideal_shared_bytes  every allocation is charged its own aligned bytes:
                      16-token attention blocks, unpadded states, free compaction.

GDN states follow vLLM's sparse retention (`prefix_cache_retention_interval=0`):
one live state per running request, a new state block whenever a chunk crosses
a `ckpt_tokens` boundary (the old one is released next step), prefill chunks
split at boundaries, and prefill chunks stop at the shared-prefix junction, each prefill
chunk writes an internal checkpoint at the last boundary strictly below its end
(an extra block), and a chunk ending on a boundary keeps its end state cached. Both layouts use the same
`ckpt_tokens`, so the comparison isolates allocation granularity. See README.
"""
import argparse
import json
import math
import random
import statistics
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path

from trace_stats import qwen3_next_block_tokens

HASH_BLOCK = 16
GIB = 1 << 30


@dataclass(frozen=True)
class Layout:
    name: str
    block_tokens: int     # tokens per attention block
    attn_cost: int        # pool units per attention block (all attention layers)
    state_cost: int       # pool units per GDN state (all GDN layers)
    capacity: int         # pool units available after the null block
    unit_bytes: int
    ckpt_tokens: int


def build_layouts(model, budget_bytes, ckpt_tokens=None):
    geo = qwen3_next_block_tokens(model["tp"], model["kernel_block_multiple"])
    attn_layers, gdn_layers, per_group = (
        model["attn_layers"], model["gdn_layers"], model["group_layers"])
    if attn_layers % per_group or gdn_layers % per_group:
        raise ValueError("layer counts must be multiples of group_layers")
    block_tokens = geo["block_tokens"]
    page = block_tokens * geo["attn_bytes_per_token"]
    slot = per_group * page
    ckpt = ckpt_tokens or block_tokens
    packed = Layout(
        "packed", block_tokens, attn_layers // per_group, gdn_layers // per_group,
        budget_bytes // slot - 1, slot, block_tokens)
    ideal = Layout(
        "ideal_shared_bytes", HASH_BLOCK,
        attn_layers * HASH_BLOCK * geo["attn_bytes_per_token"],
        gdn_layers * geo["state_bytes"],
        budget_bytes - slot, 1, ckpt)
    return geo, packed, ideal


class Pool:
    """Capacity ledger with an LRU of evictable cached entries."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.live = 0                 # referenced or private allocations
        self.evictable = 0            # cached entries with no reference
        self.items = {}               # key -> [cost, refcnt]
        self.lru = OrderedDict()      # evictable keys, oldest first
        self.evictions = 0

    def available(self):
        return self.capacity - self.live

    def _make_room(self):
        while self.live + self.evictable > self.capacity:
            key, _ = self.lru.popitem(last=False)
            self.evictable -= self.items.pop(key)[0]
            self.evictions += 1

    def alloc(self, cost):
        if cost > self.available():
            raise RuntimeError("allocation exceeds available capacity")
        self.live += cost
        self._make_room()

    def free(self, cost):
        self.live -= cost

    def pin(self, key):
        item = self.items[key]
        if item[1] == 0:
            del self.lru[key]
            self.evictable -= item[0]
            self.live += item[0]
        item[1] += 1

    def unpin(self, key):
        item = self.items[key]
        item[1] -= 1
        if item[1] == 0:
            self.live -= item[0]
            self.evictable += item[0]
            self.lru[key] = None

    def publish_live(self, key, cost):
        """Turn a private live allocation into a referenced cache entry."""
        self.items[key] = [cost, 1]

    def publish_evictable(self, key, cost):
        """Turn a private live allocation into an unreferenced cache entry."""
        self.live -= cost
        self.evictable += cost
        self.items[key] = [cost, 0]
        self.lru[key] = None


@dataclass
class Request:
    rid: str
    arrival: float
    prompt: int
    output: int
    chain: list
    measured: bool
    prefill_len: int = 0
    computed: int = 0
    generated: int = 0
    blocks: list = field(default_factory=list)   # cache key or None (private)
    has_state: bool = False
    pending: list = field(default_factory=list)  # states released next step
    junction: int = 0                            # attention-only hit end
    state_key: tuple | None = None               # cache key of the live state
    first_admit: float | None = None
    first_token: float | None = None
    finish: float | None = None
    hit_tokens: int = 0
    preemptions: int = 0

    def __post_init__(self):
        self.prefill_len = self.prompt

    @property
    def cacheable(self):
        return HASH_BLOCK * len(self.chain)


def load_requests(path, seed=0, jitter_s=0.0):
    """Read a prepared window and chain the per-block content hashes.

    A nonzero seed perturbs each arrival uniformly within +/- jitter_s.
    """
    rng = random.Random(seed)
    interned = {}
    requests = []
    with path.open() as lines:
        rows = [json.loads(line) for line in lines]
    for row in rows:
        chain, parent = [], -1
        full = row["input_length"] // HASH_BLOCK
        for block in row["hash_ids"][:full]:
            parent = interned.setdefault((parent, block), len(interned))
            chain.append(parent)
        requests.append(Request(
            rid=str(row["chat_id"]),
            arrival=float(Decimal(str(row["timestamp"])))
            + (rng.uniform(-jitter_s, jitter_s) if seed else 0.0),
            prompt=row["input_length"], output=max(1, row["output_length"]),
            chain=chain, measured=not row["warmup"]))
    requests.sort(key=lambda r: r.arrival)
    return requests


class Engine:
    def __init__(self, layout, scheduler, step_time, counterfactual=None, check=False):
        self.L = layout
        self.pool = Pool(layout.capacity)
        self.max_seqs = scheduler["max_num_seqs"]
        self.max_tokens = scheduler["max_num_batched_tokens"]
        self.watermark = int(scheduler.get("watermark", 0.0) * layout.capacity)
        self.step_ckpts = []    # checkpoint blocks written in the current step
        self.step_log = []      # (scheduled {rid: tokens}, available units after schedule)
        self.step_time = step_time
        self.counterfactual = counterfactual   # ideal Layout for fixed-state checks
        self.check = check
        self.running = []
        self.waiting = deque()
        self.now = 0.0
        self.steps = 0
        self.decisions = []
        self.preemptions = 0
        self.timeline = []      # (step start, duration, running, stop reason)
        self.stop_reason = None

    # ---- cache keys -------------------------------------------------------
    def attn_key(self, req, j):
        end = (j + 1) * self.L.block_tokens
        return ("a", req.chain[end // HASH_BLOCK - 1]) if end <= req.cacheable else None

    @staticmethod
    def ckpt_key(req, t):
        return ("s", req.chain[t // HASH_BLOCK - 1])

    # ---- prefix hits --------------------------------------------------------
    def find_hit(self, req):
        B, step = self.L.block_tokens, math.lcm(self.L.block_tokens, self.L.ckpt_tokens)
        limit = min(req.cacheable, req.prefill_len - 1)
        j = 0
        while (j + 1) * B <= limit and self.attn_key(req, j) in self.pool.items:
            j += 1
        attn = t = j * B // step * step
        while t > 0 and self.ckpt_key(req, t) not in self.pool.items:
            t -= step
        return t, attn

    def aligned_end(self, req, start, budget):
        end = start + min(req.prefill_len - start, budget) if start < req.prefill_len \
            else start + 1
        if end < req.prefill_len:
            # vLLM `_mamba_block_aligned_split`: chunks that stop before the
            # prefill end are floored to a block boundary (possibly to zero).
            C = self.L.ckpt_tokens
            aligned = end // C * C
            if aligned > start or C <= self.max_tokens:
                end = aligned
        if start < req.junction < end:
            end = req.junction
        return end

    def internal_ckpt(self, req, start, end):
        """Position of the checkpoint a prefill chunk writes inside itself, or 0.

        Mirrors MambaManager's prefill checkpoint: the last block boundary
        strictly below the chunk end, at least one block past the start.
        """
        if start >= req.prefill_len:
            return 0
        C = self.L.ckpt_tokens
        pos = (end - 1) // C * C
        if pos >= start + C and pos <= req.cacheable:
            return pos
        return 0

    # ---- demand and allocation ----------------------------------------------
    def demand_parts(self, req, end, hit_keys=(), hit_ckpt=None):
        """(new attention blocks, pinned evictable attention blocks, state units)."""
        L, items = self.L, self.pool.items
        held = len(req.blocks) + len(hit_keys)
        new_blocks = max(0, math.ceil(end / L.block_tokens) - held)
        pinned = sum(items[k][1] == 0 for k in hit_keys)
        states = 1 if not req.has_state or self.crosses(req.computed, end) else 0
        if hit_ckpt is not None and items[hit_ckpt][1] == 0:
            states += 1
        pos = self.internal_ckpt(req, req.computed, end)
        if pos and self.ckpt_key(req, pos) not in items \
                and self.ckpt_key(req, pos) not in self.step_ckpts:
            states += 1
        return new_blocks, pinned, states

    def demand(self, req, end, hit_keys=(), hit_ckpt=None):
        new_blocks, pinned, states = self.demand_parts(req, end, hit_keys, hit_ckpt)
        return (new_blocks + pinned) * self.L.attn_cost + states * self.L.state_cost

    def crosses(self, start, end):
        c = self.L.ckpt_tokens
        return start > 0 and math.ceil(end / c) > math.ceil(start / c)

    def apply(self, req, end):
        L, pool = self.L, self.pool
        # Decide the checkpoint before allocating: allocation may evict the
        # cached copy that demand() counted on.
        pos = self.internal_ckpt(req, req.computed, end)
        ckpt = self.ckpt_key(req, pos) if pos else None
        if ckpt in pool.items or ckpt in self.step_ckpts:
            ckpt = None
        if not req.has_state:
            pool.alloc(L.state_cost)
            req.has_state = True
        elif self.crosses(req.computed, end):
            pool.alloc(L.state_cost)
            req.pending.append(("pub", req.state_key) if req.state_key else None)
            req.state_key = None
        while len(req.blocks) < math.ceil(end / L.block_tokens):
            pool.alloc(L.attn_cost)
            req.blocks.append(None)
        for j, entry in enumerate(req.blocks):
            if entry is None and (j + 1) * L.block_tokens <= min(end, req.cacheable):
                key = self.attn_key(req, j)
                if key not in pool.items:
                    pool.publish_live(key, L.attn_cost)
                    req.blocks[j] = key
        if ckpt is not None:
            pool.alloc(L.state_cost)          # internal checkpoint, written this
            self.step_ckpts.append(ckpt)      # step and cached once it ends
        C = L.ckpt_tokens
        if req.computed < req.prefill_len and end % C == 0 and end <= req.cacheable:
            req.state_key = self.ckpt_key(req, end)   # the live state ends here
        req.computed = end

    def flush_pending(self, req):
        for entry in req.pending:
            if entry is None:
                self.pool.free(self.L.state_cost)
            elif entry[0] == "pub":
                self.retire_state(entry[1])
            else:
                self.pool.unpin(entry)
        req.pending = []

    def retire_state(self, key):
        """Release a private state block, caching it if it holds a checkpoint."""
        if key is None or key in self.pool.items:
            self.pool.free(self.L.state_cost)
        else:
            self.pool.publish_evictable(key, self.L.state_cost)

    def release(self, req):
        self.flush_pending(req)
        for entry in reversed(req.blocks):
            if entry is None:
                self.pool.free(self.L.attn_cost)
            else:
                self.pool.unpin(entry)
        req.blocks = []
        if req.has_state:
            self.retire_state(req.state_key)
            req.has_state = False
            req.state_key = None

    def preempt(self, req):
        self.running.remove(req)
        self.release(req)
        req.prefill_len = req.prompt + req.generated
        req.computed = 0
        req.preemptions += 1
        self.preemptions += 1
        self.waiting.appendleft(req)

    # ---- fixed-state counterfactual --------------------------------------------
    def ideal_fit(self, req, end, hit_keys, hit_ckpt):
        """Would the same live state and demand fit the ideal layout?"""
        I, B = self.counterfactual, self.L.block_tokens
        full_block = B // HASH_BLOCK * I.attn_cost
        live = states = 0
        for key, (_, ref) in self.pool.items.items():
            if ref > 0:
                if key[0] == "a":
                    live += full_block
                else:
                    states += 1
        for r in self.running:
            for j, entry in enumerate(r.blocks):
                if entry is None:
                    tokens = min(B, r.computed - j * B)
                    live += math.ceil(tokens / HASH_BLOCK) * I.attn_cost
            states += r.has_state + sum(e is None or e[0] == "pub" for e in r.pending)
        live += states * I.state_cost
        new_blocks, pinned, need_states = self.demand_parts(req, end, hit_keys, hit_ckpt)
        hit = req.computed
        need = (math.ceil(end / HASH_BLOCK) - hit // HASH_BLOCK) * I.attn_cost
        need += pinned * full_block + need_states * I.state_cost
        return live + need <= I.capacity, {
            "packed_live_bytes": self.pool.live * self.L.unit_bytes,
            "ideal_live_bytes": live, "ideal_need_bytes": need,
            "packed_need_bytes": (new_blocks + pinned) * self.L.attn_cost * self.L.unit_bytes
            + need_states * self.L.state_cost * self.L.unit_bytes,
            "packed_available_bytes": self.pool.available() * self.L.unit_bytes,
            "ideal_capacity_bytes": I.capacity}

    # ---- one engine step ------------------------------------------------------
    def schedule(self):
        for req in self.running:
            self.flush_pending(req)
        budget, scheduled, preempted = self.max_tokens, [], False
        for req in list(self.running):
            if req not in self.running or budget == 0:
                continue
            is_prefill = req.computed < req.prefill_len
            end = self.aligned_end(req, req.computed, budget)
            if end <= req.computed:
                continue
            while self.demand(req, end) > self.pool.available():
                victim = self.running[-1]
                self.preempt(victim)
                preempted = True
                if victim is req:
                    break
            if req not in self.running:
                continue
            scheduled.append((req, end - req.computed, is_prefill))
            budget -= end - req.computed
            self.apply(req, end)

        C = self.L.ckpt_tokens
        self.stop_reason = ("preempted" if preempted else "empty" if not self.waiting
                            else "budget" if budget == 0 else "seqs"
                            if len(self.running) >= self.max_seqs else None)
        while (not preempted and self.waiting and budget > 0
               and len(self.running) < self.max_seqs):
            req = self.waiting[0]
            hit, attn_hit = self.find_hit(req)
            hit_keys = [self.attn_key(req, j) for j in range(hit // self.L.block_tokens)]
            hit_ckpt = self.ckpt_key(req, hit) if hit else None
            req.junction = attn_hit if attn_hit > hit else 0
            req.computed = hit
            end = self.aligned_end(req, hit, budget)
            if end <= hit:
                req.computed = 0
                self.stop_reason = "budget"
                break
            need = self.demand(req, end, hit_keys, hit_ckpt)
            fits = need + self.watermark <= self.pool.available()
            if req.measured:
                record = {"t": round(self.now, 6), "rid": req.rid, "fits": fits,
                          "need": need, "available": self.pool.available()}
                if not fits and self.counterfactual:
                    record["ideal_fits"], record["bytes"] = self.ideal_fit(
                        req, end, hit_keys, hit_ckpt)
                self.decisions.append(record)
            if not fits:
                self.stop_reason = "kv"
                req.computed = 0
                if not self.running:
                    raise RuntimeError(f"request {req.rid} cannot fit an empty pool")
                break
            self.waiting.popleft()
            for key in hit_keys:
                self.pool.pin(key)
            req.blocks = list(hit_keys)
            if hit_ckpt is not None:
                self.pool.pin(hit_ckpt)
                req.pending.append(hit_ckpt)
            if req.first_admit is None:
                req.first_admit = self.now
                req.hit_tokens = hit
            self.running.append(req)
            scheduled.append((req, end - hit, True))
            budget -= end - hit
            self.apply(req, end)
        if self.stop_reason is None:
            self.stop_reason = ("empty" if not self.waiting else "budget" if budget == 0
                                else "seqs")
        return scheduled

    def duration(self, scheduled):
        s = self.step_time
        prefill = sum(n for _, n, is_prefill in scheduled if is_prefill)
        decode = sum(1 for _, _, is_prefill in scheduled if not is_prefill)
        context = sum(r.computed for r in self.running)
        return s["scale"] * (s["base_s"] + s["per_prefill_token_s"] * prefill
                             + s["per_decode_seq_s"] * decode
                             + s["per_context_token_s"] * context)

    def run(self, requests):
        pending = deque(requests)
        done = []
        while pending or self.waiting or self.running:
            while pending and pending[0].arrival <= self.now:
                self.waiting.append(pending.popleft())
            if not self.waiting and not self.running:
                self.now = pending[0].arrival
                continue
            scheduled = self.schedule()
            if not scheduled:
                if pending:
                    self.now = max(self.now, pending[0].arrival)
                    continue
                raise RuntimeError("no progress with requests outstanding")
            self.step_log.append(({r.rid: n for r, n, _ in scheduled},
                                  self.pool.available()))
            dt = self.duration(scheduled)
            self.timeline.append((self.now, dt, len(self.running), self.stop_reason))
            self.now += dt
            self.steps += 1
            for key in self.step_ckpts:
                self.pool.publish_evictable(key, self.L.state_cost)
            self.step_ckpts = []
            for req, _, _ in scheduled:
                if req.computed >= req.prefill_len:
                    req.generated += 1
                    if req.first_token is None:
                        req.first_token = self.now
                    if req.generated >= req.output:
                        req.finish = self.now
                        self.running.remove(req)
                        self.release(req)
                        done.append(req)
            if self.check:
                self.verify()
        return done

    def verify(self):
        pool = self.pool
        private = sum(e is None for r in self.running for e in r.blocks)
        pinned = sum(c for c, ref in pool.items.values() if ref > 0)
        states = sum(r.has_state + sum(e is None or e[0] == "pub" for e in r.pending)
                     for r in self.running)
        states += len(self.step_ckpts)
        expect = private * self.L.attn_cost + pinned + states * self.L.state_cost
        assert pool.live == expect, (pool.live, expect)
        assert pool.live + pool.evictable <= pool.capacity
        assert pool.evictable == sum(c for c, ref in pool.items.values() if ref == 0)


def pct(values, p):
    values = sorted(values)
    return values[min(len(values) - 1, int(p * len(values)))] if values else None


def timeline_stats(timeline, start, end):
    """Time-weighted concurrency and why admission stopped, over [start, end)."""
    total = running = 0.0
    reasons = {}
    peak = 0
    for t, dt, n, reason in timeline:
        if t < start or t >= end:
            continue
        total += dt
        running += dt * n
        peak = max(peak, n)
        reasons[reason] = reasons.get(reason, 0.0) + dt
    return {
        "mean_running": round(running / total, 2) if total else None,
        "peak_running": peak,
        "admission_stop_time_fraction": {
            k: round(v / total, 3) for k, v in sorted(reasons.items())},
    }


def summarize(engine, done):
    measured = [r for r in done if r.measured]
    window_start = min(r.arrival for r in measured)
    ttft = [r.first_token - r.arrival for r in measured]
    queue = [r.first_admit - r.arrival for r in measured]
    e2e = [r.finish - r.arrival for r in measured]
    prompt = sum(r.prompt for r in measured)
    blocked = [d for d in engine.decisions if not d["fits"]]
    out = {
        "layout": engine.L.name,
        "capacity_units": engine.L.capacity,
        "unit_bytes": engine.L.unit_bytes,
        "measured_requests": len(measured),
        "steps": engine.steps,
        "makespan_s": round(max(r.finish for r in measured) - window_start, 3),
        "ttft_s": {k: round(v, 4) for k, v in zip(
            ("mean", "p50", "p90", "p99"),
            (statistics.fmean(ttft), pct(ttft, .5), pct(ttft, .9), pct(ttft, .99)))},
        "queue_s": {k: round(v, 4) for k, v in zip(
            ("mean", "p90", "p99"),
            (statistics.fmean(queue), pct(queue, .9), pct(queue, .99)))},
        "e2e_p50_p99_s": [round(pct(e2e, .5), 4), round(pct(e2e, .99), 4)],
        "admission_decisions": len(engine.decisions),
        "kv_blocked_decisions": len(blocked),
        "kv_blocked_requests": len({d["rid"] for d in blocked}),
        "preemptions": engine.preemptions,
        "prefix_hit_token_fraction": round(sum(r.hit_tokens for r in measured) / prompt, 4),
        **timeline_stats(engine.timeline, window_start,
                         max(r.finish for r in measured)),
        "evictions": engine.pool.evictions,
    }
    if engine.counterfactual and blocked:
        rec = [d for d in blocked if d.get("ideal_fits")]
        out["fixed_state_ideal"] = {
            "recoverable_decisions": len(rec),
            "recoverable_requests": len({d["rid"] for d in rec}),
            "recovery_rate": round(len(rec) / len(blocked), 4),
            "median_shortfall_mib": round(statistics.median(
                (d["bytes"]["packed_need_bytes"] - d["bytes"]["packed_available_bytes"])
                / 2**20 for d in blocked), 2),
            "median_ideal_saving_mib": round(statistics.median(
                (d["bytes"]["packed_live_bytes"] + d["bytes"]["packed_need_bytes"]
                 - d["bytes"]["ideal_live_bytes"] - d["bytes"]["ideal_need_bytes"])
                / 2**20 for d in blocked), 2),
            "mean_packed_to_ideal_live_ratio": round(statistics.fmean(
                d["bytes"]["packed_live_bytes"] / d["bytes"]["ideal_live_bytes"]
                for d in blocked if d["bytes"]["ideal_live_bytes"]), 4),
        }
    return out


def run_once(config, requests_path, budget_gib, scale, ckpt, seed=0):
    budget = int(budget_gib * GIB)
    geo, packed, ideal = build_layouts(config["model"], budget, ckpt)
    step = dict(config["step_time"], scale=scale)
    results = {}
    for layout, cf in ((packed, ideal), (ideal, None)):
        engine = Engine(layout, config["scheduler"], step, counterfactual=cf,
                        check=config.get("check", False))
        done = engine.run(load_requests(requests_path, seed, config.get("jitter_s", 0.0)))
        results[layout.name] = summarize(engine, done)
    return {"window": requests_path.stem, "budget_gib": budget_gib, "step_time_scale": scale, "seed": seed,
            "ideal_ckpt_tokens": ideal.ckpt_tokens, "geometry": geo, **results}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path)
    parser.add_argument("requests", type=Path, nargs="+", help="prepared window JSONL")
    parser.add_argument("--check", action="store_true", help="verify ledger every step")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    config["check"] = args.check
    sweep = config["sweep"]
    for requests, budget in ((r, b) for r in args.requests for b in sweep["budget_gib"]):
        for scale in sweep["step_time_scale"]:
            for ckpt in sweep.get("ideal_ckpt_tokens", [None]):
                for seed in range(sweep.get("seeds", 1)):
                    print(json.dumps(run_once(config, requests, budget, scale,
                                              ckpt, seed)), flush=True)


if __name__ == "__main__":
    main()
