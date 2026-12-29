"""Step-level scheduler simulator for hybrid KV layouts in vLLM v1.

Models one engine: FCFS admission after running requests, chunked prefill under
a token budget, a max_num_seqs cap, recompute preemption from the tail of the
running list, the full-sequence admission gate (`scheduler_reserve_full_isl`),
and an LRU prefix cache whose evictable entries count as free capacity.

KV groups can be full attention, sliding window (SWA) and GDN state. Two layouts
share the same byte budget:

  packed              one pool of fixed slots sized by the widest group; every
                      group allocation takes one slot.
  ideal_shared_bytes  every allocation is charged its own bytes, with free
                      compaction (an upper bound with no relocation cost).

Group semantics follow the reference revision with default settings and were
checked against it step by step (scripts/validate_upstream.py):

- SWA: blocks that leave the window are freed at the next step; under sparse
  retention only the window tail before reachable boundaries (prompt end,
  resend point, shared-prefix junction) is cached; a hit needs the window tail
  before it; the full-sequence gate caps SWA demand at the window plus the
  in-flight tokens.
- GDN: one live state per running request; a new state block when a chunk
  crosses a block boundary (the old one is released next step); prefill chunks
  floor to block boundaries and stop at the shared-prefix junction; each prefill
  chunk writes an internal checkpoint at the last boundary strictly below its
  end; a chunk ending on a boundary keeps its end state cached.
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
    block_tokens: int     # tokens per attention / SWA block
    attn_cost: int        # pool units per full-attention block (all such groups)
    state_cost: int       # pool units per GDN state (all GDN groups)
    capacity: int         # pool units available after the null block
    unit_bytes: int
    ckpt_tokens: int
    swa_cost: int = 0     # pool units per SWA block (all SWA groups)
    swa_window: int = 0
    gdn_groups: int = 0   # GDN groups; cached states are evicted per group
    swa_costs: tuple = () # pool units per SWA group block (sums to swa_cost)
    swa_replay: bool = False   # DeepSeek-V4.1 bounded replay: SWA is not prefix
                               # cached; a hit recomputes its last window
    ring_cost: int = 0    # pool units per request for ring groups (vLLM
                          # CircularBufferManager: one block per request)


def build_layouts(model, budget_bytes, ckpt_tokens=None):
    if model.get("type", "qwen3_next") == "attention_groups":
        return build_group_layouts(model, budget_bytes)
    geo = qwen3_next_block_tokens(model["tp"], model["kernel_block_multiple"])
    attn_layers, gdn_layers, per_group = (
        model["attn_layers"], model["gdn_layers"], model["group_layers"])
    if attn_layers % per_group or gdn_layers % per_group:
        raise ValueError("layer counts must be multiples of group_layers")
    block_tokens = geo["block_tokens"]
    page = block_tokens * geo["attn_bytes_per_token"]
    slot = per_group * page
    ckpt = ckpt_tokens or block_tokens
    gdn_groups = gdn_layers // per_group
    packed = Layout(
        "packed", block_tokens, attn_layers // per_group, gdn_groups,
        budget_bytes // slot - 1, slot, block_tokens, gdn_groups=gdn_groups)
    ideal = Layout(
        "ideal_shared_bytes", HASH_BLOCK,
        attn_layers * HASH_BLOCK * geo["attn_bytes_per_token"],
        gdn_layers * geo["state_bytes"],
        budget_bytes - slot, 1, ckpt, gdn_groups=gdn_groups)
    return geo, packed, ideal


def build_group_layouts(model, budget_bytes):
    """Full-attention and SWA groups from the vLLM planner (static_layouts.py).

    `groups` lists each group's kind and page bytes per block; `stride_bytes`
    is the packed slot. Both layouts keep the planner's block size.
    """
    B, stride = model["block_tokens"], model["stride_bytes"]
    full = [g["page_bytes"] for g in model["groups"] if g["kind"] == "full"]
    swa = [g["page_bytes"] for g in model["groups"] if g["kind"] == "swa"]
    ring = [g["page_bytes"] for g in model["groups"] if g["kind"] == "ring"]
    window = model.get("sliding_window", 0)
    replay = model.get("swa_bounded_replay", False)
    packed = Layout("packed", B, len(full), 0, budget_bytes // stride - 1, stride, B,
                    swa_cost=len(swa), swa_window=window, swa_costs=(1,) * len(swa),
                    swa_replay=replay, ring_cost=len(ring))
    ideal = Layout("ideal_shared_bytes", B, sum(full), 0, budget_bytes - stride, 1, B,
                   swa_cost=sum(swa), swa_window=window, swa_costs=tuple(swa),
                   swa_replay=replay, ring_cost=sum(ring))
    geo = {"block_tokens": B, "stride_bytes": stride, "full_groups": len(full),
           "swa_groups": len(swa), "ring_groups": len(ring), "sliding_window": window,
           "packed_slot_waste": round(1 - (sum(full) + sum(swa) + sum(ring))
                                      / (stride * (len(full) + len(swa) + len(ring))), 4)}
    return geo, packed, ideal


class Pool:
    """Capacity ledger with an LRU of evictable cached entries.

    Like vLLM's block pool, a cache key can have several copies (two requests
    that compute the same block both keep theirs); a key stays hittable while
    any copy is cached. Entries are addressed by item key: the cache key for the
    first copy, ("dup", key, n) for later ones.
    """

    def __init__(self, capacity):
        self.capacity = capacity
        self.live = 0                 # referenced or private allocations
        self.evictable = 0            # cached entries with no reference
        self.items = {}               # item key -> [cost, refcnt]
        self.copies = {}              # cache key -> set of item keys
        self.lru = OrderedDict()      # evictable item keys, oldest first
        self.evictions = 0
        self._dups = 0

    def available(self):
        return self.capacity - self.live

    def has(self, key):
        return bool(self.copies.get(key))

    def resolve(self, key):
        """Item key of a cached copy of `key` (the first copy if present)."""
        copies = self.copies[key]
        return key if key in copies else min(copies, key=lambda k: k[2])

    @staticmethod
    def cache_key(item):
        return item[1] if item[0] == "dup" else item

    def _make_room(self):
        while self.live + self.evictable > self.capacity:
            item, _ = self.lru.popitem(last=False)
            self.evictable -= self.items.pop(item)[0]
            key = self.cache_key(item)
            self.copies[key].discard(item)
            if not self.copies[key]:
                del self.copies[key]
            self.evictions += 1

    def alloc(self, cost):
        if cost > self.available():
            raise RuntimeError("allocation exceeds available capacity")
        self.live += cost
        self._make_room()

    def free(self, cost):
        self.live -= cost

    def pin(self, item):
        entry = self.items[item]
        if entry[1] == 0:
            del self.lru[item]
            self.evictable -= entry[0]
            self.live += entry[0]
        entry[1] += 1

    def unpin(self, item):
        entry = self.items[item]
        entry[1] -= 1
        if entry[1] == 0:
            self.live -= entry[0]
            self.evictable += entry[0]
            self.lru[item] = None

    def _new_item(self, key):
        if key not in self.copies:
            self.copies[key] = {key} if key not in self.items else set()
            if key in self.copies[key]:
                return key
        self._dups += 1
        item = ("dup", key, self._dups)
        self.copies.setdefault(key, set()).add(item)
        return item

    def publish_live(self, key, cost):
        """Turn a private live allocation into a referenced cache entry."""
        item = self._new_item(key)
        self.items[item] = [cost, 1]
        return item

    def publish_evictable(self, key, cost):
        """Turn a private live allocation into an unreferenced cache entry."""
        item = self._new_item(key)
        self.live -= cost
        self.evictable += cost
        self.items[item] = [cost, 0]
        self.lru[item] = None
        return item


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
    swa: list = field(default_factory=list)      # cache key, None (private), False (freed)
    has_state: bool = False
    has_ring: bool = False
    pending: list = field(default_factory=list)  # states released next step
    junction: int = 0                            # attention-only hit end
    swa_anchor: int = 0                          # hit end a bounded replay rebuilds
    state_item: tuple | None = None              # cache entry holding the live state
    resume_state: object = False                 # held decode-boundary state:
                                                 # False, True (private) or an entry
    resume_ckpt: object = None                   # internal checkpoint past the
                                                 # prompt's last block (recompute)
    resume_pos: int = 0                          # token position of the held state
    first_admit: float | None = None
    first_token: float | None = None
    finish: float | None = None
    hit_tokens: int = 0
    preemptions: int = 0

    def __post_init__(self):
        self.prefill_len = self.prompt

    @property
    def cacheable(self):
        """Tokens covered by the shared prompt hash chain."""
        return HASH_BLOCK * len(self.chain)

    @property
    def hashed(self):
        """Tokens with block hashes: the prompt chain plus full blocks of this
        request's own output (only it can hit those, e.g. after preemption)."""
        return max(self.cacheable, (self.prompt + self.generated) // HASH_BLOCK * HASH_BLOCK)


def load_requests(path, seed=0, jitter_s=0.0, dp=None):
    """Read a prepared window and chain the per-block content hashes.

    A nonzero seed perturbs each arrival uniformly within +/- jitter_s.
    `dp=(size, rank)` keeps only the rows DP routing `trace_row_id % size`
    sends to `rank` (the trace row id is `chat_id`, the 0-based source line).
    """
    rng = random.Random(seed)
    interned = {}
    requests = []
    with path.open() as lines:
        rows = [json.loads(line) for line in lines]
    if dp is not None:
        rows = [row for row in rows if row["chat_id"] % dp[0] == dp[1]]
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
        retention = scheduler.get("prefix_cache_retention_interval", 0)
        if retention not in (0, None):
            raise ValueError("only sparse (0) or dense (null) retention is modeled")
        self.sparse = retention == 0
        self.has_gdn = layout.state_cost > 0
        if self.has_gdn:
            self.G = layout.gdn_groups
            assert layout.state_cost % self.G == 0
            self.gcost = layout.state_cost // self.G   # one group's state block
        self.has_swa = layout.swa_cost > 0
        if self.has_swa:
            B, W = layout.block_tokens, layout.swa_window
            self.swa_need = math.ceil((W - 1) / B)
            in_flight = scheduler.get("max_in_flight_tokens", 2 * self.max_tokens)
            self.swa_cap = math.ceil((W - 1 + in_flight) / B) + 1
        self.step_state_keys = set()   # GDN state keys registered this step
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
        if end <= req.cacheable:
            return ("a", req.chain[end // HASH_BLOCK - 1])
        return ("u", req.rid, j) if end <= req.hashed else None

    @staticmethod
    def ckpt_key(req, t):
        if t <= req.cacheable:
            return ("s", req.chain[t // HASH_BLOCK - 1])
        return ("su", req.rid, t)

    # A cached GDN state is one block per GDN group, each its own cache entry
    # (vLLM evicts them independently); a hit needs every group's block.
    def gdn_has(self, key):
        return all(self.pool.has((*key, g)) for g in range(self.G))

    def gdn_resolve(self, key):
        return tuple(self.pool.resolve((*key, g)) for g in range(self.G))

    def gdn_publish(self, key, live):
        publish = self.pool.publish_live if live else self.pool.publish_evictable
        return tuple(publish((*key, g), self.gcost) for g in range(self.G))

    # Like GDN states, each SWA group's block is its own cache entry; a hit
    # needs the block in every SWA group.
    def swa_has(self, key):
        return all(self.pool.has((*key, g)) for g in range(len(self.L.swa_costs)))

    def swa_resolve(self, key):
        return tuple(self.pool.resolve((*key, g)) for g in range(len(self.L.swa_costs)))

    def swa_publish(self, key):
        return tuple(self.pool.publish_live((*key, g), c)
                     for g, c in enumerate(self.L.swa_costs))

    def swa_release(self, entries):
        """Release SWA entries (block order) group by group, highest block
        first, like vLLM's per-group managers."""
        private = sum(e is None for e in entries)
        if private:
            self.pool.free(private * self.L.swa_cost)
        cached = [e for e in entries if e is not None and e is not False]
        for g in range(len(self.L.swa_costs) if cached else 0):
            for entry in reversed(cached):
                self.pool.unpin(entry[g])

    def swa_key(self, req, j):
        end = (j + 1) * self.L.block_tokens
        if end <= req.cacheable:
            return ("w", req.chain[end // HASH_BLOCK - 1])
        return ("wu", req.rid, j) if end <= req.hashed else None

    def swa_skip(self, tokens):
        """Leading SWA blocks no longer readable after `tokens` are computed."""
        return max(0, tokens - (self.L.swa_window - 1)) // self.L.block_tokens

    @staticmethod
    def reachable(req, unit):
        """Sparse-retention boundaries in `unit`-token blocks: resend point,
        prompt end and shared-prefix junction, each floored to the unit."""
        bounds = {(req.prompt - 1) // unit, req.prompt // unit}
        if req.junction:
            bounds.add(req.junction // unit)
        return bounds

    def swa_cached_block(self, req, j):
        """Sparse retention keeps only the window tail before reachable boundaries."""
        if self.L.swa_replay:
            return False
        if not self.sparse:
            return True
        return any(b - self.swa_need <= j < b
                   for b in self.reachable(req, self.L.block_tokens))

    def swa_hit(self, req, bound):
        """Longest hit <= bound whose window tail is cached (vLLM's SWA search)."""
        B = self.L.block_tokens
        run = 0
        for i in range(bound // B - 1, -1, -1):
            if self.swa_has(self.swa_key(req, i)):
                run += 1
                if run >= self.swa_need:
                    return (i + run) * B
            else:
                run = 0
        return run * B

    def swa_hit_keys(self, req, hit):
        B = self.L.block_tokens
        return [self.swa_resolve(self.swa_key(req, j))
                for j in range(self.swa_skip(hit), hit // B)]

    # ---- prefix hits --------------------------------------------------------
    def find_hit(self, req):
        """(hybrid hit, attention-only hit), both in tokens."""
        B = self.L.block_tokens
        step = math.lcm(B, self.L.ckpt_tokens) if self.has_gdn else B
        limit = min(req.hashed, req.prefill_len - 1)
        j = 0
        while (j + 1) * B <= limit and self.pool.has(self.attn_key(req, j)):
            j += 1
        attn = t = j * B // step * step
        if self.has_gdn:
            while t > 0 and not self.gdn_has(self.ckpt_key(req, t)):
                t -= step
        if self.has_swa and not self.L.swa_replay:
            t = self.swa_hit(req, t)
        return t, attn

    def aligned_end(self, req, start, budget):
        end = start + min(req.prefill_len - start, budget) if start < req.prefill_len \
            else start + 1
        if not self.has_gdn:
            return end
        if end < req.prefill_len:
            # vLLM `_mamba_block_aligned_split`: chunks that stop before the
            # prefill end are floored to a block boundary (possibly to zero).
            C = self.L.ckpt_tokens
            aligned = end // C * C
            if aligned > start or C <= self.max_tokens:
                end = aligned
        else:
            # The final chunk stops at the last cacheable boundary when the
            # backend cannot export the prefill checkpoint inside it.
            C = self.L.ckpt_tokens
            last_cache = (req.prefill_len - 1) // C * C
            if start < last_cache < end and not self.checkpoint_exportable(
                    req, start, end, (self.prefill_end(req) - 1) // C * C):
                end = last_cache
        if start < req.junction < end:
            end = req.junction
        return end

    @staticmethod
    def prefill_end(req):
        """vLLM's prefill end: a resumed request replays up to num_tokens - 1."""
        return max(req.prompt, req.prefill_len - 1)

    def checkpoint_exportable(self, req, start, end, pos):
        """vLLM is_mamba_prefill_checkpoint_valid (hash block = block size)."""
        C = self.L.ckpt_tokens
        return (start % C == 0 and math.ceil(end / C) - 2 >= start // C
                and start + C <= pos and start < pos < end)

    def internal_ckpt(self, req, start, end):
        """Position of the checkpoint a prefill chunk writes inside itself, or 0.

        Mirrors MambaManager's prefill checkpoint: the last block boundary
        strictly below the chunk end, at least one block past the start.
        """
        if not self.has_gdn or start >= req.prefill_len:
            return 0
        if self.sparse and end < self.prefill_end(req):
            return 0     # sparse retention reserves it only for the final chunk
        C = self.L.ckpt_tokens
        pos = (end - 1) // C * C
        if self.checkpoint_exportable(req, start, end, pos) and pos <= req.hashed:
            return pos
        return 0

    # ---- demand and allocation ----------------------------------------------
    def demand_parts(self, req, end, hit_keys=(), hit_ckpt=None, swa_keys=(),
                     cap=False):
        """(new attention blocks, pinned evictable attention blocks,
        new SWA blocks, pinned evictable SWA blocks, GDN group blocks).

        `cap` applies the full-sequence gate's SWA admission cap.
        """
        L, items = self.L, self.pool.items
        B = L.block_tokens
        held = len(req.blocks) + len(hit_keys)
        new_blocks = max(0, math.ceil(end / B) - held)
        pinned = sum(items[k][1] == 0 for k in hit_keys)
        swa_new = swa_pinned = 0
        if self.has_swa:
            required = math.ceil(end / B)
            if cap:
                required = min(required, self.swa_cap)
            # A request being admitted holds its hit's blocks (nulls included).
            anchor = max(req.computed, req.swa_anchor)
            held_swa = len(req.swa) if req.swa else (
                self.swa_skip(anchor) if self.L.swa_replay else anchor // B)
            swa_new = max(0, required - max(self.swa_skip(anchor), held_swa))
            # In pool units: the evictable group blocks a hit pins.
            swa_pinned = sum(items[i][0] for entry in swa_keys for i in entry
                             if items[i][1] == 0)
        states = 0
        if self.has_gdn:
            full = 1 if not req.has_state or self.crosses(req.computed, end) else 0
            if self.releases_resume_state(req, end):
                full -= 1       # the superseded boundary state is freed first
            if self.internal_ckpt(req, req.computed, end):
                full += 1
            states = full * self.G
            if hit_ckpt is not None:
                states += sum(items[i][1] == 0 for i in hit_ckpt)
        return new_blocks, pinned, swa_new, swa_pinned, states

    def demand(self, req, end, hit_keys=(), hit_ckpt=None, swa_keys=(), cap=False):
        a, ap, w, wp, st = self.demand_parts(req, end, hit_keys, hit_ckpt, swa_keys, cap)
        L = self.L
        return ((a + ap) * L.attn_cost + w * L.swa_cost + wp
                + (st * self.gcost if st else 0) + (0 if req.has_ring else L.ring_cost))

    def releases_resume_state(self, req, end):
        """Whether this step's decode crossing frees the held boundary state
        before allocating (vLLM remove_skipped_blocks runs first)."""
        return (req.has_state and req.resume_state is not False
                and self.decode_boundary(req, end))

    def decode_boundary(self, req, end):
        """Whether this step crosses a boundary past the prompt's last block,
        whose state vLLM holds for decode resume (sparse retention only)."""
        C = self.L.ckpt_tokens
        return (self.sparse and self.crosses(req.computed, end)
                and req.computed // C > req.prompt // C)

    def crosses(self, start, end):
        c = self.L.ckpt_tokens
        return start > 0 and math.ceil(end / c) > math.ceil(start / c)

    def apply(self, req, end):
        L, pool = self.L, self.pool
        # Decide the checkpoint before allocating: allocation may evict the
        # cached copy that demand() counted on.
        pos = self.internal_ckpt(req, req.computed, end)
        ckpt = self.ckpt_key(req, pos) if pos else None
        if not self.has_gdn:
            pass
        elif not req.has_state:
            pool.alloc(L.state_cost)
            req.has_state = True
        elif self.crosses(req.computed, end):
            if self.releases_resume_state(req, end):
                self.drop_state(req.resume_state)
            pool.alloc(L.state_cost)
            if self.decode_boundary(req, end):
                # Decode crossed a boundary: hold that state until the next
                # one (vLLM keep_decode_resume_state).
                req.resume_state = req.state_item or True
                req.resume_pos = req.computed
            else:
                req.pending.append(req.state_item)
            req.state_item = None
        if L.ring_cost and not req.has_ring:
            pool.alloc(L.ring_cost)
            req.has_ring = True
        while len(req.blocks) < math.ceil(end / L.block_tokens):
            pool.alloc(L.attn_cost)
            req.blocks.append(None)
        # vLLM caches every full attention block. Blocks past the prompt's hash
        # chain hold this request's output tokens: cached under a key no other
        # request can hit, they only take evictable space.
        for j, entry in enumerate(req.blocks):
            if entry is None and (j + 1) * L.block_tokens <= end:
                key = self.attn_key(req, j) or ("u", req.rid, j)
                req.blocks[j] = pool.publish_live(key, L.attn_cost)
        if self.has_swa:
            B = L.block_tokens
            skip = self.swa_skip(max(req.computed, req.swa_anchor))
            while len(req.swa) < skip:
                req.swa.append(False)
            while len(req.swa) < math.ceil(end / B):
                pool.alloc(L.swa_cost)
                req.swa.append(None)
            for j, entry in enumerate(req.swa):
                if entry is None and (j + 1) * B <= end and self.swa_cached_block(req, j):
                    key = self.swa_key(req, j) or ("wu", req.rid, j)
                    req.swa[j] = self.swa_publish(key)
        if ckpt is not None:
            # Internal checkpoint: cached now, held by this request until its
            # next allocation releases it (like the superseded state).
            pool.alloc(L.state_cost)
            entry = self.gdn_publish(ckpt, live=True)
            C = L.ckpt_tokens
            if self.sparse and pos // C > req.prompt // C:
                # A recompute prefill past the prompt: vLLM holds this state as
                # the decode-resume state instead of freeing it next step.
                req.resume_ckpt = (entry, pos)
            else:
                req.pending.append(entry)
            self.step_state_keys.add(ckpt)
        C = L.ckpt_tokens
        # Dense retention caches every full state block, decode ones included;
        # sparse retention only prefill states on reachable boundaries.
        if self.has_gdn and end % C == 0 and end <= req.hashed and (
                not self.sparse or (req.computed < req.prefill_len
                                    and end // C in self.reachable(req, C))):
            # The live state ends on a reachable boundary: vLLM registers its
            # hash now, so later steps can hit it while this request holds it.
            key = self.ckpt_key(req, end)
            req.state_item = self.gdn_publish(key, live=True)
            self.step_state_keys.add(key)
        req.computed = end

    def flush_pending(self, req):
        self.drop_states(req.pending)
        req.pending = []
        if req.resume_ckpt is not None:
            if req.resume_state is not False:
                self.drop_state(req.resume_state)
            (req.resume_state, req.resume_pos), req.resume_ckpt = req.resume_ckpt, None

    def drop_states(self, entries):
        """Release state blocks (listed in block order) the way vLLM's Mamba
        managers do: group by group, highest block first, so that LRU order
        matches its free queue."""
        for entry in entries:
            if entry is None or entry is True:
                self.pool.free(self.L.state_cost)
        cached = [e for e in entries if e is not None and e is not True]
        for g in range(self.G if cached else 0):
            for entry in reversed(cached):
                self.pool.unpin(entry[g])

    def drop_state(self, entry):
        self.drop_states([entry])

    def remove_skipped_swa(self, req):
        """Free SWA blocks that left the window (vLLM remove_skipped_blocks)."""
        stop = min(self.swa_skip(req.computed), len(req.swa))
        first = stop
        while first > 0 and req.swa[first - 1] is not False:
            first -= 1
        self.swa_release(req.swa[first:stop])
        for j in range(first, stop):
            req.swa[j] = False

    def release(self, req):
        # vLLM frees group by group (attention, SWA, then each GDN group),
        # each from its highest block down.
        for entry in reversed(req.blocks):
            if entry is None:
                self.pool.free(self.L.attn_cost)
            else:
                self.pool.unpin(entry)
        req.blocks = []
        self.swa_release(req.swa)
        req.swa = []
        if req.has_ring:
            self.pool.free(self.L.ring_cost)
            req.has_ring = False
        states = list(req.pending)
        if req.resume_ckpt is not None:
            states.append(req.resume_ckpt[0])
            req.resume_ckpt = None
        C = self.L.ckpt_tokens
        # vLLM cache_blocks_on_free keeps the state at the latest boundary
        # past the prompt's last block: the live state when the request
        # stops exactly on a boundary, else the held resume state. Its hash
        # covers this request's own tokens, so only its recompute can hit it.
        live_on_boundary = (self.sparse and req.has_state and req.state_item is None
                            and req.computed % C == 0
                            and req.computed // C > req.prompt // C
                            and req.computed <= req.hashed)
        if req.resume_state is True and not live_on_boundary:
            self.gdn_publish(self.ckpt_key(req, req.resume_pos), live=False)
        elif req.resume_state is True:
            self.pool.free(self.L.state_cost)
        elif req.resume_state is not False:
            states.append(req.resume_state)
        if live_on_boundary:
            self.gdn_publish(self.ckpt_key(req, req.computed), live=False)
        elif req.has_state:
            states.append(req.state_item)
        self.drop_states(states)
        req.pending = []
        req.has_state = False
        req.state_item = None
        req.resume_state = False

    def preempt(self, req):
        self.running.remove(req)
        self.release(req)
        req.prefill_len = req.prompt + req.generated
        req.computed = 0
        req.preemptions += 1
        self.preemptions += 1
        self.waiting.appendleft(req)

    # ---- fixed-state counterfactual --------------------------------------------
    def ideal_fit(self, req, end, hit_keys, hit_ckpt, swa_keys=(), cap=False):
        """Would the same live state and demand fit the ideal layout?"""
        I, L, B = self.counterfactual, self.L, self.L.block_tokens
        assert not self.has_swa or I.block_tokens == B
        IB = I.block_tokens
        full_block = B // IB * I.attn_cost
        group_state = I.state_cost // I.gdn_groups if self.has_gdn else 0
        live = 0
        for item, (_, ref) in self.pool.items.items():
            key = self.pool.cache_key(item)
            if ref > 0:
                live += (full_block if key[0] in ("a", "u") else
                         I.swa_costs[key[-1]] if key[0] in ("w", "wu") else group_state)
        for r in self.running:
            for j, entry in enumerate(r.blocks):
                if entry is None:
                    tokens = min(B, r.computed - j * B)
                    live += math.ceil(tokens / IB) * I.attn_cost
            live += sum(e is None for e in r.swa) * I.swa_cost + r.has_ring * I.ring_cost
            if self.has_gdn:
                live += self.private_states(r) * I.state_cost
        a, ap, w, wp, st = self.demand_parts(req, end, hit_keys, hit_ckpt, swa_keys, cap)
        hit = req.computed
        held = len(hit_keys) * B // IB + len(req.blocks) * B // IB
        need = max(0, math.ceil(end / IB) - held) * I.attn_cost
        swa_pinned = sum(I.swa_costs[g] for entry in swa_keys
                         for g, i in enumerate(entry) if self.pool.items[i][1] == 0)
        need += ap * full_block + w * I.swa_cost + swa_pinned + st * group_state
        need += 0 if req.has_ring else I.ring_cost
        packed_need = self.demand(req, end, hit_keys, hit_ckpt, swa_keys, cap) * L.unit_bytes
        return live + need <= I.capacity, {
            "packed_live_bytes": self.pool.live * L.unit_bytes,
            "ideal_live_bytes": live, "ideal_need_bytes": need,
            "packed_need_bytes": packed_need,
            "packed_available_bytes": self.pool.available() * L.unit_bytes,
            "ideal_capacity_bytes": I.capacity}

    # ---- one engine step ------------------------------------------------------
    def schedule(self):
        self.step_state_keys = set()
        budget, scheduled, preempted = self.max_tokens, [], False
        for req in list(self.running):
            if req not in self.running or budget == 0:
                continue
            is_prefill = req.computed < req.prefill_len
            end = self.aligned_end(req, req.computed, budget)
            if end <= req.computed:
                continue
            # vLLM frees superseded states and out-of-window SWA blocks in
            # allocate_slots, i.e. only for requests that reach allocation.
            self.flush_pending(req)
            if self.has_swa:
                self.remove_skipped_swa(req)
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
            if self.L.swa_replay and hit <= self.L.swa_window:
                hit = 0     # a hit the replay would recompute entirely is dropped
            hit_keys = [self.pool.resolve(self.attn_key(req, j))
                        for j in range(hit // self.L.block_tokens)]
            hit_ckpt = (self.gdn_resolve(self.ckpt_key(req, hit))
                        if hit and self.has_gdn else None)
            swa_keys = (self.swa_hit_keys(req, hit)
                        if self.has_swa and hit and not self.L.swa_replay else [])
            req.junction = attn_hit if attn_hit > hit else 0
            if hit and self.has_gdn and self.ckpt_key(req, hit) in self.step_state_keys:
                # vLLM: a Mamba hit on a state cached this step waits a step.
                self.stop_reason = "kv"
                break
            req.computed = hit
            if self.L.swa_replay and hit:
                # Bounded replay recomputes the hit's last window; the SWA
                # groups start from the window of the hit's next token.
                req.computed = hit - min(self.L.swa_window, hit)
                req.swa_anchor = hit
            end = self.aligned_end(req, req.computed, budget)
            if end <= req.computed:
                req.computed = req.swa_anchor = 0
                self.stop_reason = "budget"
                break
            need = self.demand(req, end, hit_keys, hit_ckpt, swa_keys)
            # scheduler_reserve_full_isl: the whole sequence must fit too.
            full_need = self.demand(req, req.prefill_len, hit_keys, hit_ckpt, swa_keys,
                                    cap=True)
            fits = max(need, full_need) + self.watermark <= self.pool.available()
            if req.measured:
                record = {"t": round(self.now, 6), "rid": req.rid, "fits": fits,
                          "need": need, "available": self.pool.available()}
                if not fits and self.counterfactual:
                    # Same two checks as admission: this chunk and, under
                    # scheduler_reserve_full_isl, the whole sequence.
                    chunk = self.ideal_fit(req, end, hit_keys, hit_ckpt, swa_keys)
                    whole = self.ideal_fit(req, req.prefill_len, hit_keys, hit_ckpt,
                                           swa_keys, cap=True)
                    binding = max(chunk, whole, key=lambda f: f[1]["packed_need_bytes"])
                    record["ideal_fits"] = chunk[0] and whole[0]
                    record["bytes"] = binding[1]
                self.decisions.append(record)
            if not fits:
                self.stop_reason = "kv"
                req.computed = req.swa_anchor = 0
                if not self.running:
                    raise RuntimeError(f"request {req.rid} cannot fit an empty pool")
                break
            self.waiting.popleft()
            for key in hit_keys:
                self.pool.pin(key)
            req.blocks = list(hit_keys)
            if self.has_swa and hit:
                for entry in swa_keys:
                    for item in entry:
                        self.pool.pin(item)
                req.swa = [False] * self.swa_skip(hit) + list(swa_keys)
            if hit_ckpt is not None:
                for item in hit_ckpt:
                    self.pool.pin(item)
                C = self.L.ckpt_tokens
                if self.sparse and hit // C > req.prompt // C:
                    # A recompute hit past the prompt's last block is the
                    # state vLLM holds for decode resume.
                    req.resume_state, req.resume_pos = hit_ckpt, hit
                else:
                    req.pending.append(hit_ckpt)
            if req.first_admit is None:
                req.first_admit = self.now
                req.hit_tokens = req.computed   # after any bounded-replay rewind
            self.running.append(req)
            scheduled.append((req, end - req.computed, True))
            budget -= end - req.computed
            self.apply(req, end)
            req.swa_anchor = 0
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

    @staticmethod
    def private_states(r):
        """State blocks a request holds that are not cache entries."""
        return ((r.has_state and r.state_item is None) + (r.resume_state is True)
                + sum(e is None for e in r.pending))

    def verify(self):
        pool = self.pool
        private = sum(e is None for r in self.running for e in r.blocks)
        pinned = sum(c for c, ref in pool.items.values() if ref > 0)
        states = sum(self.private_states(r) for r in self.running)
        swa_private = sum(e is None for r in self.running for e in r.swa)
        rings = sum(r.has_ring for r in self.running)
        expect = (private * self.L.attn_cost + pinned + states * self.L.state_cost
                  + swa_private * self.L.swa_cost + rings * self.L.ring_cost)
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


def run_once(config, requests_path, budget_gib, scale, ckpt, seed=0, dp_rank=None):
    budget = int(budget_gib * GIB)
    geo, packed, ideal = build_layouts(config["model"], budget, ckpt)
    step = dict(config["step_time"], scale=scale)
    results = {}
    for layout, cf in ((packed, ideal), (ideal, None)):
        engine = Engine(layout, config["scheduler"], step, counterfactual=cf,
                        check=config.get("check", False))
        dp = None if dp_rank is None else (config["sweep"]["dp_size"], dp_rank)
        done = engine.run(load_requests(requests_path, seed, config.get("jitter_s", 0.0), dp))
        results[layout.name] = summarize(engine, done)
        if dp_rank is not None:
            # Per-request TTFT, so summarize_sim.py can pool the DP engines exactly.
            results[layout.name]["ttft_values_s"] = [
                round(r.first_token - r.arrival, 6) for r in done if r.measured]
    extra = {} if dp_rank is None else {"dp_size": config["sweep"]["dp_size"], "dp_rank": dp_rank}
    return {"window": requests_path.stem, "budget_gib": budget_gib, "step_time_scale": scale, "seed": seed, **extra,
            "ideal_ckpt_tokens": ideal.ckpt_tokens, "geometry": geo, **results}


def _run_job(job):
    config, requests, budget, scale, ckpt, seed, dp_rank = job
    return json.dumps(run_once(config, requests, budget, scale, ckpt, seed, dp_rank))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path)
    parser.add_argument("requests", type=Path, nargs="+", help="prepared window JSONL")
    parser.add_argument("--check", action="store_true", help="verify ledger every step")
    parser.add_argument("--jobs", type=int, default=1, help="parallel processes")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    config["check"] = args.check
    sweep = config["sweep"]
    # `dp_size` replays each DP engine separately; without it, one engine takes every request.
    dp_ranks = range(sweep["dp_size"]) if "dp_size" in sweep else [None]
    jobs = [(config, requests, budget, scale, ckpt, seed, dp_rank)
            for requests in args.requests
            for budget in sweep["budget_gib"]
            for scale in sweep["step_time_scale"]
            for ckpt in sweep.get("ideal_ckpt_tokens", [None])
            for seed in range(sweep.get("seeds", 1))
            for dp_rank in dp_ranks]
    if args.jobs > 1:
        from multiprocessing import Pool as ProcessPool
        with ProcessPool(args.jobs) as workers:
            for line in workers.imap(_run_job, jobs):
                print(line, flush=True)
    else:
        for job in jobs:
            print(_run_job(job), flush=True)


if __name__ == "__main__":
    main()
