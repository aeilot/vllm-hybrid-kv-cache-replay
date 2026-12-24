import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import simulate as S  # noqa: E402

MODEL = {"tp": 4, "kernel_block_multiple": 16, "attn_layers": 12,
         "gdn_layers": 36, "group_layers": 12}
SCHED = {"max_num_seqs": 16, "max_num_batched_tokens": 2048}
STEP = {"base_s": 0.01, "per_prefill_token_s": 1e-5, "per_decode_seq_s": 1e-4,
        "per_context_token_s": 0.0, "scale": 1.0}


def write_trace(rows):
    f = tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False)
    for i, (t, n, m, hashes) in enumerate(rows):
        f.write(json.dumps({"chat_id": i, "timestamp": t, "input_length": n,
                            "output_length": m, "hash_ids": hashes,
                            "warmup": False}) + "\n")
    f.close()
    return Path(f.name)


def run(layout_name, budget_gib, rows, check=True):
    geo, packed, ideal = S.build_layouts(MODEL, int(budget_gib * S.GIB))
    layout = packed if layout_name == "packed" else ideal
    engine = S.Engine(layout, SCHED, STEP, check=check)
    done = engine.run(S.load_requests(write_trace(rows)))
    return engine, {r.rid: r for r in done}


class PoolTest(unittest.TestCase):
    def test_lru_eviction_and_pinning(self):
        pool = S.Pool(10)
        pool.alloc(4)
        pool.publish_evictable("a", 4)
        pool.alloc(4)
        pool.publish_evictable("b", 4)
        pool.pin("a")                      # a is referenced, b evictable
        self.assertEqual(pool.available(), 6)
        pool.alloc(5)                      # needs b's space
        self.assertNotIn("b", pool.items)
        self.assertIn("a", pool.items)
        pool.unpin("a")
        self.assertEqual(pool.evictable, 4)


class EngineTest(unittest.TestCase):
    def setUp(self):
        self.shared = list(range(40))          # 640-token shared prefix

    def rows(self, count=30, gap=0.01):
        return [(i * gap, 900, 20, self.shared + [1000 + 10 * i + k for k in range(17)])
                for i in range(count)]

    def test_ledger_invariants_under_pressure(self):
        for name in ("packed", "ideal_shared_bytes"):
            engine, done = run(name, 0.06, self.rows())
            self.assertEqual(len(done), 30)
            self.assertEqual(engine.pool.live, 0)

    def test_layouts_match_without_memory_pressure(self):
        _, a = run("packed", 64, self.rows())
        _, b = run("ideal_shared_bytes", 64, self.rows())
        for rid in a:
            self.assertAlmostEqual(a[rid].first_token, b[rid].first_token)
            self.assertEqual(a[rid].hit_tokens, b[rid].hit_tokens)

    def test_prefix_hit_needs_checkpoint(self):
        # Same 900-token prompt twice: the first request leaves a checkpoint at
        # the last 272-token boundary before its prompt end (816).
        hashes = list(range(57))
        _, done = run("packed", 8, [(0.0, 900, 4, hashes), (5.0, 900, 4, hashes)])
        self.assertEqual(done["0"].hit_tokens, 0)
        self.assertEqual(done["1"].hit_tokens, 816)

    def test_ideal_admits_more_when_memory_bound(self):
        e_packed, _ = run("packed", 0.06, self.rows(), check=False)
        e_ideal, _ = run("ideal_shared_bytes", 0.06, self.rows(), check=False)
        blocked = lambda e: sum(not d["fits"] for d in e.decisions)  # noqa: E731
        self.assertLessEqual(blocked(e_ideal), blocked(e_packed))


if __name__ == "__main__":
    unittest.main()
