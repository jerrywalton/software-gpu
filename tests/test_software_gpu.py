"""Tests for the software GPU.

Correctness is judged against src/reference.py — plain Python computed
outside the machine. Run from the software-gpu/ directory:

    python3 -m unittest discover -s tests -v
"""

import math
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.config import DEMO_CONFIG
from src.machine import Machine
from src.isa import LEGAL_NEXT
from src import kernels, reference, block


def flat(rows):
    return [v for row in rows for v in row]


def unflat(vals, rows, cols):
    return [vals[i * cols:(i + 1) * cols] for i in range(rows)]


def assert_mat_close(tc, got, want, tol=1e-4):
    tc.assertEqual(len(got), len(want))
    for gr, wr in zip(got, want):
        tc.assertEqual(len(gr), len(wr))
        for g, w in zip(gr, wr):
            tc.assertAlmostEqual(g, w, delta=tol)


class KernelCorrectness(unittest.TestCase):
    def setUp(self):
        self.rng = random.Random(7)
        self.m = Machine(DEMO_CONFIG)

    def rand_mat(self, rows, cols, lo=-1.0, hi=1.0):
        return [[round(self.rng.uniform(lo, hi), 3) for _ in range(cols)]
                for _ in range(rows)]

    def test_matadd_with_tail_block(self):
        # n=100 is not a multiple of the 16-thread block: the guard matters.
        n = 100
        a, b = self.rand_mat(1, n)[0], self.rand_mat(1, n)[0]
        self.m.load_data(0, a)
        self.m.load_data(256, b)
        self.m.launch(kernels.MATADD, n, uniforms={0: 0, 1: 256, 2: 512, 3: n})
        got = self.m.read_data(512, n)
        want = [x + y for x, y in zip(a, b)]
        for g, w in zip(got, want):
            self.assertAlmostEqual(g, w, delta=1e-6)

    def test_matmul(self):
        a, b = self.rand_mat(8, 12), self.rand_mat(12, 10)
        self.m.load_data(0, flat(a))
        self.m.load_data(1024, flat(b))
        self.m.launch(kernels.MATMUL, 8 * 10,
                      uniforms={0: 0, 1: 1024, 2: 2048, 3: 8, 4: 10, 5: 12})
        got = unflat(self.m.read_data(2048, 80), 8, 10)
        assert_mat_close(self, got, reference.matmul(a, b))

    def test_matmul_t(self):
        a, b = self.rand_mat(6, 8), self.rand_mat(5, 8)
        self.m.load_data(0, flat(a))
        self.m.load_data(1024, flat(b))
        self.m.launch(kernels.MATMUL_T, 6 * 5,
                      uniforms={0: 0, 1: 1024, 2: 2048, 3: 6, 4: 5, 5: 8})
        got = unflat(self.m.read_data(2048, 30), 6, 5)
        assert_mat_close(self, got, reference.matmul_t(a, b))

    def test_softmax(self):
        x = self.rand_mat(8, 12, lo=-2.0, hi=2.0)
        self.m.load_data(0, flat(x))
        self.m.launch(kernels.SOFTMAX, 8, uniforms={0: 0, 1: 12, 2: 1.0})
        got = unflat(self.m.read_data(0, 96), 8, 12)
        assert_mat_close(self, got, reference.softmax_rows(x))
        for row in got:
            self.assertAlmostEqual(sum(row), 1.0, delta=1e-5)

    def test_relu_divergent(self):
        x = self.rand_mat(4, 16)  # mixed signs: both SPLIT paths must run
        self.assertTrue(any(v < 0 for row in x for v in row))
        self.assertTrue(any(v > 0 for row in x for v in row))
        self.m.load_data(0, flat(x))
        start = len(self.m.trace)
        self.m.launch(kernels.RELU, 64, uniforms={0: 0})
        got = unflat(self.m.read_data(0, 64), 4, 16)
        assert_mat_close(self, got, reference.relu(x))
        recs = self.m.trace.records[start:]
        mixed = [r for r in recs if r.state == "EXECUTE"
                 and set(r.mask) == {"0", "1"}]
        self.assertTrue(mixed, "expected execution under a partial mask")

    def test_attention(self):
        d, s = 8, 6
        q, k, v = self.rand_mat(s, d), self.rand_mat(s, d), self.rand_mat(s, d)
        ws = block.Workspace(self.m)
        for name, mat in (("Q", q), ("K", k), ("V", v)):
            ws.alloc(name, s * d)
            ws.write(name, mat)
        ws.alloc("S", s * s)
        ws.alloc("A", s * d)
        block.attention_on_machine(ws, ws.buf["Q"], ws.buf["K"], ws.buf["V"],
                                   ws.buf["S"], ws.buf["A"], s, s, d, "test")
        got = ws.read("A", s, d)
        assert_mat_close(self, got, reference.attention(q, k, v))


class BlockAndDecode(unittest.TestCase):
    def setUp(self):
        self.d, self.dff, self.vocab, self.max_seq = 8, 16, 12, 16
        self.w = {"d": self.d, "dff": self.dff, "vocab": self.vocab}
        self.m = Machine(DEMO_CONFIG)
        self.ws = block.make_workspace(self.m, self.d, self.dff, self.vocab,
                                       self.max_seq)
        block.fill_weights(self.ws, self.w, random.Random(99))

    def weights_as_mats(self):
        ws, d, dff, vocab = self.ws, self.d, self.dff, self.vocab
        return {
            "Wq": ws.read("Wq", d, d), "Wk": ws.read("Wk", d, d),
            "Wv": ws.read("Wv", d, d), "Wo": ws.read("Wo", d, d),
            "W1": ws.read("W1", d, dff), "W2": ws.read("W2", dff, d),
        }

    def test_block_matches_reference(self):
        seq = 5
        x = [self.w["embeddings"][t] for t in [1, 4, 2, 9, 0][:seq]]
        self.ws.write("X", x)
        x2, _ = block.block_forward(self.ws, self.w, self.ws.buf["X"], seq)
        got = self.ws.read("X2", seq, self.d)
        want = reference.transformer_block(x, self.weights_as_mats())
        assert_mat_close(self, got, want)

    def test_decode_cached_matches_uncached(self):
        prompt, steps = [3, 1, 4], 4
        toks_u, stats_u = block.run_decode(self.ws, self.w, prompt, steps,
                                           cached=False)
        # fresh machine + identical weights for the cached run
        m2 = Machine(DEMO_CONFIG)
        ws2 = block.make_workspace(m2, self.d, self.dff, self.vocab, self.max_seq)
        w2 = {"d": self.d, "dff": self.dff, "vocab": self.vocab}
        block.fill_weights(ws2, w2, random.Random(99))
        toks_c, stats_c = block.run_decode(ws2, w2, prompt, steps, cached=True)
        self.assertEqual(toks_u, toks_c)
        self.assertLess(stats_c.cycles, stats_u.cycles)
        self.assertLess(stats_c.flops, stats_u.flops)


class SuffixReuse(unittest.TestCase):
    """Prefix/suffix KV reuse: one shared prefill, branches continue from it."""

    def setUp(self):
        self.d, self.dff, self.vocab, self.max_seq = 8, 16, 12, 16
        self.w = {"d": self.d, "dff": self.dff, "vocab": self.vocab}
        self.prefix = [3, 1, 4, 1]
        self.suffixes = [[5, 9], [2, 6], [10, 0]]
        self.gen_steps = 3
        self.m = Machine(DEMO_CONFIG)
        self.ws = block.make_workspace(self.m, self.d, self.dff, self.vocab,
                                       self.max_seq)
        block.fill_weights(self.ws, self.w, random.Random(99))

    def fresh_setup(self):
        m = Machine(DEMO_CONFIG)
        ws = block.make_workspace(m, self.d, self.dff, self.vocab,
                                  self.max_seq)
        w = {"d": self.d, "dff": self.dff, "vocab": self.vocab}
        block.fill_weights(ws, w, random.Random(99))
        return ws, w

    def solo_branches(self):
        """Each branch on its own: full cached decode over prefix + suffix."""
        toks, stats = [], []
        for suffix in self.suffixes:
            ws, w = self.fresh_setup()
            t, s = block.run_decode(ws, w, self.prefix + suffix,
                                    self.gen_steps, cached=True)
            toks.append(t)
            stats.append(s)
        return toks, block.combine(stats)

    def test_suffix_reuse_tokens_match_independent(self):
        self.assertEqual(len({tuple(s) for s in self.suffixes}),
                         len(self.suffixes))  # the branches really differ
        branches, _ = block.run_decode_suffix_reuse(
            self.ws, self.w, self.prefix, self.suffixes, self.gen_steps)
        solo, _ = self.solo_branches()
        self.assertEqual(branches, solo)

    def test_suffix_reuse_saves_work(self):
        # A larger shape than the correctness tests: cycle counts are
        # per-launch busiest-core sums, so at toy widths the extra chunk
        # launches can hide the saving. At d=16 with a 6-token prefix
        # the skipped recompute dominates, as it does in the demo.
        d, dff, vocab, max_seq = 16, 32, 12, 24
        prefix = [3, 1, 4, 1, 5, 9]
        suffixes = [[5, 9, 2], [8, 0, 7], [11, 3, 10]]
        gen = 3

        def setup():
            m = Machine(DEMO_CONFIG)
            ws = block.make_workspace(m, d, dff, vocab, max_seq)
            w = {"d": d, "dff": dff, "vocab": vocab}
            block.fill_weights(ws, w, random.Random(99))
            return ws, w

        ws, w = setup()
        branches, s_reuse = block.run_decode_suffix_reuse(
            ws, w, prefix, suffixes, gen)
        solo_toks, solo_stats = [], []
        for suffix in suffixes:
            ws_b, w_b = setup()
            t, s = block.run_decode(ws_b, w_b, prefix + suffix, gen,
                                    cached=True)
            solo_toks.append(t)
            solo_stats.append(s)
        self.assertEqual(branches, solo_toks)
        s_solo = block.combine(solo_stats)
        self.assertLess(s_reuse.cycles, s_solo.cycles)
        self.assertLess(s_reuse.flops, s_solo.flops)
        self.assertLess(s_reuse.bytes, s_solo.bytes)

    def test_suffix_reuse_leaves_prefix_cache_rows_untouched(self):
        block.run_decode_suffix_reuse(self.ws, self.w, self.prefix,
                                      self.suffixes, self.gen_steps)
        ws2, w2 = self.fresh_setup()
        block.prefill_to_cache(ws2, w2, self.prefix)
        n = len(self.prefix)
        assert_mat_close(self, self.ws.read("Kcache", n, self.d),
                         ws2.read("Kcache", n, self.d))
        assert_mat_close(self, self.ws.read("Vcache", n, self.d),
                         ws2.read("Vcache", n, self.d))


class TraceInvariants(unittest.TestCase):
    def setUp(self):
        self.m = Machine(DEMO_CONFIG)
        rng = random.Random(3)
        n = 40
        self.m.load_data(0, [rng.uniform(-1, 1) for _ in range(n)])
        self.m.load_data(256, [rng.uniform(-1, 1) for _ in range(n)])
        self.m.launch(kernels.MATADD, n, uniforms={0: 0, 1: 256, 2: 512, 3: n})
        self.recs = self.m.trace.records

    def test_trace_is_a_tuple_snapshot(self):
        self.assertIsInstance(self.recs, tuple)
        with self.assertRaises(AttributeError):
            self.recs.append(None)  # tuples are immutable: append-only holds

    def test_cycles_contiguous_per_warp(self):
        # One launch: each (core, block, warp) is one warp instance, its
        # records are contiguous, and cycles tile without gaps or overlap.
        last = {}
        for r in self.recs:
            k = (r.core, r.block, r.warp)
            if k in last:
                self.assertEqual(r.cycle, last[k][0] + last[k][1])
            last[k] = (r.cycle, r.cycles)

    def test_state_sequence_is_legal(self):
        seqs = {}
        for r in self.recs:
            seqs.setdefault((r.core, r.block, r.warp), []).append(r.state)
        for states in seqs.values():
            self.assertEqual(states[0], "FETCH")
            for prev, nxt in zip(states, states[1:]):
                self.assertIn(nxt, LEGAL_NEXT[prev])

    def test_memory_instructions_visit_all_states(self):
        states = {r.state for r in self.recs}
        self.assertEqual(states, {"FETCH", "DECODE", "REQUEST", "WAIT",
                                  "EXECUTE", "UPDATE"})


if __name__ == "__main__":
    unittest.main()
