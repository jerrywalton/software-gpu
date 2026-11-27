"""Demo: run every kernel, one transformer block, and the decode comparison.

    python3 -m src.demo            (from the software-gpu/ directory)

Prints the declared config, a trace excerpt, per-kernel analysis, the
transformer block's cycle split, and the cached-vs-uncached decode table.
Every number comes from the trace of the run you are watching.
"""

import random

from .config import DEMO_CONFIG
from .machine import Machine
from . import kernels, block
from .analysis import combine

D_MODEL, SEQ_LEN, DFF, VOCAB = 32, 16, 64, 24
PROMPT = [3, 11, 5, 7]
GEN_STEPS = 6


def fmt_stats(label, s):
    tot = s.math + s.memory + s.control
    pct = lambda x: f"{100.0 * x / tot:4.1f}%" if tot else "  - "
    print(f"{label:<28} cycles {s.cycles:>9,}  math {s.math:>9,} ({pct(s.math)})  "
          f"memory {s.memory:>9,} ({pct(s.memory)})  control {s.control:>9,} ({pct(s.control)})  "
          f"bytes {s.bytes:>8,}  FLOPs {s.flops:>8,}  FLOP/byte {s.intensity:5.2f}")


def trace_excerpt(machine, title, limit=30):
    print(f"\n--- trace excerpt: {title} (first {limit} records) ---")
    print(f"{'cycle':>6} {'core':>4} {'blk':>3} {'warp':>4} {'pc':>3} "
          f"{'state':<8} {'mask':<9} {'L2':<5} instruction")
    for r in machine.trace.records[:limit]:
        print(f"{r.cycle:>6} {r.core:>4} {r.block:>3} {r.warp:>4} {r.pc:>3} "
              f"{r.state:<8} {r.mask:<9} {r.cache:<5} {r.instr}")


def main():
    cfg = DEMO_CONFIG
    print("SOFTWARE GPU — declared configuration (set before anything runs)")
    print(f"  cores {cfg.cores} | warps/core {cfg.warps_per_core} | "
          f"lanes/warp {cfg.lanes_per_warp} | block = {cfg.block_threads} threads")
    print(f"  memory latency {cfg.mem_latency_cycles} cycles | "
          f"bandwidth {cfg.mem_bandwidth_bytes_per_cycle} bytes/cycle | "
          f"word {cfg.word_bytes} bytes")
    print(f"  L2: {cfg.l2_words} words ({cfg.l2_words * cfg.word_bytes} bytes), "
          f"direct-mapped, line {cfg.l2_line_words} words, "
          f"hit {cfg.l2_hit_cycles} cycles, write-through")
    rng = random.Random(20261126)

    # ---------------------------------------------------------- kernels
    m = Machine(cfg)
    n = 100
    a = [round(rng.uniform(-1, 1), 3) for _ in range(n)]
    bvec = [round(rng.uniform(-1, 1), 3) for _ in range(n)]
    m.load_data(0, a); m.load_data(256, bvec)
    s_add = m.launch(kernels.MATADD, n, uniforms={0: 0, 1: 256, 2: 512, 3: n},
                     name="matadd")
    trace_excerpt(m, "matadd, warp 0 of block 0")
    fmt_stats(f"matadd (n={n})", s_add)

    M = K = N = 16
    amat = [round(rng.uniform(-1, 1), 3) for _ in range(M * K)]
    bmat = [round(rng.uniform(-1, 1), 3) for _ in range(K * N)]
    m.load_data(1024, amat); m.load_data(2048, bmat)
    s_mm = m.launch(kernels.MATMUL, M * N,
                    uniforms={0: 1024, 1: 2048, 2: 3072, 3: M, 4: N, 5: K},
                    name="matmul")
    fmt_stats(f"matmul ({M}x{K}x{N})", s_mm)

    rows, cols = 16, 16
    x = [round(rng.uniform(-2, 2), 3) for _ in range(rows * cols)]
    m.load_data(4096, x)
    s_sm = m.launch(kernels.SOFTMAX, rows, uniforms={0: 4096, 1: cols, 2: 1.0},
                    name="softmax")
    fmt_stats(f"softmax ({rows} rows x {cols})", s_sm)

    xr = [round(rng.uniform(-1, 1), 3) for _ in range(64)]
    m.load_data(8192, xr)
    relu_start = len(m.trace)
    s_relu = m.launch(kernels.RELU, 64, uniforms={0: 8192}, name="relu")
    fmt_stats("relu (n=64, divergent)", s_relu)
    relu_trace = m.trace.records[relu_start:]
    div = [r for r in relu_trace if r.instr.startswith(("SPLIT", "ELSE", "JOIN"))]
    masks = sorted({r.mask for r in relu_trace
                    if r.state == "EXECUTE" and set(r.mask) == {"0", "1"}})
    print(f"  divergence evidence: {len(div)} SPLIT/ELSE/JOIN records in the relu "
          f"launch; partial (mixed) masks executed under: {masks[:4]}")

    # ---------------------------------------------------------- transformer block (prefill)
    m2 = Machine(cfg)
    w = {"d": D_MODEL, "dff": DFF, "vocab": VOCAB}
    max_seq = SEQ_LEN + GEN_STEPS
    ws = block.make_workspace(m2, D_MODEL, DFF, VOCAB, max_seq)
    block.fill_weights(ws, w, rng)
    ws.write("X", [w["embeddings"][t] for t in
                   [rng.randrange(VOCAB) for _ in range(SEQ_LEN)]])
    _, st = block.block_forward(ws, w, ws.buf["X"], SEQ_LEN, tag="prefill")
    print(f"\n--- transformer block, prefill (seq {SEQ_LEN}, d_model {D_MODEL}, "
          f"d_ff {DFF}) ---")
    for name, s in m2.history:
        fmt_stats(name, s)
    fmt_stats("PREFILL TOTAL", combine(st))

    # ---------------------------------------------------------- decode comparison
    print(f"\n--- decode: prompt {PROMPT}, generate {GEN_STEPS} tokens ---")
    results = {}
    for cached in (False, True):
        mm = Machine(cfg)
        ww = {"d": D_MODEL, "dff": DFF, "vocab": VOCAB}
        wsr = block.make_workspace(mm, D_MODEL, DFF, VOCAB, max_seq)
        block.fill_weights(wsr, ww, random.Random(20261126))
        toks, s = block.run_decode(wsr, ww, PROMPT, GEN_STEPS, cached)
        results[cached] = (toks, s)
        fmt_stats("decode WITH KV cache" if cached else "decode NO cache (recompute)",
                  s)
    (t0, s0), (t1, s1) = results[False], results[True]
    print(f"  tokens uncached: {t0}")
    print(f"  tokens cached:   {t1}")
    print(f"  outputs identical: {t0 == t1}")
    print(f"  cycle ratio (uncached / cached): {s0.cycles / s1.cycles:.2f}x")
    print(f"  FLOP ratio  (uncached / cached): {s0.flops / s1.flops:.2f}x")

    pre = combine(st)
    mem_pct = lambda s: 100.0 * s.memory / (s.math + s.memory + s.control)
    print(f"""
LESSONS THE NUMBERS TEACH (all figures from the run above)
  * matadd: {s_add.intensity:.2f} FLOP/byte and {mem_pct(s_add):.1f}% of its
    core-cycles in memory states — the highest memory share on the board.
    Elementwise work is memory-bound, full stop.
  * matmul: {s_mm.intensity:.2f} FLOP/byte, ~{s_mm.intensity / s_add.intensity:.0f}x matadd.
    Reuse is why: a loaded weight is re-read across rows (L2 hits), and an
    activation row broadcasts across the warp's lanes.
  * prefill vs decode: the block over {SEQ_LEN} tokens runs at
    {pre.intensity:.2f} FLOP/byte with memory at {mem_pct(pre):.1f}% of core-cycles;
    cached decode runs at {s1.intensity:.2f} FLOP/byte with memory at
    {mem_pct(s1):.1f}%. One token at a time re-streams every weight for a
    single row of math — decode is the memory-bound end of the same code.
  * the KV cache trades memory for recompute: identical tokens for
    {s0.cycles / s1.cycles:.2f}x fewer cycles and {s0.flops / s1.flops:.2f}x fewer FLOPs.
    (Uncached decode's higher FLOP/byte is redundant work, not efficiency —
    its cycle count is the tell.)
  * honest caveat: control — fetch/decode/update and address math — is
    the largest slice everywhere on this machine, because nothing is
    pipelined or overlapped. Real GPUs hide most of it. The signal that
    transfers is the math-vs-memory balance and the intensity column.""")


if __name__ == "__main__":
    main()
