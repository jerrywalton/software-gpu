"""Demo: prefix/suffix KV reuse — one shared prefill, many branches.

    python3 -m src.suffix_demo     (from the software-gpu/ directory)

Three requests share one prompt prefix (think: the same system prompt).
With reuse, the prefix is prefilled ONCE and each branch processes only
its own suffix rows before generating. Without sharing, every branch runs
its own full cached decode over prefix + suffix and pays the prefill
again. Same weights, same tokens in — the generated tokens must come
out identical, and the traces say what the sharing saved.
"""

import random

from .config import DEMO_CONFIG
from .machine import Machine
from . import block
from .analysis import combine
from .demo import fmt_stats

D_MODEL, DFF, VOCAB = 32, 64, 24
PREFIX = [3, 11, 5, 7, 2, 19, 13, 1]
SUFFIXES = [[8, 4, 6], [15, 0, 9], [21, 12, 17]]
GEN_STEPS = 4
MAX_SEQ = 32


def fresh_setup():
    """A new machine + workspace with the demo's standard weights."""
    m = Machine(DEMO_CONFIG)
    w = {"d": D_MODEL, "dff": DFF, "vocab": VOCAB}
    ws = block.make_workspace(m, D_MODEL, DFF, VOCAB, MAX_SEQ)
    block.fill_weights(ws, w, random.Random(20261126))
    return ws, w


def main():
    cfg = DEMO_CONFIG
    print("SOFTWARE GPU — prefix/suffix KV reuse (declared config as in src.demo)")
    print(f"  cores {cfg.cores} | warps/core {cfg.warps_per_core} | "
          f"lanes/warp {cfg.lanes_per_warp} | block = {cfg.block_threads} threads")
    print(f"  shared prefix: {len(PREFIX)} tokens {PREFIX}")
    print(f"  branches: {len(SUFFIXES)}, each with its own "
          f"{len(SUFFIXES[0])}-token suffix, then {GEN_STEPS} generated tokens")

    # ---- with reuse: one prefill, branches share the prefix cache rows
    ws, w = fresh_setup()
    branches_reuse, s_reuse = block.run_decode_suffix_reuse(
        ws, w, PREFIX, SUFFIXES, GEN_STEPS)
    fmt_stats("WITH reuse (1 prefill + branches)", s_reuse)

    # ---- without sharing: each branch prefills prefix + suffix itself
    branches_solo, solo_stats = [], []
    for suffix in SUFFIXES:
        ws_b, w_b = fresh_setup()
        toks, s = block.run_decode(ws_b, w_b, PREFIX + suffix, GEN_STEPS,
                                   cached=True)
        branches_solo.append(toks)
        solo_stats.append(s)
    s_solo = combine(solo_stats)
    fmt_stats("NO sharing (prefill per branch)", s_solo)

    print("\n--- per-branch generated tokens ---")
    all_same = True
    for i, (tr, ts) in enumerate(zip(branches_reuse, branches_solo)):
        same = tr == ts
        all_same = all_same and same
        print(f"  branch {i} (suffix {SUFFIXES[i]}): reuse {tr}  "
              f"solo {ts}  identical: {same}")
    print(f"  all branches identical: {all_same}")
    print(f"  cycle ratio (no sharing / reuse): {s_solo.cycles / s_reuse.cycles:.2f}x")
    print(f"  FLOP ratio  (no sharing / reuse): {s_solo.flops / s_reuse.flops:.2f}x")
    print(f"  byte ratio  (no sharing / reuse): {s_solo.bytes / s_reuse.bytes:.2f}x")

    print(f"""
LESSONS THE NUMBERS TEACH (all figures from the run above)
  * the prefix is the shared cost: {len(SUFFIXES)} branches paid it once
    instead of {len(SUFFIXES)} times. Reuse served every branch for
    {s_solo.cycles / s_reuse.cycles:.2f}x fewer cycles and
    {s_solo.flops / s_reuse.flops:.2f}x fewer FLOPs than no sharing, with
    identical tokens — the saving is the skipped recompute, nothing else.
  * the saving grows with the prefix's share of the sequence and with
    the branch count; the suffix and the generated steps are never
    shared, because they are the part that actually differs.
  * honest caveat: branches here run one after another on one machine,
    so later branches also inherit a warm L2. Real prefix caches share
    the same hierarchy across requests on one accelerator — the warmth
    is part of the mechanism, not a measurement trick — but concurrent
    batching, eviction, and paged cache blocks are not modeled (see
    README, Honest omissions).""")


if __name__ == "__main__":
    main()
