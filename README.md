# Software GPU — a tiny SIMT machine for transformer & inference internals

A software GPU simulator in pure Python (standard library only — no numpy,
no GPU, runs anywhere Python 3 runs). It executes real kernels on a small
SIMT machine and records every cycle, so the internals of transformer
inference — prefill vs decode, the KV cache, arithmetic intensity, why
decode is a bandwidth game — stop being slogans and become numbers you
produced yourself.

**Live demo:** the [Software GPU Trace Viewer](https://muse.ai/s/software-gpu-trace-viewer-ew6xixdfxoff1u/HLDIF4XvOmDB5RndEDGkiRT4kCXg47qTEWps0KG5GfU)
steps through real traces exported from this machine — the divergent
RELU, a matmul, and a KV-cached decode — instruction by instruction,
with warp masks, L2 hits and misses, and stalls visible. The browser
renders the machine's record; it does not re-simulate.

Built Nov 26, 2026 by Jerry Walton, as the companion piece to his
hands-on CUDA study track. Headline measurements, all from saved runs
in `runs/` and reproducible from the commands below: a KV cache makes
decode produce identical tokens for **2.51× fewer cycles** and
**4.19× fewer FLOPs** than full recompute; sharing one prefilled prefix
across three suffix branches (suffix-KV reuse) costs **1.32× fewer
cycles** and **1.60× fewer FLOPs** than no sharing.

## Credit and the deliberate difference

The inspiration is **tiny-gpu** by **Adam Maj** — a minimal GPU in
SystemVerilog (<15 files, 11-instruction ISA, matadd/matmul kernels, full
cycle-by-cycle traces). This machine borrows its shape: declared config,
a dispatcher that admits one block per core and runs it to completion,
and the six execution states FETCH → DECODE → REQUEST → WAIT → EXECUTE →
UPDATE.

One thing is deliberately different, because tiny-gpu's own limitations
paragraph names it: **tiny-gpu gives each thread its own PC; this machine
gives each warp ONE shared PC with per-lane registers and an active
mask.** Branch divergence is therefore modeled the way real hardware does
it — both paths execute serially under complementary masks, then
reconverge (the RELU kernel and the trace's partial masks show it). What
tiny-gpu declares as an omission, this machine makes visible.

## Run it

From this directory:

```
python3 -m src.demo                          # the full demo (~20 s)
python3 -m src.suffix_demo                   # prefix/suffix KV reuse (~25 s)
python3 -m src.export_trace                  # full traces as JSON -> runs/traces/
python3 -m unittest discover -s tests -v     # 15 tests
```

The demo transcript from the reference run (Nov 26, 2026, this machine's
own numbers) is saved at `runs/demo-2026-11-26.txt`; the suffix-reuse
transcript (Nov 27, 2026) is at `runs/suffix-reuse-2026-11-27.txt`, and
the exported traces at `runs/traces/`.

## The machine

Configuration is declared once, in `src/config.py`, before anything runs —
cores, warps per core, lanes per warp, DRAM latency and bandwidth, and the
L2 (8 KB, direct-mapped, 32-byte lines, write-through, hit = 2 cycles).
Kernels read the configuration; they cannot change it.

* **Dispatcher:** blocks are assigned round-robin to cores; a core runs
  one block to completion before taking the next. Warps inside a block
  run sequentially — there is no warp scheduler (see Omissions).
* **Warp:** one shared PC, 16 per-lane registers (R0–R15), 8 per-warp
  uniform registers (U0–U7) for base addresses, shapes, and loop
  counters, 4 per-lane predicates (P0–P3), and an active mask. Lanes
  whose global thread id exceeds the launch size start masked off.
* **Memory:** one flat word-addressed space. A warp access is charged
  for the distinct addresses its active lanes touch, through the L2: a
  full hit costs the hit latency and moves no DRAM bytes; a miss pays
  DRAM latency plus line-fill bandwidth. Stores write through. Reported
  "bytes" are DRAM bytes — the traffic the memory system actually moves.
* **The record:** every state of every instruction appends a
  cycle-stamped record (cycle, core, block, warp, PC, state, instruction,
  mask, cycles in state, L2 hit/miss, FLOPs, DRAM bytes) to a trace owned
  by the machine. Kernels receive no reference to it and cannot write to
  it. Final memory is readable after a run, so results are checkable
  against a reference implementation — and the tests do exactly that.

## The ISA

Defined in `src/isa.py` (costs and categories live there, in one place).
EXECUTE costs: most ops 1 cycle; DIV / IDIV / IMOD / EXP cost 4. FLOPs
count float ops per active lane (FMA = 2).

| Group | Instructions |
|---|---|
| Moves | `CONST`, `MOV`, `UCONST`, `UADDI`, `U2L` (uniform→lane), `LANEID`, `TID` |
| Integer (addresses/indices) | `IADD`, `ISUB`, `IMUL`, `IDIV`, `IMOD` |
| Float | `ADD`, `SUB`, `MUL`, `DIV`, `FMA`, `EXP`, `MAX` |
| Memory | `LOAD Rd, Raddr`, `STORE Raddr, Rsrc` |
| Predicates | `CMP_LT Pp, Ra, Rb` (per lane), `UCMP_LT Ua, Ub` (uniform) |
| Control | `BRA`, `BRA_U` (branch on uniform predicate) |
| Divergence | `SPLIT Pp, else` / `ELSE join` / `JOIN` |
| End | `RET` |

`SPLIT` computes the true/false sub-masks of the active lanes. If both
are non-empty it pushes a frame, runs the then-path under the true-mask,
`ELSE` switches to the false-mask, and `JOIN` restores the full mask. If
one side is empty the other path runs alone — no fake divergence is
charged. The matmul k-loop is bottom-tested and assumes K ≥ 1.

## The kernels (`src/kernels.py`)

Kernels are assembly listings executed by the machine — not Python
functions wearing a costume. Uniform-register conventions are documented
at the top of each listing.

* **MATADD** — C = A + B, with the bounds guard routed through
  SPLIT/ELSE/JOIN so the tail block exercises the divergence machinery.
* **MATMUL** — C = A @ B, one lane per output element, pointer-incremented
  k-loop (the way a hand-written kernel does it).
* **MATMUL_T** — C = A @ B^T with B stored row-major; the QK^T shape.
* **SOFTMAX** — row-wise, in place, three passes (max, exp+sum,
  normalize). Takes a scale uniform — attention folds 1/√d in there.
* **RELU** — computed the divergent way on purpose: SPLIT on (0 < x),
  positives keep their value in the then-path, the rest are zeroed in
  the else-path. Mixed-sign input executes under partial masks; the demo
  prints them.
* **Attention** is *composed*, not monolithic: MATMUL_T (scores) →
  SOFTMAX (scaled) → MATMUL (weighted sum), launched in sequence by
  `src/block.py` — the way a real inference stack composes primitives.
* **Transformer block** (`src/block.py`): QKV projections, attention,
  output projection, residual add, MLP (matmul → RELU → matmul),
  residual add. Single head; d_model 32, d_ff 64 in the demo.
* **Decode demo:** greedy generation twice from the same weights —
  once recomputing the full block over the whole sequence every step,
  once with a KV cache (prefill fills the cache; each step runs the
  block for one token and appends its K/V rows). Outputs are identical;
  the cycle/FLOP/byte counts are not.
* **Prefix/suffix KV reuse** (`run_decode_suffix_reuse` in
  `src/block.py`, demo: `python3 -m src.suffix_demo`): the pattern real
  serving systems use to share a common prompt prefix across requests.
  The prefix is prefilled ONCE into the KV cache; each of 3 branches
  then processes only its own suffix rows — one block pass whose K/V
  rows are appended to the cache at the prefix boundary
  (`block_forward_into_cache`), attention reading prefix and suffix
  together — and greedy-generates from there. It works because a
  token's K/V rows depend only on that token: the prefix rows a branch
  reads are exactly the rows it would have computed itself, so every
  branch's generated tokens are identical to running that branch alone
  (the tests prove this branch by branch). Measured in the saved run
  (8-token prefix, 3 branches with 3-token suffixes, 4 generated tokens
  each): reuse served all branches in **585,095 cycles, 483,880 FLOPs,
  624,032 DRAM bytes**; the same branches with no sharing (each
  prefilling prefix + suffix itself) cost **770,139 cycles, 774,048
  FLOPs, 686,976 DRAM bytes** — **1.32× fewer cycles, 1.60× fewer
  FLOPs, 1.10× fewer bytes**, for identical tokens.
* **Trace exporter** (`src/export_trace.py`): a host-side tool that
  runs three small workloads — the divergent RELU, one MATMUL launch,
  and a short cached decode (d_model 4, 2-token prompt, prefill + 3
  decode steps) — and writes their FULL per-instruction traces as JSON
  to `runs/traces/` (416 / 5,100 / 11,742 records). Field names match
  `TraceRecord` exactly, except `mask`, which is an integer with lane
  *l* as bit *l* (the form a consumer rendering lanes wants). It runs
  under `TRACE_CONFIG` (see Honest omissions).

## What it teaches

Every figure below is from the saved demo run; re-run and they recompute.

* **Elementwise work is memory-bound.** matadd: 0.08 FLOP/byte, 38.5% of
  core-cycles in memory states — the highest memory share on the board.
* **Reuse is what makes matmul different.** matmul: 2.29 FLOP/byte
  (~28× matadd) — weights re-read across rows hit L2, activations
  broadcast across a warp's lanes.
* **Arithmetic intensity** (FLOPs per DRAM byte) is the number that
  decides compute-bound vs memory-bound, and it is a property of the
  *schedule*, not just the math.
* **Prefill is compute-heavier; decode is memory-bound.** Same block,
  same weights: prefill over 16 tokens runs at 2.16 FLOP/byte (memory
  23.9% of core-cycles); cached decode at 0.62 FLOP/byte (memory 31.9%).
  One token at a time re-streams every weight for a single row of math.
* **The KV cache trades memory for recompute.** Identical tokens for
  2.51× fewer cycles and 4.19× fewer FLOPs in the demo; the cache itself
  is the memory you pay, re-read every step. Uncached decode's *higher*
  FLOP/byte (1.50) is redundant work, not efficiency — the cycle count
  is the tell.
* **A shared prefix is paid for once, whoever branches from it.** In
  the suffix-reuse run, 3 branches off one 8-token prefix cost 1.32×
  fewer cycles and 1.60× fewer FLOPs than the same 3 branches each
  prefilling the prefix themselves — identical tokens, the saving is
  exactly the skipped recompute. The suffix and the generated steps
  are never shared, because they are the part that actually differs;
  the saving grows with the prefix's share of the sequence and with
  the branch count.
* **Divergence costs the sum of both paths.** The RELU trace shows
  execution under partial masks (`00001011`, `00111010`, …): a warp pays
  for every path any of its lanes take.

## Analysis (`src/analysis.py`)

Computed from the trace, never from side counters: per-launch and total
cycles (busiest core), core-cycles split into math (EXECUTE of float
ops) vs memory (REQUEST/WAIT + memory EXECUTE) vs control (fetch/decode/
update + control EXECUTE), DRAM bytes, FLOPs, and FLOP/byte.

## Honest omissions — what this machine does NOT model

* **No pipelining, no instruction overlap, no warp scheduling.** Warps
  run one at a time to completion; latency is never hidden behind other
  warps' work. Consequence, visible in every table: control
  (fetch/decode/update + address math) is the largest cycle slice. Real
  GPUs overlap most of that away. The math-vs-memory balance and the
  intensity column are the signals that transfer; absolute cycles don't.
* **No tensor cores, no shared memory, no tiling.** Kernels are naive
  one-lane-per-output; the reuse the numbers show comes only from the
  L2 and warp broadcast. A tiled kernel would push matmul intensity
  much higher — that gap is itself the lesson about why tiling exists.
* **The L2 is a sketch:** direct-mapped, one shared instance, no L1, no
  MSHRs, no prefetch, stores simplified to write-through with a latency
  shortcut. Good enough to show compulsory vs capacity traffic; not a
  cache simulator.
* **Single-head attention, no causal mask, no positional encoding, no
  layernorm.** The block is the inference *shape* (projections,
  attention, residuals, MLP), not a trained model; weights are seeded
  random values and the generated tokens are meaningless by design.
* **Embedding lookup and the argmax sampler run host-side**, as data
  setup and readback — in real serving the sampler does sit outside the
  accelerator, but the embedding gather would be a kernel there.
* **Toy scales only** (d_model 32, seq 16, 6 decode steps) so the whole
  demo finishes in ~20 seconds in interpreted Python.
* **Prefix reuse is sequential and unmanaged.** Branches run one after
  another on one machine and one workspace — no concurrent batching,
  which is where real prefix caches earn much of their keep. There is
  no eviction and no paged/blocked cache management: the prefix is
  never evicted, and a later branch simply overwrites the earlier
  branch's suffix rows. Branches also inherit a warm L2 from the runs
  before them (real systems share the same hierarchy across requests
  on one accelerator, so the warmth is part of the mechanism — but it
  is in the measured numbers). Suffix tokens are forced host-side,
  like the sampler in `run_decode`. And the cycle saving is
  scale-dependent: cycle counts are per-launch busiest-core sums, so
  at toy widths the extra chunk launches can hide the saving even
  though FLOPs and bytes always drop — the test suite asserts the
  savings at d_model 16, where the skipped recompute dominates.
* **The trace exporter runs a differently-shaped machine.**
  `TRACE_CONFIG` (declared in `src/config.py`) is one warp per block
  instead of two; lanes, memory, and L2 are identical to the demo
  configuration, and every exported file states its full config. The
  reason is arithmetic: a full per-instruction trace of even a small
  decode is ~41k records (~7 MB of JSON) under the demo configuration,
  because at tiny launch sizes most blocks would spend half their
  trace on a second, fully-masked warp walking the same listing.
  One warp per block and small shapes bring the decode trace to
  11,742 records / ~1.8 MB.

## Layout

```
src/config.py     the declared configurations (one place):
                  DEMO_CONFIG, TRACE_CONFIG
src/isa.py        opcode table: costs, categories, FLOP counts
src/assembler.py  listings with labels -> executable programs
src/machine.py    dispatcher, warps, executor, L2, the append-only trace
src/kernels.py    MATADD / MATMUL / MATMUL_T / SOFTMAX / RELU listings
src/block.py      memory layout, attention composition, block, decode,
                  prefix/suffix KV reuse
src/reference.py  plain-Python references (outside the machine) for tests
src/analysis.py   trace -> cycles split, bytes, FLOPs, intensity
src/demo.py       the demo: python3 -m src.demo
src/suffix_demo.py  prefix/suffix reuse demo: python3 -m src.suffix_demo
src/export_trace.py full traces as JSON: python3 -m src.export_trace
tests/            15 tests: kernel vs reference, block vs reference,
                  cached == uncached decode, suffix reuse vs independent
                  branches, trace invariants
runs/             saved demo transcripts + traces/ (exported trace JSON)
```

Structure follows CLEAN/SOLID discipline: the machine core knows nothing
about transformers; kernels know nothing about analysis; analysis reads
only the trace; the block layer composes kernels and owns memory layout.
