"""Trace exporter: dump full per-instruction traces of small runs as JSON.

    python3 -m src.export_trace    (from the software-gpu/ directory)

A host-side tool, like the demo: it runs small, bounded workloads on a
fresh machine each, reads the machine's append-only trace (it never
modifies the machine), and writes one JSON file per workload to
runs/traces/. The audience is anything that wants to walk a real trace
record by record — a visualizer, a notebook, a student — without
re-running the simulator.

Each file:
    {"kernel":  name of the workload,
     "shape":   what actually ran (sizes, prompt, steps),
     "config":  the declared machine configuration values,
     "records": [ one object per trace record, field names exactly as
                  in src/machine.py's TraceRecord ],
     "summary": the run's analysis totals (src/analysis.py, combined
                  over the run's launches)}

One encoding note: TraceRecord stores the active mask as a bit string
(lane 0 leftmost). In JSON the "mask" field is an integer instead —
bit l (value 2**l) is set exactly when lane l was active — which is
the form a consumer rendering lanes actually wants.

Runs use TRACE_CONFIG (declared in src/config.py): one warp per block,
everything else identical to the demo's configuration. Even so, shapes
are kept small so each file stays under ~2 MB; the shape note in every
file says exactly what ran.
"""

import json
import os
import random

from .config import TRACE_CONFIG
from .machine import Machine
from . import kernels, block
from .analysis import combine

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "runs", "traces")


def config_dict(cfg):
    return {
        "cores": cfg.cores,
        "warps_per_core": cfg.warps_per_core,
        "lanes_per_warp": cfg.lanes_per_warp,
        "block_threads": cfg.block_threads,
        "mem_latency_cycles": cfg.mem_latency_cycles,
        "mem_bandwidth_bytes_per_cycle": cfg.mem_bandwidth_bytes_per_cycle,
        "word_bytes": cfg.word_bytes,
        "l2_words": cfg.l2_words,
        "l2_bytes": cfg.l2_words * cfg.word_bytes,
        "l2_line_words": cfg.l2_line_words,
        "l2_hit_cycles": cfg.l2_hit_cycles,
    }


def record_dict(r):
    d = r._asdict()
    # TraceRecord's mask is a bit string, lane 0 leftmost. Emit it as an
    # integer with lane l as bit l (see module docstring).
    d["mask"] = sum(1 << l for l, on in enumerate(r.mask) if on == "1")
    return d


def export(name, kernel, shape, machine):
    records = [record_dict(r) for r in machine.trace.records]
    shape = dict(shape)
    shape["mask_encoding"] = ("record field 'mask' is an integer; "
                              "bit l (2**l) set means lane l was active")
    payload = {
        "kernel": kernel,
        "shape": shape,
        "config": config_dict(machine.cfg),
        "records": records,
        "summary": combine([s for _, s in machine.history])._asdict(),
    }
    path = os.path.join(OUT_DIR, name)
    with open(path, "w") as f:
        json.dump(payload, f, separators=(",", ":"))
    return path, len(records), os.path.getsize(path)


def run_relu():
    m = Machine(TRACE_CONFIG)
    rng = random.Random(7)
    n = 64
    m.load_data(0, [round(rng.uniform(-1, 1), 3) for _ in range(n)])
    m.launch(kernels.RELU, n, uniforms={0: 0}, name="relu")
    return m, {"n": n, "input": "64 mixed-sign values in [-1, 1), "
                                "seeded RNG (random.Random(7))"}


def run_matmul():
    m = Machine(TRACE_CONFIG)
    rng = random.Random(7)
    M, K, N = 8, 12, 10
    a = [round(rng.uniform(-1, 1), 3) for _ in range(M * K)]
    b = [round(rng.uniform(-1, 1), 3) for _ in range(K * N)]
    m.load_data(0, a)
    m.load_data(1024, b)
    m.launch(kernels.MATMUL, M * N,
             uniforms={0: 0, 1: 1024, 2: 2048, 3: M, 4: N, 5: K},
             name="matmul")
    return m, {"M": M, "K": K, "N": N,
               "note": "C = A @ B, one lane per output element"}


def run_decode_cached():
    # Small block dimensions: a full decode trace is ~41k records at
    # the test-suite's d=8 under the demo configuration, which breaks
    # the ~2 MB cap no matter the encoding.
    d, dff, vocab, max_seq = 4, 8, 8, 16
    prompt, gen_steps = [3, 1], 4  # prefill + 3 decode steps
    m = Machine(TRACE_CONFIG)
    w = {"d": d, "dff": dff, "vocab": vocab}
    ws = block.make_workspace(m, d, dff, vocab, max_seq)
    block.fill_weights(ws, w, random.Random(99))
    block.run_decode(ws, w, prompt, gen_steps, cached=True)
    return m, {"d_model": d, "d_ff": dff, "vocab": vocab,
               "prompt": prompt, "gen_steps": gen_steps,
               "note": "cached decode: prefill over the prompt, then "
                       "3 decode steps (4 tokens generated)"}


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    workloads = [
        ("relu.json", "RELU (divergent)", run_relu),
        ("matmul.json", "MATMUL", run_matmul),
        ("decode_cached.json", "decode, KV-cached (transformer block)",
         run_decode_cached),
    ]
    for fname, kernel, run in workloads:
        machine, shape = run()
        path, n_records, n_bytes = export(fname, kernel, shape, machine)
        print(f"{fname:<18} {n_records:>7,} records  {n_bytes:>9,} bytes  "
              f"-> {os.path.relpath(path)}")


if __name__ == "__main__":
    main()
