"""Analysis: turn trace records into the numbers the lessons hang on.

Everything here is computed FROM the trace — the same record a student
reads — never from side counters in the executor.

  cycles     wall-clock cycles of the launch: because blocks on different
             cores run concurrently, this is the busiest core's busy time.
  math / memory / control
             core-cycles (summed over cores) split by where they went:
             EXECUTE of arithmetic = math; REQUEST + WAIT + EXECUTE of
             LOAD/STORE = memory; FETCH/DECODE/UPDATE + control EXECUTE =
             control. Their sum is total core-cycles, >= cycles.
  bytes      DRAM bytes actually moved: L2 line fills on load misses plus
             write-through store traffic, counted at REQUEST time. (Bytes
             served by an L2 hit are not DRAM traffic and are not counted —
             that asymmetry is exactly what arithmetic intensity measures.)
  flops      floating-point operations executed by active lanes.
  intensity  flops / byte — the arithmetic-intensity number that decides
             whether a kernel is compute-bound or memory-bound.
"""

from collections import namedtuple

Stats = namedtuple("Stats", ["cycles", "math", "memory", "control",
                             "bytes", "flops", "intensity"])


def analyze(records):
    math = memory = control = flops = nbytes = 0
    per_core = {}
    for r in records:
        per_core[r.core] = per_core.get(r.core, 0) + r.cycles
        if r.state in ("FETCH", "DECODE", "UPDATE"):
            control += r.cycles
        elif r.state in ("REQUEST", "WAIT"):
            memory += r.cycles
        elif r.state == "EXECUTE":
            if r.cat == "math":
                math += r.cycles
            elif r.cat == "memory":
                memory += r.cycles
            else:
                control += r.cycles
        flops += r.flops
        nbytes += r.bytes
    cycles = max(per_core.values()) if per_core else 0
    return Stats(cycles=cycles, math=math, memory=memory, control=control,
                 bytes=nbytes, flops=flops,
                 intensity=(flops / nbytes) if nbytes else 0.0)


def combine(stats_list):
    """Sum a list of per-launch Stats (launches run one after another)."""
    if not stats_list:
        return Stats(0, 0, 0, 0, 0, 0, 0.0)
    cycles = sum(s.cycles for s in stats_list)
    math = sum(s.math for s in stats_list)
    memory = sum(s.memory for s in stats_list)
    control = sum(s.control for s in stats_list)
    nbytes = sum(s.bytes for s in stats_list)
    flops = sum(s.flops for s in stats_list)
    return Stats(cycles, math, memory, control, nbytes, flops,
                 (flops / nbytes) if nbytes else 0.0)
