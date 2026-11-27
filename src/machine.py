"""The machine: dispatcher, warps, executor, memory, and the Record.

Model (after tiny-gpu, with one deliberate difference):
  * Config is declared up front (config.py); kernels cannot change it.
  * The dispatcher admits one block per core at a time and runs it to
    completion. Warps inside a block run sequentially — there is NO warp
    scheduler and NO latency hiding (declared omission, see README).
  * Each warp has ONE program counter shared by its lanes, per-lane
    registers, and an active mask. Divergence is real: SPLIT pushes the
    current mask, the taken path executes under the true-mask, ELSE
    switches to the false-mask, JOIN reconverges. Both paths pay their
    cycles serially — exactly what tiny-gpu's per-thread PCs cannot show.
  * Every instruction walks FETCH -> DECODE -> [REQUEST -> WAIT] ->
    EXECUTE -> UPDATE. Memory states appear only for LOAD / STORE.
  * Memory cost: a warp access is charged for the DISTINCT addresses its
    active lanes touch, through a direct-mapped write-through L2. A full
    hit costs only the hit latency and moves no DRAM bytes; a miss pays
    DRAM latency plus line-fill bandwidth. Reported "bytes" are DRAM
    bytes — the traffic the memory system actually moves.
  * The trace is append-only and owned by the machine. Kernels receive no
    reference to it; the only writer is the executor below.
"""

import math
from collections import namedtuple

from .isa import OPS, MEMORY_OPS
from .analysis import analyze

TraceRecord = namedtuple(
    "TraceRecord",
    ["cycle", "core", "block", "warp", "pc", "state", "instr", "mask",
     "cycles", "cat", "flops", "bytes", "cache"],
)


class Trace:
    """Append-only record. `records` hands out an immutable snapshot."""

    def __init__(self):
        self._records = []

    def _append(self, rec):  # machine-internal; kernels never see a Trace
        self._records.append(rec)

    @property
    def records(self):
        return tuple(self._records)

    def __len__(self):
        return len(self._records)


class Warp:
    def __init__(self, cfg, block_id, warp_id, tid_base, num_threads, uniforms):
        self.block = block_id
        self.wid = warp_id
        self.tid_base = tid_base
        lanes = cfg.lanes_per_warp
        self.regs = [[0] * 16 for _ in range(lanes)]     # per-lane R0..R15
        self.uregs = [0] * 8                             # per-warp U0..U7
        for idx, val in (uniforms or {}).items():
            self.uregs[idx] = val
        self.preds = [[False] * lanes for _ in range(4)]  # per-lane P0..P3
        self.mask = [tid_base + l < num_threads for l in range(lanes)]
        self.upred = False
        self.pc = 0
        self.stack = []   # divergence frames
        self.done = False
        self.clock = 0    # set from the core clock when the warp starts


class Machine:
    def __init__(self, config, mem_words=1 << 16):
        self.cfg = config
        self.memory = [0.0] * mem_words
        self.trace = Trace()
        self.core_clock = [0] * config.cores
        self.history = []  # (launch name, Stats) in launch order
        # L2: direct-mapped; tag per line, None = invalid.
        self._l2_lines = config.l2_words // config.l2_line_words
        self._l2_tag = [None] * self._l2_lines

    def _l2_access(self, addrs, is_store):
        """Run one warp memory access through L2.

        Returns (wait_cycles, dram_bytes, cache_label). DRAM bytes are what
        analysis reports: line fills on load misses, and write-through
        traffic on stores. A load that hits every line costs only the hit
        latency; any miss pays full DRAM latency plus fill bandwidth.
        """
        cfg = self.cfg
        lines = {}
        for a in set(addrs):
            line = a // cfg.l2_line_words
            lines.setdefault(line % self._l2_lines, line)
        missed = 0
        for slot, line in lines.items():
            if self._l2_tag[slot] != line:
                missed += 1
                self._l2_tag[slot] = line
        if is_store:
            dram = len(set(addrs)) * cfg.word_bytes
            wait = (cfg.l2_hit_cycles if missed == 0 else
                    cfg.mem_latency_cycles + -(-dram // cfg.mem_bandwidth_bytes_per_cycle))
            return wait, dram, ("HIT" if missed == 0 else "MISS")
        if missed == 0:
            return cfg.l2_hit_cycles, 0, "HIT"
        dram = missed * cfg.l2_line_words * cfg.word_bytes
        wait = cfg.mem_latency_cycles + -(-dram // cfg.mem_bandwidth_bytes_per_cycle)
        return wait, dram, "MISS"

    # ---- host-side data movement (setup / readback; not traced, not timed) ----
    def load_data(self, addr, values):
        for i, v in enumerate(values):
            self.memory[addr + i] = v

    def read_data(self, addr, n):
        return list(self.memory[addr:addr + n])

    # ---- launch / dispatch ----
    def launch(self, program, num_threads, uniforms=None, name="kernel"):
        cfg = self.cfg
        blocks = -(-num_threads // cfg.block_threads)
        start = len(self.trace)
        for b in range(blocks):
            core = b % cfg.cores          # dispatcher: round-robin, one block
            for w in range(cfg.warps_per_core):   # per core, run to completion
                warp = Warp(cfg, b, w, b * cfg.block_threads + w * cfg.lanes_per_warp,
                            num_threads, uniforms)
                warp.clock = self.core_clock[core]
                self._run_warp(warp, program, core)
                self.core_clock[core] = warp.clock
        stats = analyze(self.trace.records[start:])
        self.history.append((name, stats))
        return stats

    # ---- executor ----
    def _emit(self, warp, core, state, instr, cycles, cat=None, flops=0,
              nbytes=0, cache=""):
        self.trace._append(TraceRecord(
            cycle=warp.clock, core=core, block=warp.block, warp=warp.wid,
            pc=warp.pc, state=state, instr=instr.text,
            mask="".join("1" if m else "0" for m in warp.mask),
            cycles=cycles, cat=cat, flops=flops, bytes=nbytes, cache=cache))
        warp.clock += cycles

    def _run_warp(self, warp, program, core):
        cfg = self.cfg
        while not warp.done:
            instr = program[warp.pc]
            op = instr.op
            cost, cat, flops_per_lane = OPS[op]
            self._emit(warp, core, "FETCH", instr, 1)
            self._emit(warp, core, "DECODE", instr, 1)
            if op in MEMORY_OPS:
                addrs = self._addresses(warp, instr)
                wait, dram, cache = self._l2_access(addrs, op == "STORE")
                self._emit(warp, core, "REQUEST", instr, 1, nbytes=dram,
                           cache=cache)
                self._emit(warp, core, "WAIT", instr, wait, cache=cache)
                self._do_memory(warp, instr, addrs)
                self._emit(warp, core, "EXECUTE", instr, cost, cat="memory")
                next_pc = warp.pc + 1
            else:
                active = sum(warp.mask)
                next_pc = self._execute(warp, instr)
                self._emit(warp, core, "EXECUTE", instr, cost, cat=cat,
                           flops=flops_per_lane * active)
            self._emit(warp, core, "UPDATE", instr, 1)
            warp.pc = next_pc

    def _addresses(self, warp, instr):
        # LOAD Rd, Raddr -> address register is args[1]; STORE Raddr, Rsrc -> args[0]
        addr_reg = instr.args[1][1] if instr.op == "LOAD" else instr.args[0][1]
        out = []
        for lane in range(self.cfg.lanes_per_warp):
            if warp.mask[lane]:
                a = int(warp.regs[lane][addr_reg])
                if not 0 <= a < len(self.memory):
                    raise IndexError(f"memory address {a} out of range")
                out.append(a)
        return out

    def _do_memory(self, warp, instr, addrs):
        lanes = [l for l in range(self.cfg.lanes_per_warp) if warp.mask[l]]
        if instr.op == "LOAD":
            dst = instr.args[0][1]
            for lane, a in zip(lanes, addrs):
                warp.regs[lane][dst] = self.memory[a]
        else:  # STORE Raddr, Rsrc
            src = instr.args[1][1]
            for lane, a in zip(lanes, addrs):
                self.memory[a] = warp.regs[lane][src]

    def _val(self, warp, lane, operand):
        kind, idx = operand
        if kind == "R":
            return warp.regs[lane][idx]
        if kind == "U":
            return warp.uregs[idx]
        if kind == "IMM":
            return idx
        raise ValueError(f"operand {operand} has no value")

    def _execute(self, warp, instr):
        """Run one non-memory instruction's semantics; return the next PC."""
        op, args = instr.op, instr.args
        lanes = range(self.cfg.lanes_per_warp)
        active = [l for l in lanes if warp.mask[l]]
        pc = warp.pc

        def set_lane(reg, fn):
            for l in active:
                warp.regs[l][reg] = fn(l)

        if op == "RET":
            warp.done = True
        elif op == "CONST":
            set_lane(args[0][1], lambda l: args[1][1])
        elif op == "MOV":
            set_lane(args[0][1], lambda l: self._val(warp, l, args[1]))
        elif op == "UCONST":
            warp.uregs[args[0][1]] = args[1][1]
        elif op == "UADDI":
            warp.uregs[args[0][1]] = warp.uregs[args[1][1]] + args[2][1]
        elif op == "U2L":
            set_lane(args[0][1], lambda l: warp.uregs[args[1][1]])
        elif op == "LANEID":
            set_lane(args[0][1], lambda l: l)
        elif op == "TID":
            set_lane(args[0][1], lambda l: warp.tid_base + l)
        elif op in ("ADD", "SUB", "MUL", "DIV", "MAX",
                    "IADD", "ISUB", "IMUL", "IDIV", "IMOD"):
            fn = {
                "ADD": lambda a, b: a + b, "SUB": lambda a, b: a - b,
                "MUL": lambda a, b: a * b, "DIV": lambda a, b: a / b,
                "MAX": lambda a, b: a if a >= b else b,
                "IADD": lambda a, b: int(a) + int(b),
                "ISUB": lambda a, b: int(a) - int(b),
                "IMUL": lambda a, b: int(a) * int(b),
                "IDIV": lambda a, b: int(a) // int(b),
                "IMOD": lambda a, b: int(a) % int(b),
            }[op]
            set_lane(args[0][1], lambda l: fn(self._val(warp, l, args[1]),
                                              self._val(warp, l, args[2])))
        elif op == "FMA":
            set_lane(args[0][1], lambda l: self._val(warp, l, args[1])
                     * self._val(warp, l, args[2]) + self._val(warp, l, args[3]))
        elif op == "EXP":
            set_lane(args[0][1], lambda l: math.exp(self._val(warp, l, args[1])))
        elif op == "CMP_LT":
            p = args[0][1]
            for l in active:
                warp.preds[p][l] = (self._val(warp, l, args[1])
                                    < self._val(warp, l, args[2]))
        elif op == "UCMP_LT":
            warp.upred = warp.uregs[args[0][1]] < warp.uregs[args[1][1]]
        elif op == "BRA":
            return args[0][1]
        elif op == "BRA_U":
            return args[0][1] if warp.upred else pc + 1
        elif op == "SPLIT":
            p = args[0][1]
            true_mask = [m and warp.preds[p][l] for l, m in enumerate(warp.mask)]
            false_mask = [m and not warp.preds[p][l] for l, m in enumerate(warp.mask)]
            if not any(true_mask):
                warp.stack.append({"mode": "else_only", "full": list(warp.mask)})
                return args[1][1]
            if not any(false_mask):
                warp.stack.append({"mode": "then_only", "full": list(warp.mask)})
                return pc + 1
            warp.stack.append({"mode": "split", "full": list(warp.mask),
                               "false": false_mask})
            warp.mask = true_mask
            return pc + 1
        elif op == "ELSE":
            frame = warp.stack[-1]
            if frame["mode"] == "split":
                warp.mask = frame["false"]
                frame["mode"] = "else_done"
                return pc + 1
            if frame["mode"] == "then_only":
                return args[0][1]  # skip the else path entirely
            raise RuntimeError("ELSE reached in else_only mode")
        elif op == "JOIN":
            frame = warp.stack.pop()
            warp.mask = frame["full"]
            return pc + 1
        else:
            raise ValueError(f"unknown op {op}")
        return pc + 1
