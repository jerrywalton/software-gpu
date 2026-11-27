"""Declared machine configuration — the Device Control Register of this machine.

Everything about the simulated GPU's shape is declared here, in one place,
before anything runs. Kernels read these numbers; they never set them.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class MachineConfig:
    cores: int = 4                 # compute cores; dispatcher admits one block per core at a time
    warps_per_core: int = 2        # warps in one block (a block is what a core runs)
    lanes_per_warp: int = 8        # SIMD lanes sharing one PC per warp
    mem_latency_cycles: int = 10   # fixed cost of any memory request that misses L2
    mem_bandwidth_bytes_per_cycle: int = 16  # sustained DRAM bandwidth
    word_bytes: int = 4            # one memory word = one float32
    # L2 cache: direct-mapped, write-through, shared by all cores, persists
    # across launches on the same machine (as L2 does on real hardware).
    l2_words: int = 2048           # 8 KB
    l2_line_words: int = 8         # 32-byte lines
    l2_hit_cycles: int = 2         # WAIT cost of an access that fully hits

    @property
    def block_threads(self) -> int:
        return self.warps_per_core * self.lanes_per_warp


# The configuration the demo and tests run under.
DEMO_CONFIG = MachineConfig()

# The configuration the trace exporter (src/export_trace.py) runs under.
# One warp per block instead of two: at the tiny launch sizes the
# exporter uses, most blocks would otherwise spend half their trace on
# a second, fully-masked warp walking the same listing, and a FULL
# per-instruction trace of even a small decode breaks the exporter's
# ~2 MB file budget. Everything else — lanes, memory, L2 — is identical
# to DEMO_CONFIG, and every exported file states its config in full.
TRACE_CONFIG = MachineConfig(warps_per_core=1)
