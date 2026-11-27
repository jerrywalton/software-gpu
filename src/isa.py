"""Instruction set definition: opcodes, EXECUTE costs, categories, FLOP counts.

Categories decide how EXECUTE cycles are attributed in the analysis:
  math    — floating-point arithmetic
  memory  — LOAD / STORE (their REQUEST/WAIT cycles are memory too)
  control — everything else: register moves, integer address math, branches,
            divergence control, loop control
FETCH / DECODE / UPDATE cycles are always control; REQUEST / WAIT always memory.
"""

# op -> (execute_cycles, category, flops_per_active_lane)
OPS = {
    # register / constant moves (control)
    "CONST":  (1, "control", 0),
    "MOV":    (1, "control", 0),
    "UCONST": (1, "control", 0),
    "UADDI":  (1, "control", 0),
    "U2L":    (1, "control", 0),
    "LANEID": (1, "control", 0),
    "TID":    (1, "control", 0),
    # integer arithmetic — used for addresses and indices (control, no FLOPs)
    "IADD":   (1, "control", 0),
    "ISUB":   (1, "control", 0),
    "IMUL":   (1, "control", 0),
    "IDIV":   (4, "control", 0),
    "IMOD":   (4, "control", 0),
    # floating-point arithmetic (math)
    "ADD":    (1, "math", 1),
    "SUB":    (1, "math", 1),
    "MUL":    (1, "math", 1),
    "DIV":    (4, "math", 1),
    "FMA":    (1, "math", 2),
    "EXP":    (4, "math", 1),
    "MAX":    (1, "math", 1),
    # memory
    "LOAD":   (1, "memory", 0),
    "STORE":  (1, "memory", 0),
    # predicates and control flow (control)
    "CMP_LT":  (1, "control", 0),
    "UCMP_LT": (1, "control", 0),
    "BRA":     (1, "control", 0),
    "BRA_U":   (1, "control", 0),
    "SPLIT":   (1, "control", 0),
    "ELSE":    (1, "control", 0),
    "JOIN":    (1, "control", 0),
    "RET":     (1, "control", 0),
}

MEMORY_OPS = frozenset({"LOAD", "STORE"})

# Legal per-warp state sequences (tiny-gpu's shape). A memory instruction
# visits all six states; any other instruction skips REQUEST and WAIT.
LEGAL_NEXT = {
    "FETCH":   {"DECODE"},
    "DECODE":  {"REQUEST", "EXECUTE"},
    "REQUEST": {"WAIT"},
    "WAIT":    {"EXECUTE"},
    "EXECUTE": {"UPDATE"},
    "UPDATE":  {"FETCH"},   # or the warp ends (RET) — checked by the tests
}
