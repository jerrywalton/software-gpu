"""Kernels, written as assembly listings and executed by the machine.

These are programs for the simulated GPU, not Python functions: each one is
a listing of ISA instructions (see isa.py) that the assembler turns into a
program and the machine executes warp by warp, state by state. Uniform
register conventions are documented per kernel.

Attention is deliberately NOT a monolithic kernel: it is composed in
block.py from MATMUL_T (scores), SOFTMAX (with the 1/sqrt(d) scale folded
in as a uniform), and MATMUL (weighted sum) — the way a real inference
stack composes it from primitives.
"""

from .assembler import assemble

# ---------------------------------------------------------------- matadd
# C[i] = A[i] + B[i].  Uniforms: U0=&A, U1=&B, U2=&C, U3=n.
# The bounds guard (i < n) runs through SPLIT/ELSE/JOIN, so the tail block
# demonstrates divergence machinery even though its else path is empty.
MATADD = assemble([
    ("TID", "R0"),
    ("U2L", "R1", "U3"),
    ("CMP_LT", "P0", "R0", "R1"),
    ("SPLIT", "P0", "join"),
    ("U2L", "R2", "U0"), ("IADD", "R2", "R2", "R0"), ("LOAD", "R5", "R2"),
    ("U2L", "R2", "U1"), ("IADD", "R2", "R2", "R0"), ("LOAD", "R6", "R2"),
    ("ADD", "R7", "R5", "R6"),
    ("U2L", "R2", "U2"), ("IADD", "R2", "R2", "R0"), ("STORE", "R2", "R7"),
    ("ELSE", "join"),
    ("LABEL", "join"),
    ("JOIN",),
    ("RET",),
])

# ---------------------------------------------------------------- matmul
# C = A @ B, row-major. A is MxK, B is KxN, C is MxN.
# Uniforms: U0=&A, U1=&B, U2=&C, U3=M, U4=N, U5=K. One lane = one C element.
# The k-loop is pointer-incremented (Aptr += 1, Bptr += stride) and
# bottom-tested, the way a hand-written kernel does it; requires K >= 1.
_MATMUL_PROLOGUE = [
    ("TID", "R0"),
    ("U2L", "R1", "U4"),               # N
    ("IDIV", "R2", "R0", "R1"),        # i
    ("IMOD", "R3", "R0", "R1"),        # j
    ("CONST", "R4", 0.0),              # acc
    ("CONST", "R11", 1),               # unit stride
    ("U2L", "R8", "U5"),               # K
    ("IMUL", "R5", "R2", "R8"),        # i*K
    ("U2L", "R10", "U0"),
    ("IADD", "R5", "R5", "R10"),       # R5 = &A[i,0]
    ("UCONST", "U6", 0),               # k = 0
]
_MATMUL_LOOP_TAIL = [
    ("FMA", "R4", "R7", "R8", "R4"),
    ("IADD", "R5", "R5", "R11"),       # Aptr += 1
    ("UADDI", "U6", "U6", 1),
    ("UCMP_LT", "U6", "U5"),
    ("BRA_U", "kloop"),
    ("IMUL", "R5", "R2", "R1"),        # i*N
    ("IADD", "R5", "R5", "R3"),
    ("U2L", "R10", "U2"),
    ("IADD", "R5", "R5", "R10"),
    ("STORE", "R5", "R4"),
    ("RET",),
]

# B row-major KxN: B[k,j] at B + k*N + j; B pointer starts at &B[0,j], stride N.
MATMUL = assemble(_MATMUL_PROLOGUE + [
    ("U2L", "R10", "U1"),
    ("IADD", "R6", "R3", "R10"),       # R6 = &B[0,j]
    ("LABEL", "kloop"),
    ("LOAD", "R7", "R5"),              # A[i,k]
    ("LOAD", "R8", "R6"),              # B[k,j]
    ("IADD", "R6", "R6", "R1"),        # Bptr += N
] + _MATMUL_LOOP_TAIL)

# B stored as NxK row-major (i.e. B^T): B[j,k] at B + j*K + k; stride 1.
# This is the QK^T shape: scores = Q @ K^T with K stored seq x d.
MATMUL_T = assemble(_MATMUL_PROLOGUE + [
    ("IMUL", "R6", "R3", "R8"),        # j*K
    ("U2L", "R10", "U1"),
    ("IADD", "R6", "R6", "R10"),       # R6 = &B[j,0]
    ("LABEL", "kloop"),
    ("LOAD", "R7", "R5"),              # A[i,k]
    ("LOAD", "R8", "R6"),              # B[j,k]
    ("IADD", "R6", "R6", "R11"),       # Bptr += 1
] + _MATMUL_LOOP_TAIL)

# ---------------------------------------------------------------- softmax
# Row-wise softmax, in place. Uniforms: U0=&X, U1=cols, U2=scale (float).
# One lane = one row. Three passes over the row: max, exp+sum, normalize.
# The scale uniform is where attention folds in 1/sqrt(d).
def _pass(label, body):
    return [
        ("UCONST", "U3", 0),
        ("LABEL", label),
        ("UCMP_LT", "U3", "U1"),
        ("BRA_U", label + "b"),
        ("BRA", label + "d"),
        ("LABEL", label + "b"),
    ] + body + [
        ("UADDI", "U3", "U3", 1),
        ("BRA", label),
        ("LABEL", label + "d"),
    ]


_LOADX = [("U2L", "R5", "U3"), ("IADD", "R6", "R1", "R5"), ("LOAD", "R7", "R6")]

SOFTMAX = assemble(
    [("TID", "R0"),
     ("U2L", "R2", "U1"),              # cols
     ("IMUL", "R1", "R0", "R2"),       # row offset
     ("U2L", "R3", "U0"),
     ("IADD", "R1", "R1", "R3"),       # R1 = row start address
     ("U2L", "R10", "U2"),             # scale
     ("CONST", "R4", -1e30)]           # running max
    + _pass("p1", _LOADX + [("MUL", "R7", "R7", "R10"), ("MAX", "R4", "R4", "R7")])
    + [("CONST", "R8", 0.0)]           # running sum
    + _pass("p2", _LOADX + [("MUL", "R7", "R7", "R10"), ("SUB", "R7", "R7", "R4"),
                            ("EXP", "R7", "R7"), ("ADD", "R8", "R8", "R7"),
                            ("STORE", "R6", "R7")])
    + _pass("p3", _LOADX + [("DIV", "R7", "R7", "R8"), ("STORE", "R6", "R7")])
    + [("RET",)]
)

# ---------------------------------------------------------------- relu
# In place: X[i] = max(X[i], 0), computed the divergent way on purpose:
# SPLIT on (0 < x); the positive lanes keep their value in the then path,
# the rest fall to the else path and are zeroed. On mixed-sign data both
# paths execute serially under complementary masks — divergence, visible
# in the trace.  Uniforms: U0=&X. One lane = one element.
RELU = assemble([
    ("TID", "R0"),
    ("U2L", "R1", "U0"),
    ("IADD", "R1", "R1", "R0"),        # address
    ("LOAD", "R2", "R1"),              # x
    ("CONST", "R3", 0.0),
    ("CMP_LT", "P0", "R3", "R2"),      # P0 = (0 < x)
    ("SPLIT", "P0", "else"),
    ("ELSE", "join"),                  # then path: keep x (nothing to do)
    ("LABEL", "else"),
    ("CONST", "R2", 0.0),
    ("LABEL", "join"),
    ("JOIN",),
    ("STORE", "R1", "R2"),
    ("RET",),
])
