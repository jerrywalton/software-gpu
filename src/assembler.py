"""Assembler: kernel listings (tuples with LABEL markers) -> executable program.

Operand encoding after assembly:
  ('R', i)  per-lane register      ('U', i)  per-warp uniform register
  ('P', i)  per-lane predicate     ('IMM', v) immediate value
  ('PC', i) resolved branch target
"""

import re
from collections import namedtuple

Instr = namedtuple("Instr", ["op", "args", "text"])

_REG = re.compile(r"^([RUP])(\d+)$")


def _operand(tok, labels):
    if isinstance(tok, (int, float)):
        return ("IMM", tok)
    if isinstance(tok, str):
        m = _REG.match(tok)
        if m:
            return (m.group(1), int(m.group(2)))
        if tok in labels:
            return ("PC", labels[tok])
        raise ValueError(f"unresolved operand {tok!r}")
    raise ValueError(f"bad operand {tok!r}")


def assemble(listing):
    labels = {}
    pc = 0
    for item in listing:
        if item[0] == "LABEL":
            labels[item[1]] = pc
        else:
            pc += 1
    program = []
    for item in listing:
        if item[0] == "LABEL":
            continue
        op = item[0]
        args = tuple(_operand(t, labels) for t in item[1:])
        text = " ".join([op] + [str(t) for t in item[1:]])
        program.append(Instr(op, args, text))
    return program
