"""Plain-Python reference implementations, computed OUTSIDE the machine.

Tests compare the machine's output memory against these. Nothing here
touches the simulator; matrices are lists of row lists.
"""

import math


def matadd(a, b):
    return [[x + y for x, y in zip(ra, rb)] for ra, rb in zip(a, b)]


def matmul(a, b):
    m, k, n = len(a), len(b), len(b[0])
    return [[sum(a[i][t] * b[t][j] for t in range(k)) for j in range(n)]
            for i in range(m)]


def matmul_t(a, b):
    """A @ B^T where B is stored as rows: result[i][j] = sum_k A[i][k]*B[j][k]."""
    m, n, k = len(a), len(b), len(b[0])
    return [[sum(a[i][t] * b[j][t] for t in range(k)) for j in range(n)]
            for i in range(m)]


def softmax_rows(x, scale=1.0):
    out = []
    for row in x:
        scaled = [v * scale for v in row]
        mx = max(scaled)
        exps = [math.exp(v - mx) for v in scaled]
        s = sum(exps)
        out.append([e / s for e in exps])
    return out


def relu(x):
    return [[v if v > 0 else 0.0 for v in row] for row in x]


def attention(q, k, v):
    d = len(q[0])
    scores = matmul_t(q, k)
    probs = softmax_rows(scores, scale=1.0 / math.sqrt(d))
    return matmul(probs, v)


def transformer_block(x, w):
    q = matmul(x, w["Wq"])
    k = matmul(x, w["Wk"])
    v = matmul(x, w["Wv"])
    a = attention(q, k, v)
    o = matmul(a, w["Wo"])
    x1 = matadd(x, o)
    h = relu(matmul(x1, w["W1"]))
    y = matmul(h, w["W2"])
    return matadd(x1, y)
