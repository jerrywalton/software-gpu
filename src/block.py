"""The transformer block and the decode loop, assembled from the kernels.

This module owns memory layout (a bump allocator over the machine's flat
memory) and launch composition. It contains no arithmetic of its own —
every number the model produces comes out of a kernel the machine ran.

Two decode strategies, same weights, same data:
  * uncached — every step recomputes the full block over the whole
    sequence, the way a naive generate() loop does.
  * cached   — prefill runs the block once over the prompt; the K and V
    matrices it computes ARE the cache. Each decode step then runs the
    block for the single new token, with attention reading K/V from the
    cache and appending the new token's K/V rows to it.
The last position's output is identical in both: attention rows are
independent, and the last row attends to exactly the same set of keys.

A third pattern is built from the same pieces (see run_decode_suffix_reuse):
  * shared prefix — prefill a common prefix ONCE; its cache rows are then
    reused by several branches, each processing only its own suffix rows
    (as one chunk) and generating from there. That is how real serving
    systems share a
    system prompt across requests (prefix caching). It works because of
    the same invariant: a token's K/V rows depend only on that token, so
    the prefix rows a branch reads are exactly the rows it would have
    computed itself, and the last row's output is unchanged.
"""

import math

from . import kernels
from .analysis import combine


class Workspace:
    """A machine plus a bump allocator and named buffers."""

    def __init__(self, machine):
        self.m = machine
        self.next_addr = 0
        self.buf = {}

    def alloc(self, name, n):
        addr = self.next_addr
        self.next_addr += n
        if self.next_addr > len(self.m.memory):
            raise MemoryError("workspace out of memory")
        self.buf[name] = addr
        return addr

    def write(self, name, rows):
        flat = [v for row in rows for v in row]
        self.m.load_data(self.buf[name], flat)

    def read(self, name, rows, cols):
        flat = self.m.read_data(self.buf[name], rows * cols)
        return [flat[i * cols:(i + 1) * cols] for i in range(rows)]


def _matmul(ws, prog, a, b, c, m, n, k, name):
    return ws.m.launch(prog, m * n,
                       uniforms={0: a, 1: b, 2: c, 3: m, 4: n, 5: k}, name=name)


def attention_on_machine(ws, q, k, v, s, o, q_rows, kv_rows, d, tag):
    """scores = Q @ K^T ; softmax with 1/sqrt(d) ; out = probs @ V."""
    st = []
    st.append(_matmul(ws, kernels.MATMUL_T, q, k, s, q_rows, kv_rows, d,
                      f"{tag}:scores"))
    st.append(ws.m.launch(kernels.SOFTMAX, q_rows,
                          uniforms={0: s, 1: kv_rows, 2: 1.0 / math.sqrt(d)},
                          name=f"{tag}:softmax"))
    st.append(_matmul(ws, kernels.MATMUL, s, v, o, q_rows, d, kv_rows,
                      f"{tag}:weighted-sum"))
    return st


def block_forward(ws, w, x_addr, seq, k_out=None, v_out=None, tag="block"):
    """One transformer block over `seq` rows at x_addr.

    Writes the result into the X2 scratch buffer and returns
    (x2_addr, [Stats]). If k_out / v_out are given, the K and V matrices
    are written there instead of scratch (that is how prefill fills the
    KV cache: the buffers it fills simply become the cache).
    """
    d, dff = w["d"], w["dff"]
    b = ws.buf
    k_addr = k_out if k_out is not None else b["K"]
    v_addr = v_out if v_out is not None else b["V"]
    st = []
    st.append(_matmul(ws, kernels.MATMUL, x_addr, b["Wq"], b["Q"], seq, d, d, f"{tag}:Q"))
    st.append(_matmul(ws, kernels.MATMUL, x_addr, b["Wk"], k_addr, seq, d, d, f"{tag}:K"))
    st.append(_matmul(ws, kernels.MATMUL, x_addr, b["Wv"], v_addr, seq, d, d, f"{tag}:V"))
    st += attention_on_machine(ws, b["Q"], k_addr, v_addr, b["S"], b["A"],
                               seq, seq, d, f"{tag}:attn")
    st.append(_matmul(ws, kernels.MATMUL, b["A"], b["Wo"], b["O"], seq, d, d, f"{tag}:Wo"))
    st.append(ws.m.launch(kernels.MATADD, seq * d,
                          uniforms={0: x_addr, 1: b["O"], 2: b["X1"], 3: seq * d},
                          name=f"{tag}:residual1"))
    st.append(_matmul(ws, kernels.MATMUL, b["X1"], b["W1"], b["H"], seq, dff, d, f"{tag}:W1"))
    st.append(ws.m.launch(kernels.RELU, seq * dff, uniforms={0: b["H"]},
                          name=f"{tag}:relu"))
    st.append(_matmul(ws, kernels.MATMUL, b["H"], b["W2"], b["Y"], seq, d, dff, f"{tag}:W2"))
    st.append(ws.m.launch(kernels.MATADD, seq * d,
                          uniforms={0: b["X1"], 1: b["Y"], 2: b["X2"], 3: seq * d},
                          name=f"{tag}:residual2"))
    return b["X2"], st


def cached_step(ws, w, x_addr, cache_len, tag="step"):
    """Block forward for ONE new token against a KV cache of cache_len rows.

    The token's K and V rows are written straight into the cache buffers
    at row `cache_len`; attention then reads cache_len+1 rows.
    """
    d, dff = w["d"], w["dff"]
    b = ws.buf
    k_row = b["Kcache"] + cache_len * d
    v_row = b["Vcache"] + cache_len * d
    st = []
    st.append(_matmul(ws, kernels.MATMUL, x_addr, b["Wq"], b["Q"], 1, d, d, f"{tag}:Q"))
    st.append(_matmul(ws, kernels.MATMUL, x_addr, b["Wk"], k_row, 1, d, d, f"{tag}:K"))
    st.append(_matmul(ws, kernels.MATMUL, x_addr, b["Wv"], v_row, 1, d, d, f"{tag}:V"))
    st += attention_on_machine(ws, b["Q"], b["Kcache"], b["Vcache"], b["S"],
                               b["A"], 1, cache_len + 1, d, f"{tag}:attn")
    st.append(_matmul(ws, kernels.MATMUL, b["A"], b["Wo"], b["O"], 1, d, d, f"{tag}:Wo"))
    st.append(ws.m.launch(kernels.MATADD, d,
                          uniforms={0: x_addr, 1: b["O"], 2: b["X1"], 3: d},
                          name=f"{tag}:residual1"))
    st.append(_matmul(ws, kernels.MATMUL, b["X1"], b["W1"], b["H"], 1, dff, d, f"{tag}:W1"))
    st.append(ws.m.launch(kernels.RELU, dff, uniforms={0: b["H"]}, name=f"{tag}:relu"))
    st.append(_matmul(ws, kernels.MATMUL, b["H"], b["W2"], b["Y"], 1, d, dff, f"{tag}:W2"))
    st.append(ws.m.launch(kernels.MATADD, d,
                          uniforms={0: b["X1"], 1: b["Y"], 2: b["X2"], 3: d},
                          name=f"{tag}:residual2"))
    return b["X2"], st


def _next_token(ws, w, x2_addr, seq, stats, tag):
    """logits = last row of X2 @ Wvoc ; argmax on the host (as in real serving,
    the sampler sits outside the accelerator)."""
    d, vocab = w["d"], w["vocab"]
    last = x2_addr + (seq - 1) * d
    stats.append(_matmul(ws, kernels.MATMUL, last, ws.buf["Wvoc"], ws.buf["logits"],
                         1, vocab, d, f"{tag}:logits"))
    logits = ws.m.read_data(ws.buf["logits"], vocab)
    return max(range(vocab), key=lambda i: logits[i])


def run_decode(ws, w, prompt_tokens, gen_steps, cached):
    """Generate gen_steps tokens greedily. Returns (tokens, Stats)."""
    d = w["d"]
    b = ws.buf
    emb = w["embeddings"]  # list of rows, host-side table
    stats = []
    generated = []

    if not cached:
        tokens = list(prompt_tokens)
        for step in range(gen_steps):
            ws.write("X", [emb[t] for t in tokens])
            x2, st = block_forward(ws, w, b["X"], len(tokens), tag=f"gen{step}")
            stats += st
            nxt = _next_token(ws, w, x2, len(tokens), stats, f"gen{step}")
            generated.append(nxt)
            tokens.append(nxt)
        return generated, combine(stats)

    # cached: prefill the prompt in one block pass; its K/V buffers are the cache
    ws.write("X", [emb[t] for t in prompt_tokens])
    x2, st = block_forward(ws, w, b["X"], len(prompt_tokens),
                           k_out=b["Kcache"], v_out=b["Vcache"], tag="prefill")
    stats += st
    cache_len = len(prompt_tokens)
    nxt = _next_token(ws, w, x2, cache_len, stats, "prefill")
    generated.append(nxt)
    for step in range(gen_steps - 1):
        ws.write("Xtok", [emb[nxt]])
        x2, st = cached_step(ws, w, b["Xtok"], cache_len, tag=f"decode{step}")
        stats += st
        cache_len += 1
        nxt = _next_token(ws, w, x2, 1, stats, f"decode{step}")
        generated.append(nxt)
    return generated, combine(stats)


def prefill_to_cache(ws, w, tokens, tag="prefill"):
    """Run the block over `tokens` once, writing K/V into the cache buffers.

    The buffers it fills ARE the cache (same trick as run_decode's cached
    path). Returns (x2_addr, [Stats]); the cache then holds len(tokens)
    rows, ready to be read by cached_step or shared by branches.
    """
    ws.write("X", [w["embeddings"][t] for t in tokens])
    return block_forward(ws, w, ws.buf["X"], len(tokens),
                         k_out=ws.buf["Kcache"], v_out=ws.buf["Vcache"],
                         tag=tag)


def feed_token(ws, w, token, cache_len, tag="step"):
    """Run one already-chosen token through the block against the cache.

    The token's K/V rows are appended at row `cache_len`; returns
    (x2_addr, [Stats]) whose single output row predicts the next token.
    Choosing the token is the host's job (forced suffix or the sampler),
    exactly as in run_decode.
    """
    ws.write("Xtok", [w["embeddings"][token]])
    return cached_step(ws, w, ws.buf["Xtok"], cache_len, tag=tag)


def block_forward_into_cache(ws, w, x_addr, seq, cache_len, tag="chunk"):
    """One block pass over `seq` NEW rows, appended to a populated cache.

    The new rows' K and V are written into the cache at row `cache_len`,
    and attention reads all cache_len + seq rows — the new rows attend to
    the cached prefix and to each other, exactly as they would in a full
    prefill (attention rows are independent; there is no causal mask).
    This is the chunk a serving stack runs for the uncached tail of a
    prompt whose prefix it already holds. Writes the block output into
    the X2 scratch buffer; returns (x2_addr, [Stats]).
    """
    d, dff = w["d"], w["dff"]
    b = ws.buf
    k_addr = b["Kcache"] + cache_len * d
    v_addr = b["Vcache"] + cache_len * d
    st = []
    st.append(_matmul(ws, kernels.MATMUL, x_addr, b["Wq"], b["Q"], seq, d, d, f"{tag}:Q"))
    st.append(_matmul(ws, kernels.MATMUL, x_addr, b["Wk"], k_addr, seq, d, d, f"{tag}:K"))
    st.append(_matmul(ws, kernels.MATMUL, x_addr, b["Wv"], v_addr, seq, d, d, f"{tag}:V"))
    st += attention_on_machine(ws, b["Q"], b["Kcache"], b["Vcache"], b["S"],
                               b["A"], seq, cache_len + seq, d, f"{tag}:attn")
    st.append(_matmul(ws, kernels.MATMUL, b["A"], b["Wo"], b["O"], seq, d, d, f"{tag}:Wo"))
    st.append(ws.m.launch(kernels.MATADD, seq * d,
                          uniforms={0: x_addr, 1: b["O"], 2: b["X1"], 3: seq * d},
                          name=f"{tag}:residual1"))
    st.append(_matmul(ws, kernels.MATMUL, b["X1"], b["W1"], b["H"], seq, dff, d, f"{tag}:W1"))
    st.append(ws.m.launch(kernels.RELU, seq * dff, uniforms={0: b["H"]},
                          name=f"{tag}:relu"))
    st.append(_matmul(ws, kernels.MATMUL, b["H"], b["W2"], b["Y"], seq, d, dff, f"{tag}:W2"))
    st.append(ws.m.launch(kernels.MATADD, seq * d,
                          uniforms={0: b["X1"], 1: b["Y"], 2: b["X2"], 3: seq * d},
                          name=f"{tag}:residual2"))
    return b["X2"], st


def run_branch_from_cache(ws, w, suffix_tokens, cache_len, gen_steps,
                          stats, tag):
    """Continue ONE branch from a cache that already holds cache_len rows.

    Processes the branch's own suffix as one block pass (its K/V rows are
    appended to the cache), then greedy-generates gen_steps tokens.
    Per-launch Stats are appended into `stats`; returns the generated
    tokens. Requires at least one suffix token: the branch must process a
    token of its own before anything can be sampled for it.

    Branches run one after another on the same workspace: a later branch
    overwrites the earlier branch's suffix rows (they start at the same
    cache_len) and never touches the rows below it — the shared prefix.
    """
    if not suffix_tokens:
        raise ValueError("a branch needs at least one suffix token")
    generated = []
    ws.write("X", [w["embeddings"][t] for t in suffix_tokens])
    x2, st = block_forward_into_cache(ws, w, ws.buf["X"], len(suffix_tokens),
                                      cache_len, tag=f"{tag}:suffix")
    stats += st
    cache_len += len(suffix_tokens)
    nxt = _next_token(ws, w, x2, len(suffix_tokens), stats, f"{tag}:sample")
    generated.append(nxt)
    for step in range(gen_steps - 1):
        x2, st = feed_token(ws, w, nxt, cache_len, tag=f"{tag}:gen{step}")
        stats += st
        cache_len += 1
        nxt = _next_token(ws, w, x2, 1, stats, f"{tag}:gen{step}")
        generated.append(nxt)
    return generated


def run_decode_suffix_reuse(ws, w, prefix_tokens, branch_suffixes,
                            gen_steps):
    """Prefix/suffix KV reuse across branches sharing one prompt prefix.

    Prefills prefix_tokens ONCE into the cache, then runs each branch in
    branch_suffixes from that shared cache: the branch processes only its
    own suffix rows and greedy-generates gen_steps tokens. Returns
    (list of per-branch generated token lists, combined Stats) — the
    Stats cover the single shared prefill plus every branch, which is
    the honest total cost of serving all branches this way.

    Preconditions: len(prefix) + len(suffix) + gen_steps - 1 must fit
    the workspace's max_seq for every branch.
    """
    stats = []
    _, st = prefill_to_cache(ws, w, prefix_tokens, tag="prefix")
    stats += st
    branches = []
    for bi, suffix in enumerate(branch_suffixes):
        branches.append(run_branch_from_cache(
            ws, w, suffix, len(prefix_tokens), gen_steps, stats,
            tag=f"branch{bi}"))
    return branches, combine(stats)


def make_workspace(machine, d, dff, vocab, max_seq):
    """Allocate every buffer the block and decode loop need."""
    ws = Workspace(machine)
    ws.alloc("Wq", d * d); ws.alloc("Wk", d * d); ws.alloc("Wv", d * d)
    ws.alloc("Wo", d * d)
    ws.alloc("W1", d * dff); ws.alloc("W2", dff * d)
    ws.alloc("Wvoc", d * vocab)
    ws.alloc("X", max_seq * d)
    ws.alloc("Xtok", d)
    ws.alloc("Q", max_seq * d)
    ws.alloc("K", max_seq * d); ws.alloc("V", max_seq * d)
    ws.alloc("Kcache", max_seq * d); ws.alloc("Vcache", max_seq * d)
    ws.alloc("S", max_seq * max_seq)
    ws.alloc("A", max_seq * d)
    ws.alloc("O", max_seq * d)
    ws.alloc("X1", max_seq * d); ws.alloc("X2", max_seq * d)
    ws.alloc("H", max_seq * dff); ws.alloc("Y", max_seq * d)
    ws.alloc("logits", vocab)
    return ws


def fill_weights(ws, w, rng):
    """Deterministic small weights from a seeded RNG (host-side setup)."""
    d, dff, vocab = w["d"], w["dff"], w["vocab"]

    def mat(rows, cols, lo=-0.5, hi=0.5):
        return [[round(rng.uniform(lo, hi), 3) for _ in range(cols)]
                for _ in range(rows)]

    ws.write("Wq", mat(d, d)); ws.write("Wk", mat(d, d)); ws.write("Wv", mat(d, d))
    ws.write("Wo", mat(d, d))
    ws.write("W1", mat(d, dff)); ws.write("W2", mat(dff, d))
    ws.write("Wvoc", mat(d, vocab))
    w["embeddings"] = mat(vocab, d, lo=-1.0, hi=1.0)
    return w
