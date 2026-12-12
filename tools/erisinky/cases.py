"""Decode-path cases for erisinky's kernels.metal: inputs, geometry and NumPy references.

Geometry (threadgroups x threads) is the one engine.rs uses in its decode step:
  k_embed 1 TG x 256 | k_mv ceil(rows/8) x 128 | k_topk 1 x 32 | k_norm (jobs, tokens) x 256
  k_ctrl_down (nC*16, tokens) x 128 | k_ctrl_apply (E/32, nC, tokens) x 256 | k_mix (jobs, tokens) x 768
  k_attn (nsplit, NKV) x 128 | k_attn_combine NH x 128 | k_moe_gu (FF/4, TOPK) x 128
  k_moe_down E/4 x 64 | k_argmax1 G x 1024, k_argmax2 1 x 32 | k_loopcd_hidden / k_buf_copy_f32 ceil(n/256) x 256
Where a weight matrix would be hundreds of megabytes the case dispatches a prefix of the grid
(noted in the case) and lays the data out so that the touched rows are real.
"""
from __future__ import annotations

import numpy as np

from common import (E, EXT, FF, HD, NEXP, NH, NKV, NREL, TOPK, Case, Out, bf16_bytes, bf16_to_f32, dq_q4k, dq_q5_0,
                    dq_q6k, dq_q8_0, f32b, make_q4k, make_q5_0, make_q6k, make_q8_0, pad_to, pk, put)

SIG = lambda x: 1.0 / (1.0 + np.exp(-x))
C5 = 0.4472135954999579


def f32_arr(n):
    return bytearray(4 * n)


# ------------------------------------------------------------------ embed
def embed(kind: str) -> Case:
    rng = np.random.default_rng(100 if kind == "q8_0" else 101)
    ntok_rows = 5
    if kind == "q8_0":
        blocks = make_q8_0(rng, ntok_rows, E // 32)
        dq, row_bytes = dq_q8_0(blocks), (E // 32) * 34
    else:
        blocks = make_q4k(rng, ntok_rows, E // 256)
        dq, row_bytes = dq_q4k(blocks), (E // 256) * 144
    off = 4096
    W = bytearray(off + ntok_rows * row_bytes)
    put(W, off, blocks.tobytes())
    norm_w = rng.uniform(0.5, 1.5, E).astype(np.float32)
    PB = bytearray(8192 + 4 * E)
    put(PB, 8192, f32b(norm_w))
    toks = np.array([3, 1], dtype="<i4")           # tok_index 1 -> tokens [1, ...]: use two TGs: toks[1+0], toks[1+1]
    toks = np.array([9, 3, 1], dtype="<i4")
    tok_index, eps = 1, 1e-6
    out0, out1 = 0, 2 * E + 64
    A = bytearray(4 * (out1 + 2 * E))
    exp = []
    for t in (3, 1):
        v = dq[t]
        exp.append(v * (1.0 / np.sqrt((v * v).sum() / E + eps)) * norm_w)
    exp = np.concatenate(exp)
    args = pk(off, 0, row_bytes, 8192, out0, out1, tok_index, eps)
    return Case(f"embed_{kind}", "k_embed", (2, 1, 1), (256, 1, 1),
                {0: bytes(W), 1: bytes(PB), 2: bytes(A), 5: args, 6: toks.tobytes()},
                [Out(2, "f32", exp, out0, 1e-5, 1e-4, label="out0"), Out(2, "f32", exp, out1, 1e-5, 1e-4, label="out1")],
                f"2 tokens through the {kind} embedding row + RMSNorm(token_embd_norm)")


# ------------------------------------------------------------------ mv
def _mv_weights(rng, wtype, nrows, K):
    if wtype == 12:
        b = make_q4k(rng, nrows, K // 256)
        return b.tobytes(), dq_q4k(b), (K // 256) * 144
    if wtype == 14:
        b = make_q6k(rng, nrows, K // 256)
        return b.tobytes(), dq_q6k(b), (K // 256) * 210
    if wtype == 8:
        b = make_q8_0(rng, nrows, K // 32)
        return b.tobytes(), dq_q8_0(b), (K // 32) * 34
    w = rng.normal(0, 0.05, (nrows, K)).astype(np.float32)
    return b"".join(bf16_bytes(r) for r in w), np.stack([bf16_to_f32(bf16_bytes(r)) for r in w]).astype(np.float64), K * 2


def _seg(w_lo, w_hi, row_bytes, wtype, nrows, K, tg_start, in_off, out_off, epi, res_off=-1, cs_off=0, convw_off=0):
    return pk(w_lo, w_hi, row_bytes, wtype, nrows, K, tg_start, in_off,
              -1, -1, -1, 0,                       # in2_off, norm_off, ss_off, ss_n (unused by k_mv)
              out_off, epi, res_off, cs_off, convw_off, 0, 0, 0)


def mv(wtype: int, nrows: int, K: int, epi: int, name: str) -> Case:
    rng = np.random.default_rng(200 + wtype * 7 + epi)
    wbytes, wdq, row_bytes = _mv_weights(rng, wtype, nrows, K)
    x = rng.normal(0, 1, K).astype(np.float32)
    in_off, out_off, res_off = 0, K + 64, K + 64 + 2 * nrows + 64
    A = bytearray(4 * (res_off + nrows + 64))
    put(A, 0, f32b(x))
    res = rng.normal(0, 1, nrows).astype(np.float32)
    put(A, 4 * res_off, f32b(res))
    PB = bytearray(8192)
    W = b""
    wbase = 0
    cs_off, convw_off = 0, 4096
    if wtype == 30:       # bf16 matrices live in PB (buffer 1)
        PB = bytearray(len(wbytes) + 8192 + 16 * nrows)
        put(PB, 0, wbytes)
        convw_off = len(wbytes) + 4096
        W = bytes(64)
    else:
        W = bytes(wbytes)
        PB = bytearray(4096 + 16 * nrows + 64)
    CS = bytearray(4 * (3 * nrows + 64))
    h = rng.normal(0, 1, (nrows, 3)).astype(np.float32)
    cw = rng.normal(0, 0.5, (nrows, 4)).astype(np.float32)
    if epi == 1:
        put(CS, 0, f32b(h))
        put(PB, convw_off, f32b(cw))
    seg = _seg(wbase, 0, row_bytes, wtype, nrows, K, 0, in_off, out_off, epi, res_off if epi == 1 else -1, cs_off, convw_off)
    args = pk(1, 1e-6, 0, 0, 0, 0, 1.0, 0) + seg + bytes(80 * 11)
    y = wdq @ x.astype(np.float64)
    outs = []
    if epi == 0:
        outs.append(Out(2, "f32", y, out_off, 1e-5, 1e-3, label="y"))
    elif epi == 2:
        outs.append(Out(2, "f16", y, 2 * out_off, 2e-3, 2e-3, label="y(half)"))
    else:
        conv = cw[:, 0] * h[:, 0] + cw[:, 1] * h[:, 1] + cw[:, 2] * h[:, 2] + cw[:, 3] * y
        outs.append(Out(2, "f32", (y + conv) * C5 + res, out_off, 1e-5, 1e-3, label="o"))
        outs.append(Out(4, "f32", np.stack([h[:, 1], h[:, 2], y], 1), 0, 1e-5, 1e-3, label="conv state"))
    ntg = -(-nrows // 8)
    return Case(name, "k_mv", (ntg, 1, 1), (128, 1, 1),
                {0: W, 1: bytes(PB), 2: bytes(A), 4: bytes(CS), 5: args, 7: bytes(64)}, outs,
                f"{nrows} rows x K={K}, weight type {wtype}, epilogue {epi}", inline=(5,))


def mv_post_topk() -> Case:
    """Router: a Q4_K matvec of 128 rows, then the last threadgroup to finish runs topk_sg (atomics + fences)."""
    rng = np.random.default_rng(250)
    K, nrows = E, NEXP
    wbytes, wdq, row_bytes = _mv_weights(rng, 12, nrows, K)
    x = rng.normal(0, 1, K).astype(np.float32)
    bias = rng.normal(0, 0.2, NEXP).astype(np.float32)
    out_off, sel_off = K + 64, K + 64 + NEXP + 64
    A = bytearray(4 * (sel_off + 64))
    put(A, 0, f32b(x))
    PB = bytearray(4096)
    put(PB, 1024, f32b(bias))
    wscale = 2.5
    seg = _seg(0, 0, row_bytes, 12, nrows, K, 0, 0, out_off, 0)
    args = pk(1, 1e-6, 1, 0, 1024, sel_off, wscale, 0) + seg + bytes(80 * 11)
    lg = wdq @ x.astype(np.float64)
    ids, wts = _topk_ref(lg, bias, wscale)
    return Case("mv_q4k_router_topk", "k_mv", (nrows // 8, 1, 1), (128, 1, 1),
                {0: wbytes, 1: bytes(PB), 2: bytes(A), 4: bytes(64), 5: args, 7: bytes(64)},
                [Out(2, "f32", lg, out_off, 1e-5, 1e-3, label="logits"),
                 Out(2, "f32", ids.astype(np.float64), sel_off, exact=False, atol=0, rtol=0, label="topk ids"),
                 Out(2, "f32", wts, sel_off + TOPK, 1e-5, 1e-3, label="topk weights")],
                "128 router logits (Q4_K) + last-threadgroup top-8 via device atomic counter")


def _topk_ref(lg, bias, wscale):
    pr = SIG(np.asarray(lg, dtype=np.float64))
    sel = pr + bias
    ids = []
    sel = sel.copy()
    for _ in range(TOPK):
        i = int(np.argmax(sel))          # first maximum: lowest index on a tie
        ids.append(i)
        sel[i] = -np.inf
    ids = np.array(ids)
    w = pr[ids]
    return ids, w / (w.sum() + 1e-20) * wscale


def _moe_args(**kw):
    d = dict(logits_off=0, bias_off=0, sel_off=0, x_off=0, norm_off=-1, ss_off=-1, ss_n=0, eps=1e-6,
             gu_lo=0, gu_hi=0, gu_expert_bytes=0, gu_row_bytes=0, act_off=0, wscale=1.0, beta=6.0, lbeta=4.0,
             dn_lo=0, dn_hi=0, dn_expert_bytes=0, dn_row_bytes=0, dn_type=0, out_off=0, res_off=-1, cs_off=0,
             convw_off=0, pad0=0, pad1=0, pad2=0)
    d.update(kw)
    return pk(*d.values())


def topk(variant: str) -> Case:
    rng = np.random.default_rng(260 if variant == "plain" else 261)
    lg = rng.normal(0, 1.5, NEXP).astype(np.float32)
    bias = rng.normal(0, 0.2, NEXP).astype(np.float32)
    sel_off = NEXP + 64
    A = bytearray(4 * (sel_off + 64))
    put(A, 0, f32b(lg))
    PB = bytearray(2048)
    put(PB, 512, f32b(bias))
    wscale = 1.75
    pad0, pad1 = (0, 0) if variant == "plain" else (6, 50 << 8)     # opt_topk=6, damp_pct=50
    args = _moe_args(logits_off=0, bias_off=512, sel_off=sel_off, wscale=wscale, pad0=pad0, pad1=pad1)
    ids, _ = _topk_ref(lg, bias, 1.0)
    pr = SIG(lg.astype(np.float64))[ids]
    wsum = pr.sum()
    keep = TOPK if variant == "plain" else 6
    wkept = pr[:keep].sum()
    denom = wkept + 1e-20 if variant == "plain" else np.sqrt(wkept * wsum) + 1e-20
    e_ids = np.where(np.arange(TOPK) < keep, ids, -1).astype(np.float64)
    e_w = np.where(np.arange(TOPK) < keep, pr / denom * wscale, 0.0)
    return Case(f"topk_{variant}", "k_topk", (1, 1, 1), (32, 1, 1),
                {1: bytes(PB), 2: bytes(A), 5: args},
                [Out(2, "f32", e_ids, sel_off, 0, 0, label="ids"), Out(2, "f32", e_w, sel_off + TOPK, 1e-5, 1e-3, label="weights")],
                "top-8 of 128 sigmoid router scores, one simdgroup" + ("" if variant == "plain" else " (opt_topk=6, damp 50%)"))


# ------------------------------------------------------------------ norm / ctrl
def norm() -> Case:
    rng = np.random.default_rng(300)
    ntok, njob, nparts = 2, 3, 72
    tstride = E
    A_n = 4 * E * ntok * 3 + 8 * E
    in_off = [0, 2 * E + 64, 4 * (E + 32)]
    in_off = [j * (ntok * E + 64) for j in range(njob)]
    out_off = [njob * (ntok * E + 64) + j * (ntok * E + 64) for j in range(njob)]
    ss_off = [2 * njob * (ntok * E + 64) + j * (ntok * 128 + 64) for j in range(njob)]
    total = 2 * njob * (ntok * E + 64) + njob * (ntok * 128 + 64)
    A = bytearray(4 * total)
    PB = bytearray(4 * E * njob + 64)
    w_off = [4 * E * j for j in range(njob)]
    exp_all = []
    jobs = b""
    X = rng.normal(0, 1, (njob, ntok, E)).astype(np.float32)
    Wn = rng.uniform(0.5, 1.5, (njob, E)).astype(np.float32)
    SS = rng.uniform(0.5, 3.0, (njob, ntok, nparts)).astype(np.float32)
    outs = []
    for j in range(njob):
        put(A, 4 * in_off[j], f32b(X[j]))
        put(PB, w_off[j], f32b(Wn[j]))
        put(A, 4 * ss_off[j], b"")
        for t in range(ntok):
            put(A, 4 * (ss_off[j] + t * 128), f32b(SS[j, t]))
        jobs += pk(in_off[j], out_off[j], w_off[j], ss_off[j])
        eps = 1e-6
        exp = np.stack([X[j, t] * (1.0 / np.sqrt(SS[j, t].astype(np.float64).sum() / E + eps)) * Wn[j] for t in range(ntok)])
        outs.append(Out(2, "f32", exp, out_off[j], 1e-5, 1e-4, label=f"job{j}"))
    jobs += bytes(16)
    args = pk(E, nparts, 1e-6, tstride) + jobs
    return Case("norm", "k_norm", (njob, ntok, 1), (256, 1, 1), {1: bytes(PB), 2: bytes(A), 5: args}, outs,
                "RMSNorm from precomputed partial sums, 3 jobs x 2 tokens")


def _ctrl_layout(nC, ntok):
    u_off = [c * (ntok * E + 64) for c in range(nC)]
    m_off = [(nC + c) * (ntok * E + 64) for c in range(nC)]
    base = 2 * nC * (ntok * E + 64)
    g_off = [base + c * (ntok * 64 + 64) for c in range(nC)]
    base2 = base + nC * (ntok * 64 + 64)
    res_off = [base2 + c * (ntok * E + 64) for c in range(nC)]
    base3 = base2 + nC * (ntok * E + 64)
    ss_off = [base3 + c * (ntok * 128 + 64) for c in range(nC)]
    total = base3 + nC * (ntok * 128 + 64)
    return u_off, m_off, g_off, res_off, ss_off, total


def ctrl_down() -> Case:
    rng = np.random.default_rng(310)
    nC, ntok = 2, 2
    u_off, m_off, g_off, res_off, ss_off, total = _ctrl_layout(nC, ntok)
    A = bytearray(4 * total)
    U = rng.normal(0, 1, (nC, ntok, E)).astype(np.float32)
    M = rng.normal(0, 1, (nC, ntok, E)).astype(np.float32)
    D = rng.normal(0, 0.03, (nC, 64, 2 * E)).astype(np.float32)
    PB = bytearray(nC * 64 * 2 * E * 2 + 64)
    d_off = [c * 64 * 2 * E * 2 for c in range(nC)]
    jobs = b""
    outs = []
    for c in range(nC):
        for t in range(ntok):
            put(A, 4 * (u_off[c] + t * E), f32b(U[c, t]))
            put(A, 4 * (m_off[c] + t * E), f32b(M[c, t]))
        put(PB, d_off[c], b"".join(bf16_bytes(r) for r in D[c]))
        jobs += pk(u_off[c], m_off[c], d_off[c], g_off[c], 0, 0, 0, 0, -1, 0)
        Db = np.stack([bf16_to_f32(bf16_bytes(r)) for r in D[c]]).astype(np.float64)
        exp = []
        for t in range(ntok):
            u, m = U[c, t].astype(np.float64), M[c, t].astype(np.float64)
            x = np.concatenate([u / np.sqrt((u * u).sum() / E + 1e-6), m / np.sqrt((m * m).sum() / E + 1e-6)])
            exp.append(Db @ x)
        outs.append(Out(2, "f32", np.stack(exp), g_off[c], 1e-5, 1e-3, label=f"g job{c}"))
    jobs += bytes(40 * (4 - nC))
    args = pk(nC, E, 0, 0) + jobs
    return Case("ctrl_down", "k_ctrl_down", (nC * 16, ntok, 1), (128, 1, 1), {1: bytes(PB), 2: bytes(A), 5: args}, outs,
                "loop controller down-projection, 2 controllers x 2 tokens, 18 KB threadgroup staging", note="tstride=E")


def ctrl_apply() -> Case:
    rng = np.random.default_rng(320)
    nC, ntok = 2, 1
    u_off, m_off, g_off, res_off, ss_off, total = _ctrl_layout(nC, ntok)
    A = bytearray(4 * total)
    U = rng.normal(0, 1, (nC, ntok, E)).astype(np.float32)
    M = rng.normal(0, 1, (nC, ntok, E)).astype(np.float32)
    G = rng.normal(0, 1, (nC, ntok, 64)).astype(np.float32)
    Gain = rng.normal(0, 0.15, (nC, E, 64)).astype(np.float32)
    Forg = rng.normal(0, 0.15, (nC, E, 64)).astype(np.float32)
    nw = rng.uniform(0.5, 1.5, E).astype(np.float32)
    mat = E * 64 * 2
    PB = bytearray(nC * 2 * mat + 4 * E + 64)
    gain_off = [c * 2 * mat for c in range(nC)]
    forg_off = [c * 2 * mat + mat for c in range(nC)]
    normw_off = nC * 2 * mat
    put(PB, normw_off, f32b(nw))
    ctr = bytearray(64)
    jobs = b""
    outs = []
    for c in range(nC):
        put(A, 4 * u_off[c], f32b(U[c, 0]))
        put(A, 4 * m_off[c], f32b(M[c, 0]))
        put(A, 4 * g_off[c], f32b(G[c, 0]))
        put(PB, gain_off[c], b"".join(bf16_bytes(r) for r in Gain[c]))
        put(PB, forg_off[c], b"".join(bf16_bytes(r) for r in Forg[c]))
        norm_w = normw_off if c == 0 else -1          # job 0 ends with the last-threadgroup RMSNorm
        jobs += pk(u_off[c], m_off[c], 0, g_off[c], gain_off[c], forg_off[c], res_off[c], ss_off[c], norm_w, c)
        gb = np.stack([bf16_to_f32(bf16_bytes(r)) for r in Gain[c]]).astype(np.float64)
        fb = np.stack([bf16_to_f32(bf16_bytes(r)) for r in Forg[c]]).astype(np.float64)
        g = G[c, 0].astype(np.float64)
        dg, df = gb @ g, fb @ g
        u, m = U[c, 0].astype(np.float64), M[c, 0].astype(np.float64)
        o = u - np.tanh(df) * u + np.tanh(dg) * m
        if norm_w >= 0:
            o = o * (1.0 / np.sqrt((o * o).sum() / E + 1e-6)) * nw
        outs.append(Out(2, "f32", o, res_off[c], 2e-5, 1e-3, label=f"res job{c}" + (" +norm" if norm_w >= 0 else "")))
    jobs += bytes(40 * (4 - nC))
    args = pk(nC, E, 0, 0) + jobs
    return Case("ctrl_apply", "k_ctrl_apply", (E // 32, nC, ntok), (256, 1, 1),
                {1: bytes(PB), 2: bytes(A), 5: args, 7: bytes(ctr)}, outs,
                "loop controller apply: 8 lanes/channel shuffles, per-TG sum of squares, last threadgroup normalizes (job 0)")


# ------------------------------------------------------------------ mix
def mix() -> Case:
    rng = np.random.default_rng(330)
    ntok = 1
    S = rng.normal(0, 1, (8, E)).astype(np.float32)
    Q = rng.normal(0, 1, (4, E)).astype(np.float32)
    Wn = rng.uniform(0.5, 1.5, E).astype(np.float32)
    stride = E + 64
    A = bytearray(4 * 40 * stride)
    s_base = 0
    for i in range(8):
        put(A, 4 * i * stride, f32b(S[i]))
    out_base = 10 * stride
    PB = bytearray(4 * (4 * E + E) + 64)
    put(PB, 0, f32b(Q))
    put(PB, 16 * E, f32b(Wn))
    # job 0: attend over 4 sources with 3 queries; outputs 0 and 2 normalized (weight), 1 plain; copy of output 0
    # job 1: identity of source 5 (q_off < 0), one output, no weight
    j0 = dict(nS=4, nQ=3, s=[0, 1, 2, 3, 0, 0], q_off=0, out=[out_base + 0 * stride, out_base + 1 * stride, out_base + 2 * stride, 0],
              norm=[16 * E, -1, 16 * E, -1], ncopy=[[out_base + 6 * stride, -1, -1], [-1] * 3, [-1] * 3, [-1] * 3])
    j1 = dict(nS=1, nQ=1, s=[5 * stride, 0, 0, 0, 0, 0], q_off=-1, out=[out_base + 3 * stride, 0, 0, 0], norm=[-1] * 4,
              ncopy=[[-1] * 3] * 4)
    j0["s"] = [i * stride for i in (0, 1, 2, 3)] + [0, 0]
    eps = 1e-6

    def job_bytes(j):
        return pk(j["nS"], j["nQ"], j["s"], j["q_off"], j["out"], j["norm"], eps, 0, j["ncopy"], 0,
                  [-1] * 12, [-1] * 4, 0, 0)
    args = job_bytes(j0) + job_bytes(j1)
    # reference
    outs = []
    s = S[:4].astype(np.float64)
    rr = 1 / np.sqrt((s * s).sum(1) / E + 1e-6)
    o = []
    for q in range(3):
        sc = rr * (s @ Q[q].astype(np.float64)) / 48.0
        p = np.exp(sc - sc.max())
        p = p / p.sum() * rr
        o.append(p @ s)
    o = np.array(o)
    for q in range(3):
        t = (o[q] * o[q]).sum()
        if q == 0:
            outs.append(Out(2, "f32", o[q] * (1 / np.sqrt(t / E + 1e-6)), out_base + 6 * stride, 2e-5, 1e-3, label="copy of out0"))
        if q in (0, 2):
            outs.append(Out(2, "f32", o[q] * (1 / np.sqrt(t / E + eps)) * Wn, j0["out"][q], 2e-5, 1e-3, label=f"out{q} normed"))
        else:
            outs.append(Out(2, "f32", o[q], j0["out"][q], 2e-5, 1e-3, label=f"out{q} raw"))
    outs.append(Out(2, "f32", S[5], j1["out"][0], 1e-6, 1e-6, label="identity job"))
    return Case("mix", "k_mix", (2, ntok, 1), (768, 1, 1), {1: bytes(PB), 2: bytes(A), 5: args}, outs,
                "block attention residuals: depth softmax over 4 sources x 3 queries, RMSNorm epilogues; identity job",
                inline=(5,))


# ------------------------------------------------------------------ attention
def attn() -> Case:
    rng = np.random.default_rng(340)
    nkeys, pos, kps = 70, 69, 40
    nsplit = -(-nkeys // kps)
    cap = 80
    gstr, istr = cap * HD, HD
    k_base, v_base = 0, NKV * gstr
    KV = np.zeros(2 * NKV * gstr, dtype="<f2")
    Kc = rng.normal(0, 0.8, (NKV, cap, HD)).astype(np.float16)
    Vc = rng.normal(0, 0.5, (NKV, cap, HD)).astype(np.float16)
    KV[:NKV * gstr] = Kc.reshape(-1)
    KV[NKV * gstr:] = Vc.reshape(-1)
    # arena layout (floats)
    q_off, k_off, v_off, r_off, sink_off = 0, NH * HD + 64, NH * HD + 64 + 2 * NKV * HD, 0, 0
    k_off = NH * HD + 64
    v_off = k_off + NKV * HD + 64
    r_off = v_off + NKV * HD + 64
    sink_off = r_off + NH * NREL + 64
    gate_off = sink_off + NH + 64
    out_off = gate_off + NH * HD + 64
    part_off = out_off + NH * HD + 64
    total = part_off + NH * nsplit * (HD + 2) + 64
    A = bytearray(4 * total)
    q = rng.normal(0, 1, (NH, HD)).astype(np.float32)
    kx = rng.normal(0, 1, (NKV, HD)).astype(np.float32)
    vx = rng.normal(0, 1, (NKV, HD)).astype(np.float32)
    r = rng.normal(0, 1, (NH, NREL)).astype(np.float32)
    sink = rng.normal(0, 0.5, NH).astype(np.float32)
    gate = rng.normal(0, 1, (NH, HD)).astype(np.float32)
    put(A, 4 * q_off, f32b(q)); put(A, 4 * k_off, f32b(kx)); put(A, 4 * v_off, f32b(vx))
    put(A, 4 * r_off, f32b(r)); put(A, 4 * sink_off, f32b(sink)); put(A, 4 * gate_off, f32b(gate))
    # PB: qclip, relclip, kconv, vconv, relbias
    qclip = rng.uniform(0.5, 1.5, (NH, HD)).astype(np.float32)
    relclip = rng.uniform(0.5, 1.5, (NH, NREL)).astype(np.float32)
    kconv = rng.normal(0, 0.4, (NKV * HD, 4)).astype(np.float32)
    vconv = rng.normal(0, 0.4, (NKV * HD, 4)).astype(np.float32)
    relb = rng.normal(0, 0.5, (EXT, NREL)).astype(np.float32)
    offs, cur = {}, 0
    PB = bytearray()
    for nm, arr in (("qclip", qclip), ("relclip", relclip), ("kconv", kconv), ("vconv", vconv), ("relb", relb)):
        offs[nm] = len(PB)
        PB += f32b(arr)
        PB += bytes(64)
    cs_off = 0
    CS = rng.normal(0, 1, (2 * NKV * HD, 3)).astype(np.float32)
    tau = 1.3
    args = pk(pos, nkeys, 0, 0, cap, k_base, v_base, cs_off,
              q_off, k_off, v_off, r_off, sink_off, -1, -1, part_off,
              offs["kconv"], offs["vconv"], offs["qclip"], offs["relclip"], offs["relb"], tau, kps, nsplit,
              0, gate_off, out_off, 0,
              0, 0, gstr, istr, 0, 0.0)
    # ---- reference
    e_out = np.zeros((NH, HD)); e_part = np.zeros((NH, nsplit, HD + 2)); e_KVrow_k = np.zeros((NKV, HD)); e_KVrow_v = np.zeros((NKV, HD))
    e_cs = CS.copy().astype(np.float64)
    QK_CLIP, REL_CLIP = 22.627416610717773, 8.0
    for g in range(NKV):
        c = np.arange(HD) + g * HD
        newk = {}
        for which, (xv, cw) in enumerate(((kx, kconv), (vx, vconv))):
            ch = which * NKV * HD + c
            hh = CS[ch].astype(np.float64)
            x = xv[g].astype(np.float64)
            w = cw[c].astype(np.float64)
            acc = w[:, 0] * hh[:, 0] + w[:, 1] * hh[:, 1] + w[:, 2] * hh[:, 2] + w[:, 3] * x
            newk[which] = (x + acc) * C5
            e_cs[ch] = np.stack([hh[:, 1], hh[:, 2], x], 1)
        kxx, vxx = newk[0], newk[1]
        qg = q[g * 3:g * 3 + 3].astype(np.float64) * qclip[g * 3:g * 3 + 3]
        rg = r[g * 3:g * 3 + 3].astype(np.float64) * relclip[g * 3:g * 3 + 3]
        qs, rs = [], []
        for h in range(3):
            f = np.clip(QK_CLIP / (np.sqrt((qg[h] ** 2).sum()) + 1e-6), 0, 1) * tau * 0.08838834764831845
            qs.append(qg[h] * f)
            rs.append(rg[h] * np.clip(REL_CLIP / (np.sqrt((rg[h] ** 2).sum()) + 1e-6), 0, 1) * tau)
        kf = np.clip(QK_CLIP / (np.sqrt((kxx ** 2).sum()) + 1e-6), 0, 1)
        vf = 1 / np.sqrt((vxx ** 2).sum() / HD + 1e-6)
        kown, vown = kxx * kf, vxx * vf
        e_KVrow_k[g], e_KVrow_v[g] = kown.astype(np.float16), vown.astype(np.float16)
        Kall = Kc[g, :nkeys].astype(np.float64)
        Vall = Vc[g, :nkeys].astype(np.float64)
        Kall[pos], Vall[pos] = kown, vown          # the token's own key/value are used unrounded
        for h in range(3):
            H = g * 3 + h
            d = pos - np.arange(nkeys)
            s = Kall @ qs[h] + relb[d] @ rs[h] - sink[H]
            for sp in range(nsplit):
                j0, j1 = sp * kps, min(nkeys, sp * kps + kps)
                ss = s[j0:j1]
                M = ss.max()
                p = np.exp(ss - M)
                e_part[H, sp, 0], e_part[H, sp, 1] = M, p.sum()
                e_part[H, sp, 2:] = p @ Vall[j0:j1]
            Mx = max(0.0, e_part[H, :, 0].max())
            L = np.exp(-Mx) + (np.exp(e_part[H, :, 0] - Mx) * e_part[H, :, 1]).sum()
            O = (np.exp(e_part[H, :, 0] - Mx)[:, None] * e_part[H, :, 2:]).sum(0)
            e_out[H] = (O / L) * SIG(gate[H].astype(np.float64))
    # per-key position of the own row in KV: (g, pos)
    krow = np.stack([np.arange(HD) + k_base + g * gstr + pos * istr for g in range(NKV)])
    vrow = krow - k_base + v_base
    outs = [Out(2, "f32", e_out, out_off, 5e-5, 2e-3, label="out"),
            Out(2, "f32", e_part, part_off, 5e-5, 2e-3, label="partials (M, L, O)"),
            Out(4, "f32", e_cs, 0, 1e-6, 1e-5, label="K/V conv state")]
    for nm, rows, vals in (("K", krow, e_KVrow_k), ("V", vrow, e_KVrow_v)):
        for g in range(NKV):
            outs.append(Out(3, "f16", vals[g], int(rows[g, 0]), 1e-3, 2e-3, label=f"{nm} cache row g{g}"))
    return Case("attn", "k_attn", (nsplit, NKV, 1), (128, 1, 1),
                {1: bytes(PB), 2: bytes(A), 3: KV.tobytes(), 4: f32b(CS), 5: args, 7: bytes(64)}, outs,
                f"decode attention: 70 keys in {nsplit} splits x {NKV} kv heads (3 q heads each), own K/V conv, sink, rel bias, last-split combine")


def attn_combine() -> Case:
    rng = np.random.default_rng(350)
    nsplit = 3
    part_off, gate_off, out_off = 0, NH * nsplit * (HD + 2) + 64, NH * nsplit * (HD + 2) + 64 + NH * HD + 64
    A = bytearray(4 * (out_off + NH * HD + 64))
    P = rng.normal(0, 1, (NH, nsplit, HD + 2)).astype(np.float32)
    P[:, :, 1] = rng.uniform(0.5, 3, (NH, nsplit))
    gate = rng.normal(0, 1, (NH, HD)).astype(np.float32)
    put(A, 0, f32b(P)); put(A, 4 * gate_off, f32b(gate))
    Pd = P.astype(np.float64)
    M = np.maximum(0.0, Pd[:, :, 0].max(1))
    w = np.exp(Pd[:, :, 0] - M[:, None])
    L = np.exp(-M) + (w * Pd[:, :, 1]).sum(1)
    O = (w[:, :, None] * Pd[:, :, 2:]).sum(1)
    exp = O / L[:, None] * SIG(gate.astype(np.float64))
    return Case("attn_combine", "k_attn_combine", (NH, 1, 1), (128, 1, 1), {2: bytes(A), 5: pk(part_off, nsplit, gate_off, out_off)},
                [Out(2, "f32", exp, out_off, 1e-5, 1e-4, label="out")], "split combine + sigmoid gate, 24 heads x 3 splits")


# ------------------------------------------------------------------ MoE
def moe_gu() -> Case:
    rng = np.random.default_rng(360)
    row_bytes = (E // 256) * 144
    rows_per_e = 16                               # experts overlap by design: expert e starts e*16 rows in
    ids = [0, 1, 2, 3, 0, 1, 2, 3]
    nrows_total = (FF + 16) + 16 * 4
    blocks = np.zeros((nrows_total, E // 256, 144), np.uint8)
    used = list(range(0, 16 + 16 * 3)) + [FF + r for r in range(0, 16 + 16 * 3)]
    blocks[used] = make_q4k(rng, len(used), E // 256)
    W = blocks.tobytes()
    eb = rows_per_e * row_bytes
    x = rng.normal(0, 1, E).astype(np.float32)
    x_off, sel_off, act_off = 0, E + 64, E + 128
    A = bytearray(4 * (act_off + TOPK * FF + 64))
    put(A, 0, f32b(x))
    put(A, 4 * sel_off, f32b(np.array(ids, dtype=np.float32)))
    args = _moe_args(sel_off=sel_off, x_off=x_off, gu_expert_bytes=eb, gu_row_bytes=row_bytes, act_off=act_off, beta=6.0, lbeta=4.0)
    dq = dq_q4k(blocks)
    exp = np.zeros((TOPK, 16))
    for k, e in enumerate(ids):
        gate = dq[e * 16:e * 16 + 16] @ x.astype(np.float64)
        up = dq[FF + e * 16:FF + e * 16 + 16] @ x.astype(np.float64)
        exp[k] = 6.0 * np.tanh(gate / 6.0) * SIG(gate) * (4.0 * np.tanh(up / 4.0))
    outs = [Out(2, "f32", exp[k], act_off + k * FF, 2e-5, 2e-3, label=f"act k{k}") for k in range(TOPK)]
    return Case("moe_gu", "k_moe_gu", (4, TOPK, 1), (128, 1, 1), {0: W, 1: bytes(64), 2: bytes(A), 5: args}, outs,
                "MoE gate/up (Q4_K) + SiTU for 8 experts, rows 0..15 of each (grid x=4 of the real 288)")


def moe_down(dtype: int) -> Case:
    rng = np.random.default_rng(370 + dtype)
    nblk = FF // 32
    if dtype == 8:
        blocks_fn, dq_fn, bsz = make_q8_0, dq_q8_0, 34
    else:
        blocks_fn, dq_fn, bsz = make_q5_0, dq_q5_0, 22
    row_bytes = nblk * bsz
    nrows_e = 8                                  # grid: 2 threadgroups = rows 0..7
    experts = 8
    blocks = blocks_fn(rng, experts * nrows_e, nblk)
    W = blocks.tobytes()
    eb = nrows_e * row_bytes
    dq = dq_fn(blocks).reshape(experts, nrows_e, FF)
    sel = [0, 1, 2, 3, 4, 5, 6, -1]                 # last slot disabled
    wk = rng.uniform(0.1, 0.6, TOPK).astype(np.float32)
    sel_off, act_off, res_off, out_off = 0, 64, 64 + TOPK * FF + 64, 64 + TOPK * FF + 64 + E + 64
    A = bytearray(4 * (out_off + E + 64))
    put(A, 0, f32b(np.array(sel, dtype=np.float32)))
    put(A, 4 * TOPK, f32b(wk))
    act = rng.normal(0, 1, (TOPK, FF)).astype(np.float32)
    put(A, 4 * act_off, f32b(act))
    res = rng.normal(0, 1, E).astype(np.float32)
    put(A, 4 * res_off, f32b(res))
    PB = bytearray(4 * 4 * E + 64)
    cw = rng.normal(0, 0.5, (E, 4)).astype(np.float32)
    put(PB, 0, f32b(cw))
    CS = rng.normal(0, 1, (E, 3)).astype(np.float32)
    args = _moe_args(sel_off=sel_off, act_off=act_off, dn_expert_bytes=eb, dn_row_bytes=row_bytes, dn_type=dtype,
                     out_off=out_off, res_off=res_off, cs_off=0, convw_off=0)
    y = np.zeros(8)
    for k, e in enumerate(sel):
        if e < 0:
            continue
        y += wk[k] * (dq[e] @ act[k].astype(np.float64))
    h = CS[:8].astype(np.float64)
    conv = cw[:8, 0] * h[:, 0] + cw[:8, 1] * h[:, 1] + cw[:8, 2] * h[:, 2] + cw[:8, 3] * y
    exp = res[:8] + (y + conv) * C5
    return Case(f"moe_down_{'q8_0' if dtype == 8 else 'q5_0'}", "k_moe_down", (2, 1, 1), (64, 1, 1),
                {0: W, 1: bytes(PB), 2: bytes(A), 4: f32b(CS), 5: args},
                [Out(2, "f32", exp, out_off, 2e-5, 2e-3, label="out rows 0..7"),
                 Out(4, "f32", np.stack([h[:, 1], h[:, 2], y], 1), 0, 2e-5, 2e-3, label="conv state")],
                f"MoE down projection ({'Q8_0' if dtype == 8 else 'Q5_0'}) over 7 experts + 1 disabled slot, rows 0..7 (grid 2 of the real 576)")


# ------------------------------------------------------------------ argmax and small elementwise
def argmax() -> Case:
    rng = np.random.default_rng(380)
    n, G = 70000, 4
    lg = rng.normal(0, 1, n).astype(np.float32)
    lg[12345] = lg[54321] = 9.5                     # a tie: the lowest index must win
    logits_off, part_off = 0, n + 64
    A = bytearray(4 * (part_off + 2 * G + 64))
    put(A, 0, f32b(lg))
    args = pk(logits_off, n, part_off, G, 2, 0, 0, 0)
    toks = np.full(4, -7, dtype="<i4")
    exp = toks.copy(); exp[2] = int(np.argmax(lg))
    A1 = bytes(A)
    parts = np.zeros((G, 2), np.float32)
    idxs = np.arange(n)
    for t in range(G):
        sel = ((idxs // 1024) % G) == t
        m = lg[sel].max()
        parts[t, 0] = m
        parts[t, 1] = np.array(int(idxs[sel & (lg == m)].min()), dtype="<i4").view("<f4")
    part_exp = parts
    c1 = Case("argmax1", "k_argmax1", (G, 1, 1), (1024, 1, 1), {2: A1, 5: args},
              [Out(2, "u32", part_exp.reshape(-1).view("<u4"), part_off, exact=True, label="partials (max, index bits)")],
              "stage 1 of the logits argmax: 4 TGs x 1024 threads over 70000 logits, simd_max/simd_min, a planted tie")
    A2 = bytearray(A1)
    put(A2, 4 * part_off, part_exp.astype("<f4").tobytes())
    c2 = Case("argmax2", "k_argmax2", (1, 1, 1), (32, 1, 1), {2: bytes(A2), 5: args, 6: toks.tobytes()},
              [Out(6, "i32", exp, 0, exact=True, label="token")], "stage 2: 32 lanes merge the 4 partials; the tied maximum resolves to the lowest index")
    return c1, c2


def hidden() -> Case:
    rng = np.random.default_rng(390)
    n = E
    hr = rng.normal(0, 1, n).astype(np.float32)
    hb = rng.normal(0, 1, n).astype(np.float32)
    dst_off, ref_off = 0, n + 32
    A = bytearray(4 * (ref_off + n + 32))
    put(A, 0, f32b(hr)); put(A, 4 * ref_off, f32b(hb))
    om = 0.35
    exp = hr.astype(np.float64) + np.float32(om) * (hr.astype(np.float64) - hb)
    return Case("loopcd_hidden", "k_loopcd_hidden", (-(-n // 256), 1, 1), (256, 1, 1), {2: bytes(A), 5: pk(dst_off, ref_off, n, om)},
                [Out(2, "f32", exp, 0, 1e-6, 1e-5, label="h")], "extrapolation h + omega (h - h_ref), 2304 elements, guarded tail")


def buf_copy() -> Case:
    rng = np.random.default_rng(395)
    n = 1500
    a_off, ext_off = 100, 20
    A = bytearray(rng.integers(0, 256, 4 * (a_off + n + 64), dtype=np.uint8).tobytes())
    D = bytearray(rng.integers(0, 256, 4 * (ext_off + n + 64), dtype=np.uint8).tobytes())
    exp = np.frombuffer(bytes(A), "<u4")[a_off:a_off + n].astype(np.float64)
    return Case("buf_copy_f32", "k_buf_copy_f32", (-(-n // 256), 1, 1), (256, 1, 1), {2: bytes(A), 5: pk(a_off, ext_off, n, 0), 8: bytes(D)},
                [Out(8, "u32", exp, ext_off, exact=True, label="copied words")], "arena -> external copy of 1500 words (bit-exact)")


def lmhead() -> Case:
    rng = np.random.default_rng(400)
    nv, K = 61, E
    blocks = make_q6k(rng, nv, K // 256)
    W = blocks.tobytes()
    row_bytes = (K // 256) * 210
    xr = rng.normal(0, 1, K).astype(np.float32)
    xref = rng.normal(0, 1, K).astype(np.float32)
    xr_off, zr_off = 0, K + 64
    A = bytearray(4 * (zr_off + nv + 64))
    put(A, 0, f32b(xr))
    dq = dq_q6k(blocks)
    args = pk(0, 0, row_bytes, nv, K, xr_off, zr_off, 0)
    return Case("lmhead_q6k_dual", "k_lmhead_q6k_dual_f32", (-(-nv // 8), 1, 1), (128, 1, 1),
                {0: W, 2: bytes(A), 5: args, 8: f32b(xref), 9: bytes(4 * (nv + 16))},
                [Out(2, "f32", dq @ xr.astype(np.float64), zr_off, 1e-5, 1e-3, label="logits (x)"),
                 Out(9, "f32", dq @ xref.astype(np.float64), 0, 1e-5, 1e-3, label="logits (xref)")],
                "Q6_K LM head, one weight read for two inputs, 61 vocabulary rows")


def all_cases():
    cs = [embed("q8_0"), embed("q4_K"),
          mv(12, 64, E, 0, "mv_q4k"), mv(14, 61, E, 0, "mv_q6k"), mv(8, 63, E, 2, "mv_q8_0_half"), mv(30, 64, E, 1, "mv_bf16_postconv"),
          mv_post_topk(), topk("plain"), topk("trunc"), norm(), ctrl_down(), ctrl_apply(), mix(), attn(), attn_combine(),
          moe_gu(), moe_down(8), moe_down(5)]
    a1, a2 = argmax()
    cs += [a1, a2, hidden(), buf_copy(), lmhead()]
    return cs
