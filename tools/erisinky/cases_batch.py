"""Batched / prefill-path cases for erisinky's batch.metal and prefill.metal (the unit kernels+prefill+batch).

Geometry follows batch.rs / engine.rs: k_wo_post_sg4 (1, E/64) x 128, k_gemm_sg4 (1, tiles) x 128,
k_moe_dir_gu/dn (tiles from the indirect args, FF/4 or E/8) x 128, k_moe_sg4 likewise, k_moe_route4 1 x 1024,
k_moe_comb_post_b (B, ceil(E/1024)) x 256, k_attn_prefix_h (ceil(3B/32), NKV) x 256, k_gemm (rows tiles, ceil(T/32)) x 128.
Where a weight matrix would be hundreds of megabytes the case dispatches a prefix of the grid over real rows.
Every reference is NumPy float64 written from the kernel; weights and activations go through the same half
rounding the kernel does (the tensor GEMMs stage weights and activations as half and accumulate in f32).
Ragged shapes (token counts not a multiple of 16, K not a multiple of the 32-wide k step, rows not a multiple of 64)
probe the edge semantics: stores are clipped, a fresh cooperative destination is 0, and a k step that runs past K reads
the memory after each row (k_tail below; measured on the M5 Max, runtime/include/msl/mpp.h "Edges, k").
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from common import (E, EXT, FF, HD, NEXP, NH, NKV, NREL, TOPK, Case, Out, bf16_bytes, bf16_to_f32, dq_q4k, dq_q6k, dq_q8_0,
                    f32b, make_q4k, make_q6k, make_q8_0, pk, put)

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "validation"))
import gen_jobs  # noqa: E402

SRC = "erisinky/unit_batch.metal"
C5 = 0.4472135954999579
AQ, AK, AG = 32, 64, 96


def h(a):          # round to half, back to f64 (what staging does to weights and activations)
    return np.asarray(a, dtype=np.float64).astype(np.float16).astype(np.float64)


def f16b(a):
    return np.ascontiguousarray(a, dtype="<f2").tobytes()


def u32b(a):
    return np.ascontiguousarray(a, dtype="<u4").tobytes()


class Arena:
    """float-indexed activation arena A (erisinky's offsets into it are in floats)."""
    def __init__(self):
        self.n = 0

    def alloc(self, nfloats):
        off = self.n
        self.n += (nfloats + 63) // 64 * 64
        return off

    def make(self):
        return bytearray(4 * self.n + 256)


def put_h(A, off, arr):          # half array at float offset `off`
    put(A, 4 * off, f16b(arr))


def put_f(A, off, arr):
    put(A, 4 * off, f32b(arr))


def rnd_bf16(rng, rows, K, std=0.05):
    w = rng.normal(0, std, (rows, K)).astype(np.float32)
    raw = b"".join(bf16_bytes(r) for r in w)
    u = np.frombuffer(raw, "<u2").astype("<u4") << 16
    return raw, u.view("<f4").astype(np.float64).reshape(rows, K), K * 2


def make_q4_0(rng, rows, nb):
    a = rng.integers(0, 256, size=(rows, nb, 18), dtype=np.uint8)
    a[..., 0:2] = rng.uniform(0.002, 0.03, size=(rows, nb, 1)).astype("<f2").view(np.uint8)
    return a


def dq_q4_0(a):
    rows, nb, _ = a.shape
    d = a[..., 0:2].copy().view("<f2")[..., 0].astype(np.float64)
    qs = a[..., 2:18].astype(np.int64)
    y = np.zeros((rows, nb, 32))
    y[..., :16] = ((qs & 0xF) - 8) * d[..., None]
    y[..., 16:] = ((qs >> 4) - 8) * d[..., None]
    return y.reshape(rows, nb * 32)


def weights(rng, wtype, rows, K):
    """(bytes, dequantized f64 [rows][K], row_bytes)"""
    if wtype == 12:
        b = make_q4k(rng, rows, K // 256); return b.tobytes(), dq_q4k(b), (K // 256) * 144
    if wtype == 14:
        b = make_q6k(rng, rows, K // 256); return b.tobytes(), dq_q6k(b), (K // 256) * 210
    if wtype == 8:
        b = make_q8_0(rng, rows, K // 32); return b.tobytes(), dq_q8_0(b), (K // 32) * 34
    if wtype == 2:
        b = make_q4_0(rng, rows, K // 32); return b.tobytes(), dq_q4_0(b), (K // 32) * 18
    assert wtype == 30
    return rnd_bf16(rng, rows, K)


def random_f32_fill(count, seed, scale=1.0):
    spec = {"fill": "random_f32", "count": count, "seed": seed, "scale": scale}
    return spec, gen_jobs.generate(spec)


def random_f16_fill(count, seed, scale=1.0):
    spec = {"fill": "random_f16", "count": count, "seed": seed, "scale": scale}
    return spec, gen_jobs.generate(spec)


def tail(rows_bytes: bytes, n=512):
    return rows_bytes + bytes(n)           # slack: the ragged-K tile reads up to 32 weights past a row end


def k_tail(flat, rows, K):
    """[rows][Kp] (Kp = K rounded up to 32): rows of a row-major [.][K] array as the 32-wide k loop reads them. The
    last step's columns past K are the memory after the row: the next row's first elements, and zeros (the slack)
    after the last row. Both operands of erisinky's tensor GEMMs are read so: the activation slice by matmul2d past
    its k extent (measured on the M5 Max, runtime/include/msl/mpp.h "Edges, k"), the weight tile by wstage."""
    Kp = -(-K // 32) * 32
    flat = np.concatenate([np.asarray(flat, np.float64).reshape(-1), np.zeros(Kp)])
    return np.stack([flat[i * K:i * K + Kp] for i in range(rows)])


K_TAIL_VERDICT = ("K=%d is not a multiple of the 32-wide k step, so the last step's activation slice is 16 columns short of "
                  "the op's K. Mac verdict (M5 Max, 2026-12-12): matmul2d reads those 16 columns past the slice's extent "
                  "from memory (token t+1's first 16 activations; zero slack after the last token) and they meet the "
                  "staged weight tile's columns past K (row r+1's first 16 weights, zero slack after the last row), so "
                  "every output gains that product. The reference and the emulator now model it (Mac matches within 1e-5; "
                  "reading the tail as 0 missed by up to %s). On real data this is a wrong result: erisinky's tensor "
                  "GEMMs need K a multiple of 32 or zero-padded activations.")


# ------------------------------------------------------------------ k_wo_post_sg4
def wo_post(name, B, K, nrows, wtype, has_res, seed, desc, ragged_k=False):
    rng = np.random.default_rng(seed)
    Wb, dq, row_bytes = weights(rng, wtype, nrows, K)
    Wb = tail(Wb)
    ar = Arena()
    xh_off, out_off, res_off = ar.alloc((B * K + 1) // 2 + 16), ar.alloc(B * E), ar.alloc(B * E)
    A = ar.make()
    X = rng.normal(0, 1, (B, K))
    put_h(A, xh_off, X)
    res = rng.normal(0, 1, (B, E))
    put_f(A, res_off, res)
    cw_off = 4096
    cw = rng.normal(0, 0.3, (4, E)).astype(np.float32)
    PB = bytearray(cw_off + 4 * 4 * E)
    put(PB, cw_off, f32b(cw))
    seq_cs = rng.permutation(B).astype("<u4")
    seq_pos = rng.integers(0, 40, B).astype("<u4")
    META = u32b(np.concatenate([seq_cs, seq_pos]))
    mb = B
    base = mb * 3 * 2 * NKV * HD                    # cs_branch_base(layer_slot 0, branch 2)
    ncs = base + mb * 3 * E
    cs_spec, cs_b = random_f32_fill(ncs, seed + 7, 1.0)
    cs0 = np.frombuffer(cs_b, "<f4").astype(np.float64)
    args = pk(0, 0, row_bytes, wtype, nrows, K, xh_off, out_off, res_off, int(has_res), 0, mb, cw_off, B, 0, B)
    # reference
    Y = h(X) @ h(dq).T                                          # [B][nrows], f32 accumulation of exact half products
    if K % 32:                                                  # the k tail reads past each row (k_tail)
        assert wtype == 30, "a ragged K only exists for bf16 weights"
        Y = k_tail(h(X), B, K) @ k_tail(h(dq), nrows, K).T
    cs = cs0.copy(); out = np.zeros((B, E))
    for t in range(B):
        t0 = int(seq_pos[t]) % 3; t1 = (t0 + 1) % 3; t2 = (t1 + 1) % 3
        hb = base + int(seq_cs[t]) * 3 * E
        sl = lambda tap: slice(hb + tap * E, hb + tap * E + nrows)
        h0, h1, h2 = cs0[sl(t0)], cs0[sl(t1)], cs0[sl(t2)]
        y = Y[t]
        cs[sl(t0)] = y
        o = (y + cw[0, :nrows] * h0 + cw[1, :nrows] * h1 + cw[2, :nrows] * h2 + cw[3, :nrows] * y) * C5
        if has_res:
            o = o + res[t, :nrows]
        out[t, :nrows] = o
    case = Case(name, "k_wo_post_sg4", (-(-B // 64), -(-nrows // 64), 1), (128, 1, 1),
                {0: Wb, 1: bytes(PB), 2: bytes(A), 4: cs_b, 5: args, 7: META},
                [Out(2, "f32", out.reshape(-1), out_off, 1e-4, 2e-3, label="out [B][E] (rows >= nrows stay 0)"),
                 Out(4, "f32", cs, 0, 1e-4, 2e-3, label="CS pool (tap0 slot rewritten with y)")],
                desc, source=SRC, fills={4: cs_spec})
    if ragged_k:
        case.mac_decides = K_TAIL_VERDICT % (K, "1.0")
    return case


# ------------------------------------------------------------------ k_gemm_sg4
def gemm_sg(name, T, segs, hout, seed, desc, mac=""):
    """segs: list of (wtype, nrows, K, ldo). Outputs of every segment in A (f32, or half when hout)."""
    rng = np.random.default_rng(seed)
    ar = Arena()
    A_regs, Wparts, args_segs, outs = [], [], [], []
    woff = 0
    tiles = 0
    Wb = bytearray()
    layout = []
    for wtype, nrows, K, ldo in segs:
        wb, dq, row_bytes = weights(rng, wtype, nrows, K)
        wb = wb + bytes((-len(wb)) % 16)
        layout.append((wtype, nrows, K, ldo, len(Wb), dq, row_bytes, ar.alloc((T * K + 1) // 2 + 16), ar.alloc((T * ldo + 1) // 2 * (1 if hout else 2) + 16)))
        Wb += wb
    Wb += bytes(512)
    A = ar.make()
    fields = [len(segs), T, 0, 0]
    for wtype, nrows, K, ldo, woff, dq, row_bytes, xh, oo in layout:
        X = rng.normal(0, 1, (T, K))
        put_h(A, xh, X)
        fields += [woff & 0xFFFFFFFF, woff >> 32, row_bytes, wtype, nrows, K, tiles, xh, oo, ldo, 0, 1 if hout else 0]
        tiles += -(-nrows // 64)
        Y = h(X) @ h(dq).T
        if K % 32:                                  # the k tail reads past each row (k_tail), into the bytes after it
            assert wtype == 30, "a ragged K only exists for bf16 weights"
            wmem = h(bf16_to_f32(bytes(Wb[woff:woff + nrows * row_bytes + 64])))
            Y = k_tail(h(X), T, K) @ k_tail(wmem, nrows, K).T
        full = np.zeros((T, ldo)); full[:, :nrows] = Y
        outs.append(Out(2, "f16" if hout else "f32", full.reshape(-1), oo * (2 if hout else 1), 1e-4 if not hout else 2e-3, 2e-3,
                        label=f"seg Y[T][ldo] wtype={wtype} nrows={nrows} K={K}"))
    fields += [0] * (4 + 120 - len(fields))
    c = Case(name, "k_gemm_sg4", (1, tiles, 1), (128, 1, 1), {0: bytes(Wb), 1: bytes(64), 2: bytes(A), 5: pk(*fields)}, outs, desc, source=SRC)
    c.mac_decides = mac
    return c


# ------------------------------------------------------------------ MoE direct (gu / dn), tile lists
def _tiles(A, tiles_off, ntiles_off, tl):
    put(A, 4 * tiles_off, u32b(np.array(tl, dtype=np.uint32).reshape(-1)))
    put(A, 4 * ntiles_off, u32b([len(tl)]))


def moe_dir_gu(NT, K, seed, name):
    rng = np.random.default_rng(seed)
    nexp, ntile_n, rows_y = 2, 3, 2                    # y = 2 -> rows 0..7 of FF=1152 (a prefix of the 288-wide grid)
    nrow_real = FF + 8
    wb, dq, row_bytes = weights(rng, 12, nexp * nrow_real, K)
    expert_bytes = nrow_real * row_bytes
    na = ntile_n * NT
    ar = Arena()
    tl_off, nt_off, xh_off, aw_off, out_off = ar.alloc(64), ar.alloc(4), ar.alloc(na * K // 2 + 16), ar.alloc(na + 8), ar.alloc(na * FF // 2 + 16)
    A = ar.make()
    tiles = [(1, 0, NT, 0), (0, NT, NT, 0), (1, 2 * NT, NT, 0)]
    _tiles(A, tl_off, nt_off, tiles)
    X = rng.normal(0, 0.1, (na, K))
    put_h(A, xh_off, X)
    aw = rng.uniform(0.2, 1.0, na).astype(np.float32)
    put_f(A, aw_off, aw)
    beta, lbeta = 30.0, 20.0
    args = pk(0, 0, expert_bytes, row_bytes, 12, 2 * FF, K, xh_off, tl_off, nt_off, out_off, FF, 1, aw_off, beta, lbeta)
    act = np.zeros((na, FF))
    dqe = dq.reshape(nexp, nrow_real, K)
    for e, as0, cnt, _ in tiles:
        for t in range(cnt):
            a = as0 + t
            x = h(X[a])
            for r in range(rows_y * 4):
                gt, up = dqe[e, r] @ x, dqe[e, FF + r] @ x
                su = lbeta * np.tanh(up / lbeta)
                act[a, r] = (aw[a] * beta) * np.tanh(gt / beta) / (1 + np.exp(-gt)) * su
    return Case(name, f"k_moe_dir_gu{NT}", (ntile_n + 1, rows_y, 1), (128, 1, 1), {0: wb, 2: bytes(A), 5: args},
                [Out(2, "f16", act.reshape(-1), out_off * 2, 2e-3, 3e-3, label="act half [A][FF] (only rows 0..7 written)")],
                f"{ntile_n} tiles of {NT} token(s), Q4_K gate/up pair, K={K} (nb={K // 256}: simdgroup lanes with ix >= nb idle), "
                f"SiTU * routing weight; grid x has one tile too many (early return)", source=SRC)


def moe_dir_dn(NT, wtype, seed, name):
    rng = np.random.default_rng(seed)
    K, nexp, rows_y = FF, 2, 1                         # rows 0..7; K=1152 = 36 blocks: lanes 0..3 take a second pass
    ntile_n = 3
    wb, dq, row_bytes = weights(rng, wtype, nexp * 8, K)
    expert_bytes = 8 * row_bytes
    na = ntile_n * NT
    ar = Arena()
    tl_off, nt_off, xh_off, out_off = ar.alloc(64), ar.alloc(4), ar.alloc(na * K // 2 + 16), ar.alloc(na * 16 // 2 + 16)
    A = ar.make()
    tiles = [(0, 0, NT, 0), (1, NT, NT, 0), (0, 2 * NT, NT, 0)]
    _tiles(A, tl_off, nt_off, tiles)
    X = rng.normal(0, 1, (na, K))
    put_h(A, xh_off, X)
    ldo = 16
    args = pk(0, 0, expert_bytes, row_bytes, wtype, E, K, xh_off, tl_off, nt_off, out_off, ldo, 0, 0, 0.0, 0.0)
    dqe = dq.reshape(nexp, 8, K)
    yd = np.zeros((na, ldo))
    for e, as0, cnt, _ in tiles:
        for t in range(cnt):
            yd[as0 + t, :8] = dqe[e] @ h(X[as0 + t])
    return Case(name, f"k_moe_dir_dn{NT}", (ntile_n + 1, rows_y, 1), (128, 1, 1), {0: wb, 2: bytes(A), 5: args},
                [Out(2, "f16", yd.reshape(-1), out_off * 2, 2e-3, 3e-3, label="yd half [A][ldo] (columns 0..7)")],
                f"{ntile_n} tiles of {NT} token(s), wtype {wtype} down projection, K={K} (36 blocks over 32 lanes)", source=SRC)


# ------------------------------------------------------------------ k_moe_sg4 (matmul2d, tile list, cooperative epilogue)
def moe_sg4(situ, wtype, K, seed, name):
    rng = np.random.default_rng(seed)
    nexp = 2
    cb = 1                                              # column block 1: situ -> gate rows 32..63, up FF+32..63; else rows 64..127
    nrow_real = FF + 64 if situ else 128
    wb, dq, row_bytes = weights(rng, wtype, nexp * nrow_real, K)
    expert_bytes = nrow_real * row_bytes
    tiles = [(0, 0, 37, 0), (1, 37, 3, 0), (0, 40, 16, 0)]       # counts: 37 (3 of 4 simdgroups on, last has 5), 3, 16
    na = 56
    ar = Arena()
    tl_off, nt_off, xh_off, aw_off, out_off = ar.alloc(64), ar.alloc(4), ar.alloc(na * K // 2 + 16), ar.alloc(na + 8), ar.alloc(na * max(FF, 128) // 2 + 16)
    A = ar.make()
    _tiles(A, tl_off, nt_off, tiles)
    X = rng.normal(0, 0.1 if situ else 1.0, (na, K))
    put_h(A, xh_off, X)
    aw = rng.uniform(0.2, 1.0, na).astype(np.float32)
    put_f(A, aw_off, aw)
    beta, lbeta = 30.0, 20.0
    ldo = 128 if not situ else FF
    args = pk(0, 0, expert_bytes, row_bytes, wtype, 2 * FF if situ else 128, K, xh_off, tl_off, nt_off, out_off, ldo, int(situ), aw_off,
              beta if situ else 0.0, lbeta if situ else 0.0)
    dqe = dq.reshape(nexp, nrow_real, K)
    res = np.zeros((na, ldo))
    for e, as0, cnt, _ in tiles:
        x = h(X[as0:as0 + cnt])
        for c_ in range(2):                              # both column blocks run (grid y = 2)
            if situ:
                gt = x @ h(dqe[e, c_ * 32:c_ * 32 + 32]).T
                up = x @ h(dqe[e, FF + c_ * 32:FF + c_ * 32 + 32]).T
                su = lbeta * np.tanh(up / lbeta)
                res[as0:as0 + cnt, c_ * 32:c_ * 32 + 32] = (aw[as0:as0 + cnt, None] * beta) * np.tanh(gt / beta) / (1 + np.exp(-gt)) * su
            else:
                res[as0:as0 + cnt, c_ * 64:c_ * 64 + 64] = x @ h(dqe[e, c_ * 64:c_ * 64 + 64]).T
    # the weights are staged as half, so the situ path's gate/up see half-rounded weights as above
    if situ:
        dq_desc = "SiTU epilogue (4 quads of gate + matching up quads from the cooperative tensor)"
    else:
        dq_desc = "plain half store of 64 rows"
    return Case(name, "k_moe_sg4", (len(tiles) + 1, cb + 1, 1), (128, 1, 1), {0: wb, 2: bytes(A), 5: args},
                [Out(2, "f16", res.reshape(-1), out_off * 2, 2e-3, 3e-3, label="half [A][ldo]")],
                f"expert tile list with ragged counts 37/3/16 (simdgroups with no tokens skip the matmul), column blocks 0 and 1, wtype {wtype}, "
                f"K={K}: {dq_desc}; grid x has one tile too many", source=SRC)


# ------------------------------------------------------------------ k_gemm (simdgroup_matrix 8x8 GEMM, prefill.metal ~170-250)
def gemm_sgm(seed):
    rng = np.random.default_rng(seed)
    T = 45
    segs = [(8, 100, 96, 104, 0), (30, 40, 128, 48, 1)]   # (wtype, nrows, K, ldo, in2 split)
    ar = Arena()
    Wb = bytearray(); lay = []
    for wtype, nrows, K, ldo, split in segs:
        wb, dq, row_bytes = weights(rng, wtype, nrows, K)
        lay.append((wtype, nrows, K, ldo, split, len(Wb), dq, row_bytes, ar.alloc(T * K), ar.alloc(T * ldo)))
        Wb += wb + bytes((-len(wb)) % 16)
    Wb += bytes(512)
    A = ar.make()
    fields = [len(segs), T, 0, 0]; tiles = 0; outs = []
    for wtype, nrows, K, ldo, split, woff, dq, row_bytes, xi, oo in lay:
        X = rng.normal(0, 1, (T, K)).astype(np.float32)
        if split:                                   # columns [0,K/2) at xi (stride K/2), [K/2,K) at in2 (stride K/2)
            Kx = K // 2
            i1 = xi
            i2 = xi + T * Kx
            put_f(A, i1, X[:, :Kx]); put_f(A, i2, X[:, Kx:])
            in_off, in2_off = i1, i2
        else:
            put_f(A, xi, X); in_off, in2_off = xi, 0
        fields += [woff & 0xFFFFFFFF, woff >> 32, row_bytes, wtype, nrows, K, tiles, in_off, oo, ldo, 0, in2_off]
        tiles += -(-nrows // 64)
        Y = h(X) @ h(dq).T
        full = np.zeros((T, ldo)); full[:, :nrows] = Y
        outs.append(Out(2, "f32", full.reshape(-1), oo, 1e-4, 2e-3, label=f"seg wtype={wtype} nrows={nrows} K={K} split={split}"))
    fields += [0] * (4 + 120 - len(fields))
    return Case("gemm_sgm_T45", "k_gemm", (tiles, -(-T // 32), 1), (128, 1, 1), {0: bytes(Wb), 1: bytes(64), 2: bytes(A), 5: pk(*fields)}, outs,
                "simdgroup_matrix 8x8 GEMM (half operands, f32 accumulate) over 2 segments (Q8_0 K=96 rows=100; bf16 K=128 rows=40 with the "
                "input split across two arrays); T=45 tokens = 2 token tiles, the second ragged; row tiles ragged; padding columns must stay 0",
                source=SRC)


# ------------------------------------------------------------------ k_moe_route4
def route4(seed):
    rng = np.random.default_rng(seed)
    T = 150
    forced = {0: 150, 1: 100, 4: 129, 2: 2, 3: 1}        # expert -> number of tokens that must pick it
    pick = [set() for _ in range(T)]
    for e, n in forced.items():
        for t in rng.permutation(T)[:n]:
            pick[t].add(e)
    others = [e for e in range(5, NEXP)]
    sel = np.zeros((T, 16), dtype=np.float32)
    for t in range(T):
        ids = list(pick[t])
        while len(ids) < TOPK:
            e = int(rng.choice(others))
            if e not in ids:
                ids.append(e)
        ids = [int(i) for i in rng.permutation(ids)]
        sel[t, :TOPK] = ids
        sel[t, TOPK:] = rng.uniform(0.1, 1.0, TOPK)
    sel[7, 5] = 200.0                    # an out-of-range expert id (>= NEXP): inv stays 0xFFFFFFFF, perm tail 0xFFFFFFFF
    sel[90, 0] = 255.0
    n = T * TOPK
    ar = Arena()
    sel_off, perm_off, inv_off, aw_off, ind_off = ar.alloc(T * 16), ar.alloc(n), ar.alloc(n), ar.alloc(n), ar.alloc(40)
    tl = [ar.alloc(4 * 256) for _ in range(4)]
    A = ar.make()
    put_f(A, sel_off, sel.reshape(-1))
    gu_y, dn_y = [FF // 32, FF // 32, FF // 4, FF // 4], [E // 64, E // 64, E // 8, E // 8]
    args = pk(sel_off, T, perm_off, inv_off, aw_off, ind_off, gu_y, dn_y, tl)
    # reference: replicate the kernel's counting + tile classes
    ids = sel[:, :TOPK].astype(np.uint32)
    cnt = np.zeros(NEXP, dtype=np.int64)
    for i in ids.reshape(-1):
        if i < NEXP:
            cnt[i] += 1
    off = np.zeros(NEXP, dtype=np.int64); toff = np.zeros((4, NEXP), dtype=np.int64)
    s = 0; ts = [0, 0, 0, 0]
    for e in range(NEXP):
        c = int(cnt[e]); n128, r = c // 128, c % 128
        off[e] = s; s += c
        toff[:, e] = ts
        ts[0] += n128 + (1 if r > 64 else 0)
        ts[1] += 1 if ((3 <= r <= 64) or (n128 > 0 and 0 < r <= 2)) else 0
        ts[2] += 1 if (n128 == 0 and r == 2) else 0
        ts[3] += 1 if (n128 == 0 and r == 1) else 0
    ind = np.zeros(2 * 4 * 4 + 1, dtype=np.uint32)
    for c in range(4):
        ind[c * 4:c * 4 + 4] = [ts[c], gu_y[c], 1, ts[c]]
        ind[(4 + c) * 4:(4 + c) * 4 + 4] = [ts[c], dn_y[c], 1, ts[c]]
    ind[32] = s
    perm = np.full(n, 0xFFFFFFFF, dtype=np.uint32); inv = np.full(n, 0xFFFFFFFF, dtype=np.uint32)
    awv = np.zeros(n, dtype=np.float32)
    fill = off.copy()
    for e in range(NEXP):
        slot = int(off[e])
        for i in range(n):
            if ids.reshape(-1)[i] == e:
                t, k = divmod(i, TOPK)
                perm[slot] = t; inv[i] = slot; awv[slot] = sel[t, TOPK + k]; slot += 1
    tiles = [np.zeros(4 * 256, dtype=np.uint32) for _ in range(4)]
    for e in range(NEXP):
        c = int(cnt[e]); n128, r = c // 128, c % 128
        for j in range(n128):
            tiles[0][(toff[0, e] + j) * 4:(toff[0, e] + j) * 4 + 4] = [e, off[e] + j * 128, 128, 0]
        if r > 0:
            if r > 64: k_, p = 0, toff[0, e] + n128
            elif r >= 3 or n128 > 0: k_, p = 1, toff[1, e]
            elif r == 2: k_, p = 2, toff[2, e]
            else: k_, p = 3, toff[3, e]
            tiles[k_][p * 4:p * 4 + 4] = [e, off[e] + n128 * 128, r, 0]
    outs = [Out(2, "u32", perm, perm_off, exact=True, label="perm"), Out(2, "u32", inv, inv_off, exact=True, label="inv"),
            Out(2, "u32", awv.view(np.uint32), aw_off, exact=True, label="aw (bits)"), Out(2, "u32", ind, ind_off, exact=True, label="indirect args"),
            ] + [Out(2, "u32", tiles[c], tl[c], exact=True, label=f"tile list class {c}") for c in range(4)]
    return Case("moe_route4", "k_moe_route4", (1, 1, 1), (1024, 1, 1), {2: bytes(A), 5: args}, outs,
                f"4-class MoE router: 150 tokens x 8 experts = 1200 assignments, expert counts {dict((e, int(cnt[e])) for e in forced)}: "
                f"every tile class occurs, two out-of-range expert ids; tile counts per class {ts}; threadgroup atomics + barriers; 1024 threads",
                inline=(5,), source=SRC)


# ------------------------------------------------------------------ k_moe_comb_post_b
def comb_post(seed):
    rng = np.random.default_rng(seed)
    T, S = 7, 20
    mb = T
    ar = Arena()
    yd_off, inv_off, res_off, out_off = ar.alloc(S * E // 2 + 16), ar.alloc(T * TOPK), ar.alloc(T * E), ar.alloc(T * E)
    A = ar.make()
    yd = rng.normal(0, 1, (S, E))
    put_h(A, yd_off, yd)
    inv = rng.integers(0, S, (T, TOPK)).astype(np.uint32)
    inv[2, 3] = 0xFFFFFFFF; inv[5, :] = 0xFFFFFFFF; inv[5, 0] = 4
    put(A, 4 * inv_off, u32b(inv.reshape(-1)))
    res = rng.normal(0, 1, (T, E)); put_f(A, res_off, res)
    cw_off = 4096
    cw = rng.normal(0, 0.3, (4, E)).astype(np.float32)
    PB = bytearray(cw_off + 16 * E); put(PB, cw_off, f32b(cw))
    seq_cs = rng.permutation(T).astype("<u4"); seq_pos = rng.integers(0, 30, T).astype("<u4")
    META = u32b(np.concatenate([seq_cs, seq_pos]))
    base = mb * 3 * (2 * NKV * HD + E)               # branch 3
    ncs = base + mb * 3 * E
    cs_spec, cs_b = random_f32_fill(ncs, seed + 3)
    cs0 = np.frombuffer(cs_b, "<f4").astype(np.float64)
    args = pk(yd_off, inv_off, res_off, out_off, 0, mb, cw_off, 0, T, 0, 0, 0)
    cs = cs0.copy(); out = np.zeros((T, E))
    ydh = h(yd)
    for t in range(T):
        y = np.zeros(E)
        for k in range(TOPK):
            if inv[t, k] != 0xFFFFFFFF:
                y += ydh[inv[t, k]]
        t0 = int(seq_pos[t]) % 3; t1 = (t0 + 1) % 3; t2 = (t1 + 1) % 3
        hb = base + int(seq_cs[t]) * 3 * E
        sl = lambda tap: slice(hb + tap * E, hb + tap * E + E)
        h0, h1, h2 = cs0[sl(t0)], cs0[sl(t1)], cs0[sl(t2)]
        cs[sl(t0)] = y
        out[t] = (y + cw[0] * h0 + cw[1] * h1 + cw[2] * h2 + cw[3] * y) * C5 + res[t]
    return Case("moe_comb_post_b", "k_moe_comb_post_b", (T, -(-E // 1024), 1), (256, 1, 1),
                {1: bytes(PB), 2: bytes(A), 4: cs_b, 5: args, 7: META},
                [Out(2, "f32", out.reshape(-1), out_off, 1e-5, 1e-4, label="out [T][E]"), Out(4, "f32", cs, 0, 1e-5, 1e-4, label="CS pool")],
                "MoE expert sum (half yd gathered through inv, one token with an unrouted slot, one with a single expert) + SoA ring post-conv "
                "+ residual; E=2304 = 2.25 tiles of 1024 (third y tile is mostly past the end)", source=SRC, fills={4: cs_spec})


# ------------------------------------------------------------------ k_attn_prefix_h
def attn_prefix(name, B, pre_n, pre_p0, window, positions, seed, desc):
    rng = np.random.default_rng(seed)
    ntot = B * 3
    pre_cap = 192
    ar = Arena()
    qp_off, rp_off, sink_off, mlo_off = ar.alloc(NKV * ntot * HD // 2 + 16), ar.alloc(NKV * ntot * NREL), ar.alloc(B * NH), ar.alloc(B * NH * (HD + 2))
    A = ar.make()
    q = rng.normal(0, 0.3, (NKV, ntot, HD)); put_h(A, qp_off, q)
    r = rng.normal(0, 0.2, (NKV, ntot, NREL)); put_f(A, rp_off, r)
    sink = rng.uniform(-1, 1, (B, NH)); put_f(A, sink_off, sink)
    rel_off = 4096
    nrel_rows = EXT + AG + 8
    relb = rng.normal(0, 0.5, (nrel_rows, NREL)).astype(np.float32)
    PB = bytearray(rel_off + 4 * nrel_rows * NREL); put(PB, rel_off, f32b(relb))
    pos = np.array(positions, dtype="<u4")
    META = u32b(pos)
    kv_spec, kv_b = random_f16_fill(2 * NKV * pre_cap * HD, seed + 11, 1.0)
    kv = np.frombuffer(kv_b, "<f2").astype(np.float64).reshape(2, NKV, pre_cap, HD)
    args = pk(B, pre_n, pre_p0, pre_cap, 0, NKV * pre_cap * HD, window, qp_off, rp_off, sink_off, mlo_off, rel_off, 0, 0, 0, 0)
    mlo = np.zeros((B, NH, HD + 2))
    qh = h(q)
    for g in range(NKV):
        K_, V_ = kv[0, g, :pre_n], kv[1, g, :pre_n]
        for gr in range(ntot):
            b, hh = divmod(gr, 3)
            qpos = int(pos[b])
            s = K_ @ qh[g, gr]
            kpos = pre_p0 + np.arange(pre_n)
            d = qpos - kpos
            valid = (d >= 0) & ((window == 0) | (d < window if window else True))
            if window:
                valid = (d >= 0) & (d < window)
            m = (d < EXT) & valid
            s = s.copy()
            s[m] += relb[d[m]].astype(np.float64) @ r[g, gr]
            sv = np.where(valid, s, -np.inf)
            Mx = max(sink[b, g * 3 + hh], sv.max())
            p = np.exp(sv - Mx)
            S = np.exp(sink[b, g * 3 + hh] - Mx) + p.sum()
            H_ = g * 3 + hh
            mlo[b, H_, 0] = Mx - sink[b, g * 3 + hh]
            mlo[b, H_, 1] = S
            mlo[b, H_, 2:] = p @ V_
    spread = int(pos.max() - pos.min())
    path = "fast same-position path" if spread == 0 else ("small-spread path (bias via a second matmul2d, 8-simdgroup scope)" if spread <= 32 else "wide-spread path (bias by direct dot)")
    return Case(name, "k_attn_prefix_h", (-(-ntot // 32), NKV, 1), (256, 1, 1), {1: bytes(PB), 2: bytes(A), 7: META, 8: kv_b, 5: args},
                [Out(2, "f32", mlo.reshape(-1), mlo_off, 3e-3, 5e-3, label="partials (m-sink, l, acc[128]) per (b, head)")],
                desc + f" [{path}]", source=SRC, fills={8: kv_spec})


def all_cases():
    cs = [
        wo_post("wo_post_q4k_B21", 21, E, 128, 12, True, 500,
                "fused wo GEMM (matmul2d 16x64x32, cooperative-tensor epilogue) + ring post-conv + residual: Q4_K, K=2304, B=21 tokens "
                "(simdgroup 1 holds 5 tokens, simdgroups 2-3 none), 2 row tiles of 64"),
        wo_post("wo_post_bf16_Kragged_B17", 17, 2288, 100, 30, False, 510,
                "same kernel, bf16 weights, K=2288 (not a multiple of 32), B=17, nrows=100 (second row tile ragged), no residual", ragged_k=True),
        gemm_sg("gemm_sg4_2seg_T19", 19, [(8, 100, 96, 104), (30, 40, 80, 48)], False, 520,
                "segmented tensor GEMM, f32 store through a clipped tensor: seg0 Q8_0 K=96 nrows=100 ldo=104, seg1 bf16 K=80 nrows=40 ldo=48; T=19 tokens "
                "(second simdgroup has 3); padding columns must stay 0",
                mac="seg1: " + K_TAIL_VERDICT % (80, "0.83")),
        gemm_sg("gemm_sg4_hout_T19", 19, [(8, 100, 64, 104)], True, 530,
                "segmented tensor GEMM with half output (register epilogue guarded by r < nrows, t < T): Q8_0 K=64 nrows=100 ldo=104, T=19"),
        moe_dir_gu(2, 768, 540, "moe_dir_gu2_q4k"),
        moe_dir_gu(1, 512, 541, "moe_dir_gu1_q4k"),
        moe_dir_dn(2, 2, 550, "moe_dir_dn2_q4_0"),
        moe_dir_dn(1, 8, 551, "moe_dir_dn1_q8_0"),
        moe_sg4(True, 12, 512, 560, "moe_sg4_gu_q4k"),
        moe_sg4(False, 14, 512, 561, "moe_sg4_dn_q6k"),
        gemm_sgm(570),
        route4(580),
        comb_post(590),
        attn_prefix("attn_prefix_samepos_B11", 11, 150, 0, 0, [200] * 11, 600,
                    "GQA-packed flash decode over the shared prefix with matmul2d (QK, rel-bias, PV; 8-simdgroup scope), B=11 -> 33 query rows = 2 tiles "
                    "(second has 1 row), pre_n=150 (last 64-key chunk ragged), full attention; every query is after the prefix (the fast path does no causal masking, as in the engine)"),
        attn_prefix("attn_prefix_smallspread_B5", 5, 150, 0, 0, [90, 100, 110, 95, 120], 601,
                    "same kernel, B=5 (15 query rows), positions spread 30"),
        attn_prefix("attn_prefix_widewindow_B6", 6, 150, 10, 100, [20, 90, 150, 300, 40, 140], 602,
                    "same kernel, B=6, positions spread 280, sliding window 100, prefix starts at position 10"),
    ]
    return cs
