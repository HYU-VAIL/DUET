"""Triton kernels that read and write packed ternary weights on the GPU.

A layer is a stack of `E` weight matrices [O, I]: one for a dense layer, one per local expert for an MoE projection.
The `index` argument lists the matrices that take part in a call, so `n = len(index)` may be smaller than `E`.

Weights are stored as five base-3 digits per byte (lowest digit first). Each row of a matrix has one scale per group of
128 inputs. Blocks run on the first grid axis because the other axes are limited to 65,535 programs.
"""
import contextlib

import torch
import triton
import triton.language as tl

GROUP = 128         # inputs that share one scale
MX = 32             # inputs that share one exponent in the 8-bit first moment
BLOCK = 1024


def _device(t):
    return torch.cuda.device(t.device) if t.is_cuda else contextlib.nullcontext()


def _blocks(n):
    return triton.cdiv(n, BLOCK)


@triton.jit
def _code_at(codes, ix, valid):
    byte = tl.load(codes + ix // 5, valid, other=0).to(tl.int32)
    digit = ix % 5
    power = tl.where(digit == 0, 1, tl.where(digit == 1, 3, tl.where(digit == 2, 9, tl.where(digit == 3, 27, 81))))
    return ((byte // power) % 3).to(tl.float32) - 1.0


@triton.jit
def _sign(x):
    return (x > 0).to(tl.float32) - (x < 0).to(tl.float32)


# ---- packed weight -> dense matrix -----------------------------------------------------------------------------------

@triton.jit
def _unpack_kernel(codes, scale, index, out, N, NB, I, NG, O, GROUP: tl.constexpr, BLOCK: tl.constexpr):
    e = tl.program_id(1).to(tl.int64)
    src = tl.load(index + e)
    bi = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    byte = tl.load(codes + src * NB + bi, bi < NB, other=0).to(tl.int32)
    for j in tl.static_range(5):
        ix = bi * 5 + j
        valid = ix < N
        s = tl.load(scale + e * O * NG + (ix // I) * NG + (ix % I) // GROUP, valid, other=0.0)
        tl.store(out + e * N + ix, ((byte % 3).to(tl.float32) - 1.0) * s, valid)
        byte = byte // 3


def unpack(codes, scale, index, in_features, dtype):
    """codes [E, bytes], scale [n, O, I/128] -> weight [n, O, I]."""
    n, o, ng = scale.shape
    size, n_bytes = o * in_features, codes.shape[1]
    out = torch.empty((n, o, in_features), device=codes.device, dtype=dtype)
    if n:
        with _device(codes):
            _unpack_kernel[(_blocks(n_bytes), n)](codes, scale.contiguous(), index, out, size, n_bytes, in_features, ng, o,
                                                  GROUP=GROUP, BLOCK=BLOCK, num_warps=4)
    return out


# ---- weight gradient -> optimizer signal and scale gradient ----------------------------------------------------------

@triton.jit
def _signal_kernel(grad, codes, scale, index, scale_grad, O, I, NB, NG, GROUP: tl.constexpr, ROWS: tl.constexpr,
                   OVERWRITE: tl.constexpr):
    e = tl.program_id(1).to(tl.int64)
    src = tl.load(index + e)
    tile = tl.program_id(0)
    g = tile % NG
    row = (tile // NG) * ROWS + tl.arange(0, ROWS)
    col = g * GROUP + tl.arange(0, GROUP)
    inside = row < O
    flat = row[:, None] * I + col[None, :]
    valid = inside[:, None] & (col[None, :] < I)
    G = tl.load(grad + e * O * I + flat, valid, other=0.0)
    code = _code_at(codes + src * NB, flat, valid)
    tl.store(scale_grad + e * O * NG + row * NG + g, tl.sum(tl.where(valid, G * code, 0.0), axis=1), inside)
    if OVERWRITE:
        s = tl.load(scale + e * O * NG + row * NG + g, inside, other=0.0)
        tl.store(grad + e * O * I + flat, -(G * s[:, None]), valid)


def signal_(grad, codes, scale, index, overwrite=True):
    """Overwrites the weight gradient G with -scale * G and returns the scale gradient [n, O, I/128].
    With overwrite=False, G stays as it is."""
    n, o, i = grad.shape
    ng = i // GROUP
    scale_grad = torch.empty((n, o, ng), device=grad.device)
    if n:
        with _device(grad):
            # 128 x 128 tiles with 8 warps: the row sums then add up in the same order as in the paper's code
            _signal_kernel[(triton.cdiv(o, 128) * ng, n)](
                grad, codes, scale.contiguous(), index, scale_grad, o, i, codes.shape[1], ng,
                GROUP=GROUP, ROWS=128, OVERWRITE=overwrite, num_warps=8, num_stages=3, enable_fp_fusion=False)
    return scale_grad


# ---- 8-bit first moment ----------------------------------------------------------------------------------------------

@triton.jit
def _power_of_two(exponent):                        # exponent is stored with the bias of 127 that float32 uses
    return (exponent.to(tl.int32) << 23).to(tl.float32, bitcast=True)


@triton.jit
def _first_moment_kernel(signal, m, exponents, index, seeds, decay, N, alpha, MX: tl.constexpr, BLOCK: tl.constexpr):
    e = tl.program_id(1).to(tl.int64)
    src = tl.load(index + e)
    ix = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = ix < N
    h = tl.load(signal + e * N + ix, valid, other=0.0)
    scale = _power_of_two(tl.load(exponents + src * (N // MX) + ix // MX, valid, other=0))
    old = tl.load(m + src * N + ix, valid, other=0).to(tl.float32) * scale
    new = tl.reshape(tl.where(valid, tl.fma(alpha, h, old * tl.load(decay + e)), 0.0), (BLOCK // MX, MX))
    largest = tl.maximum(tl.max(tl.abs(new), 1), 1.0e-30)
    exponent = tl.minimum(tl.maximum(tl.ceil(tl.log2(largest / 127.0)), -126.0), 127.0)
    draw = tl.rand(tl.load(seeds + e), tl.reshape(ix, (BLOCK // MX, MX)).to(tl.uint32))
    q = tl.floor(new / tl.exp2(exponent[:, None]) + draw)
    q = tl.minimum(tl.maximum(q, -127.0), 127.0).to(tl.int8)
    tl.store(m + src * N + ix, tl.reshape(q, (BLOCK,)), valid)
    b = tl.program_id(0) * (BLOCK // MX) + tl.arange(0, BLOCK // MX)
    tl.store(exponents + src * (N // MX) + b, (exponent + 127.0).to(tl.uint8), b < N // MX)


def update_first_moment_(signal, m, exponents, index, seeds, decay, alpha):
    """m <- decay * m + alpha * signal with stochastic rounding."""
    n, size = signal.shape[0], signal[0].numel()
    with _device(signal):
        _first_moment_kernel[(_blocks(size), n)](signal, m, exponents, index, seeds, decay, size, alpha,
                                                 MX=MX, BLOCK=BLOCK, num_warps=4, enable_fp_fusion=False)


@triton.jit
def _fold_sums_kernel(v, sums, N, weight, BLOCK: tl.constexpr):
    e = tl.program_id(1).to(tl.int64)
    ix = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = ix < N
    old = tl.load(v + e * N + ix, valid, other=0.0)
    tl.store(v + e * N + ix, tl.fma(tl.load(sums + e * N + ix, valid, other=0.0), weight, old), valid)


def fold_sums_(v, sums, weight):
    """v <- sums * weight + v in one rounding (a fused multiply-add), as the paper's code folds the second moment."""
    n, size = v.shape
    with _device(v):
        _fold_sums_kernel[(_blocks(size), n)](v, sums.contiguous(), size, weight, BLOCK=BLOCK, num_warps=4,
                                              enable_fp_fusion=False)


# ---- the experts of an MoE projection: moments straight from the weight gradient --------------------------------------
#
# The paper's code treats the experts of a projection as one group and folds their gradients in one pass: the scale
# gradient, the 8-bit first moment and the partial sums of the second moment all come from 128 x 128 tiles of G. The
# kernels below follow it operation by operation, so that the experts get the same numbers as in the paper's runs.
# `table` has one row per matrix: (stored index, 1 if its moments decay in this call, rounding seed).

EXPERT_TILE = 128


@triton.jit
def _expert_moments_kernel(grad, m, exponents, scale, codes, scale_part, row_part, col_part, table,
                           O, I, NB, NG, NO, NI, beta1, alpha1,
                           SCALE_GRAD: tl.constexpr, UPDATE: tl.constexpr, GROUP: tl.constexpr, BO: tl.constexpr,
                           BI: tl.constexpr, MX: tl.constexpr):
    e = tl.program_id(0).to(tl.int64)
    src = tl.load(table + e * 3)
    first = tl.load(table + e * 3 + 1)
    seed = tl.load(table + e * 3 + 2)
    tile = tl.program_id(1)
    po = tile // NI
    pi = tile % NI
    ro = po * BO + tl.arange(0, BO)
    ci = pi * BI + tl.arange(0, BI)
    mask = (ro[:, None] < O) & (ci[None, :] < I)
    G = tl.load(grad + e * O * I + ro[:, None] * I + ci[None, :], mask, other=0).to(tl.float32)
    if SCALE_GRAD:
        code = _code_at(codes + src * NB, ro[:, None] * I + ci[None, :], mask)
        tl.store(scale_part + e * NI * O + pi * O + ro, tl.sum(tl.where(mask, G * code, 0.), axis=1), ro < O)
    if UPDATE:
        tl.store(row_part + e * NI * O + pi * O + ro, tl.sum(tl.where(mask, G * G, 0.), axis=1), ro < O)
        s = tl.load(scale + e * O * NG + ro * NG + (pi * BI) // GROUP, ro < O, other=0)
        h = G * s[:, None]
        h = h * -1.0
        at = m + src * O * I + ro[:, None] * I + ci[None, :]
        old = tl.load(at, mask, other=0).to(tl.float32)
        base = exponents + src * O * (I // MX)
        exponent = tl.load(base + ro[:, None] * (I // MX) + ci[None, :] // MX, mask, other=127).to(tl.float32) - 127.
        old = old * tl.exp2(exponent)
        old = tl.where(first != 0, old * beta1, old)
        new = tl.fma(alpha1, h, old)
        blocks = tl.reshape(tl.where(mask, new, 0.), (BO, BI // MX, MX))
        largest = tl.maximum(tl.max(tl.abs(blocks), 2), 1.e-30)
        exponent = tl.minimum(tl.maximum(tl.ceil(tl.log2(largest / 127.)), -127.), 127.)
        z = blocks / tl.exp2(exponent[:, :, None])
        offsets = tl.reshape(ro[:, None] * I + ci[None, :], (BO, BI // MX, MX)).to(tl.uint32)
        q = tl.minimum(tl.maximum(tl.floor(z + tl.rand(seed, offsets)), -127.), 127.).to(tl.int8)
        tl.store(at, tl.reshape(q, (BO, BI)), mask)
        cb = tl.min(ci, 0) // MX + tl.arange(0, BI // MX)
        tl.store(base + ro[:, None] * (I // MX) + cb[None, :], (exponent + 127.).to(tl.uint8),
                 (tl.sum(mask.to(tl.int32), 1)[:, None] > 0) & (cb[None, :] < I // MX))
        tl.store(col_part + e * NO * I + po * I + ci, tl.sum(tl.where(mask, 1.0 * (h * h), 0.), axis=0), ci < I)


@triton.jit
def _expert_column_kernel(v, part, table, O, I, NR, beta2, alpha2, eps, BR: tl.constexpr, BC: tl.constexpr):
    e = tl.program_id(0).to(tl.int64)
    src = tl.load(table + e * 3)
    first = tl.load(table + e * 3 + 1)
    ci = tl.program_id(1) * BC + tl.arange(0, BC)
    rr = tl.arange(0, BR)
    values = tl.load(part + e * NR * I + rr[:, None] * I + ci[None, :], (rr[:, None] < NR) & (ci[None, :] < I), other=0)
    delta = tl.sum(values, axis=0) + O * eps
    old = tl.load(v + src * I + ci, ci < I, other=0)
    old = tl.where(first != 0, old * beta2, old)
    tl.store(v + src * I + ci, tl.where(alpha2 == 0, old, tl.fma(alpha2, delta, old)), ci < I)


@triton.jit
def _expert_row_kernel(v, part, scale, table, O, I, CHUNKS, NG, beta2, alpha2, eps,
                       GROUP: tl.constexpr, TILE: tl.constexpr, BR: tl.constexpr, BC: tl.constexpr):
    e = tl.program_id(0).to(tl.int64)
    src = tl.load(table + e * 3)
    first = tl.load(table + e * 3 + 1)
    ro = tl.program_id(1) * BR + tl.arange(0, BR)
    cc = tl.arange(0, BC)
    valid = (cc[:, None] < CHUNKS) & (ro[None, :] < O)
    values = tl.load(part + e * CHUNKS * O + cc[:, None] * O + ro[None, :], valid, other=0)
    s = tl.load(scale + e * O * NG + ro[None, :] * NG + ((cc * TILE) // GROUP)[:, None], valid, other=0)
    delta = 1.0 * tl.sum(values * s * s, axis=0) + I * eps
    old = tl.load(v + src * O + ro, ro < O, other=0)
    old = tl.where(first != 0, old * beta2, old)
    tl.store(v + src * O + ro, tl.where(alpha2 == 0, old, tl.fma(alpha2, delta, old)), ro < O)


def expert_moments_(grad, codes, m, exponents, v_row, v_col, scale, table, beta1, beta2, update, scale_grad):
    """Folds the weight gradients G [n, O, I] of the experts in `table` into their moments (if `update`) and returns
    their scale gradients [n, O, I/128] (if `scale_grad`). The signal is h = -scale * G; the row sums of the second
    moment are taken from G and multiplied by scale^2 afterwards, as in the paper's code."""
    n, o, i = grad.shape
    ng, tile = i // GROUP, EXPERT_TILE
    no, ni = triton.cdiv(o, tile), triton.cdiv(i, tile)
    f32 = dict(device=grad.device, dtype=torch.float32)
    scale_part = torch.empty((n, ni, o), **f32) if scale_grad else None
    row_part, col_part = torch.empty((n, ni, o), **f32), torch.empty((n, no, i), **f32)
    scale = scale.contiguous()
    with _device(grad):
        _expert_moments_kernel[(n, no * ni)](
            grad, m, exponents, scale, codes, row_part if scale_part is None else scale_part, row_part, col_part,
            table, o, i, codes.shape[1], ng, no, ni, beta1, (1 - beta1) * 1.0,
            SCALE_GRAD=scale_grad, UPDATE=update, GROUP=GROUP, BO=tile, BI=tile, MX=MX,
            num_warps=8, num_stages=3, enable_fp_fusion=False)
        if update:
            _expert_column_kernel[(n, triton.cdiv(i, 128))](
                v_col, col_part, table, o, i, no, beta2, (1 - beta2) * 1.0, 1e-30,
                BR=triton.next_power_of_2(no), BC=128, num_warps=4, enable_fp_fusion=False)
            _expert_row_kernel[(n, triton.cdiv(o, 128))](
                v_row, row_part, scale, table, o, i, ni, ng, beta2, (1 - beta2) * 1.0, 1e-30,
                GROUP=GROUP, TILE=tile, BR=128, BC=triton.next_power_of_2(ni), num_warps=4, enable_fp_fusion=False)
    if not scale_grad:
        return None
    return scale_part.transpose(1, 2).contiguous()          # one input tile per scale group


@triton.jit
def _direction_kernel(m, exponents, index, row, col, norm, inverse, out, N, I, O, eps,
                      MX: tl.constexpr, BLOCK: tl.constexpr):
    e = tl.program_id(1).to(tl.int64)
    src = tl.load(index + e)
    ix = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = ix < N
    scale = _power_of_two(tl.load(exponents + src * (N // MX) + ix // MX, valid, other=0))
    mean = tl.load(m + src * N + ix, valid, other=0).to(tl.float32) * scale * tl.load(inverse + e)
    a = tl.load(row + e * O + ix // I, valid, other=0.0)
    b = tl.load(col + e * I + ix % I, valid, other=0.0)
    tl.store(out + e * N + ix, tl.div_rn(mean, (a * b) * tl.load(norm + e) + eps), valid)


def direction(m, exponents, index, v_row, v_col, inverse1, correction2, eps):
    """Adam direction from the 8-bit first moment and the rank-1 second moment (row sums and column sums).
    inverse1 = 1 / (1 - beta1^t), correction2 = 1 - beta2^t, one per matrix."""
    n, o, i = len(index), v_row.shape[1], v_col.shape[1]
    norm = (torch.stack([row.sum() for row in v_row]).clamp_min(1e-30) * correction2).rsqrt()
    out = torch.empty((n, o, i), device=m.device)
    with _device(m):
        _direction_kernel[(_blocks(o * i), n)](m, exponents, index, v_row.sqrt(), v_col.sqrt(), norm, inverse1,
                                               out, o * i, i, o, eps, MX=MX, BLOCK=BLOCK, num_warps=4, enable_fp_fusion=False)
    return out


# ---- flips -----------------------------------------------------------------------------------------------------------

@triton.jit
def _score_kernel(codes, u, coeff, index, score, N, NB, I, NG, O, GROUP: tl.constexpr, BLOCK: tl.constexpr):
    e = tl.program_id(1).to(tl.int64)
    src = tl.load(index + e)
    ix = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = ix < N
    code = _code_at(codes + src * NB, ix, valid)
    step = tl.load(u + e * N + ix, valid, other=0.0)
    target = tl.minimum(tl.maximum(code + _sign(step), -1.0), 1.0)
    c = tl.load(coeff + e * O * NG + (ix // I) * NG + (ix % I) // GROUP, valid, other=0.0)
    tl.store(score + e * N + ix, tl.minimum(tl.abs(step) * c * (target != code).to(tl.float32), 1.0), valid)


def flip_score(codes, u, coeff, index):
    """min(1, coeff * |u|) for codes that can move in the direction of u, 0 for the others."""
    n, o, i = u.shape
    score = torch.empty_like(u)
    with _device(u):
        _score_kernel[(_blocks(o * i), n)](codes, u, coeff.contiguous(), index, score, o * i, codes.shape[1], i, i // GROUP, o,
                                           GROUP=GROUP, BLOCK=BLOCK, num_warps=4, enable_fp_fusion=False)
    return score


@triton.jit
def _topk_kernel(score, budget, flip, I, BLOCK: tl.constexpr):
    """One program per row. The bits of nonnegative floats order like integers, so 30 counts find the budget-th largest
    score bit by bit (scores are at most 1), without sorting."""
    row = tl.program_id(0).to(tl.int64)
    ix = tl.arange(0, BLOCK)
    valid = ix < I
    bits = tl.load(score + row * I + ix, valid, other=0.0).to(tl.int32, bitcast=True)
    bits = tl.where((bits > 0) & (bits <= 0x3F800000), bits, 0)    # drops NaN
    left = tl.load(budget + row).to(tl.int32)
    last = 0
    for j in tl.static_range(30):
        higher = last | (1 << (29 - j))
        last = tl.where(tl.sum((bits >= higher).to(tl.int32), axis=0) >= left, higher, last)
    above = bits > last
    ties = (bits == last) & (bits > 0)
    left -= tl.sum(above.to(tl.int32), axis=0)
    tl.store(flip + row * I + ix, above | (ties & (tl.cumsum(ties.to(tl.int32), axis=0) <= left)), valid)


def topk(score, budget, sort=None):
    """Marks the `budget` [n, O] largest positive scores of each row of `score` [n, O, I]. The kernel takes the first ones
    among equals. `sort` uses torch.topk instead, the default on the CPU, where the interpreter is slow row by row."""
    n, o, i = score.shape
    if sort or sort is None and not score.is_cuda:
        flip, most = torch.zeros_like(score, dtype=torch.bool), min(int(budget.max()), i)
        if most > 0:
            top, position = torch.nan_to_num(score, nan=0.0).topk(most, dim=2)
            flip.scatter_(2, position, (torch.arange(most, device=score.device) < budget.unsqueeze(2)) & (top > 0))
        return flip
    flip = torch.empty_like(score, dtype=torch.bool)
    block = triton.next_power_of_2(i)
    with _device(score):
        _topk_kernel[(n * o,)](score, budget.contiguous(), flip, i, BLOCK=block, num_warps=8 if block <= 2048 else 16)
    return flip


@triton.jit
def _flip_kernel(codes, u, flip, m, index, N, NB, STEP: tl.constexpr, BLOCK: tl.constexpr):
    e = tl.program_id(1).to(tl.int64)
    src = tl.load(index + e)
    bi = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    byte = tl.load(codes + src * NB + bi, bi < NB, other=0).to(tl.int32)
    packed = tl.zeros((BLOCK,), tl.int32)
    power = 1
    for j in tl.static_range(5):
        ix = bi * 5 + j
        valid = ix < N
        code = (byte % 3).to(tl.float32) - 1.0
        byte = byte // 3
        fire = tl.load(flip + e * N + ix, valid, other=0).to(tl.int1)
        moved = tl.minimum(tl.maximum(code + STEP * _sign(tl.load(u + e * N + ix, valid, other=0.0)), -1.0), 1.0)
        packed += tl.where(valid, (tl.where(fire, moved, code) + 1.0).to(tl.int32), 0) * power
        power *= 3
        tl.store(m + src * N + ix, tl.zeros((BLOCK,), m.dtype.element_ty), valid & fire)
    tl.store(codes + src * NB + bi, packed.to(tl.uint8), bi < NB)


def flip_(codes, u, flip, m, index, binary):
    """Moves the selected codes one level in the direction of u and clears their first moment."""
    n, size = u.shape[0], u[0].numel()
    with _device(u):
        _flip_kernel[(_blocks(codes.shape[1]), n)](codes, u, flip, m, index, size, codes.shape[1],
                                                   STEP=2 if binary else 1, BLOCK=BLOCK, num_warps=4, enable_fp_fusion=False)
