"""Inference straight from packed ternary weights. The layers never hold a BF16 copy of their weight.

    model = load('runs/14b/ternary', device='cuda')

Weights are rearranged once, when they are loaded, into 2 bits per weight: int32 words of shape [K / 16, O], where
word j of chunk c holds the codes of inputs k = 256 c + 16 d + j in bits 2d and 2d + 1 (d = 0..15). Output rows are
contiguous, so each thread reads the same input for several rows.

The product picks one of three paths by the number of rows M of the input:
    gemv    M = 1       no tensor cores; one mask and one FMA per weight
    pd      M <= 64     one small tensor-core product per digit d
    deq     M > 64      the layer is unpacked to BF16 for the call and multiplied by cuBLAS
The kernels compute in FP32 and round the output to BF16, and the paths for M <= 64 add partial sums in a varying
order. So results can differ in the last bit from the unpacked model and from run to run. With `exact=True`, every
product unpacks its layer to BF16 for the call and uses the same matrix products as the unpacked model, which gives
the same outputs bit for bit while the weights stay packed in memory.
"""
import re

import torch
import torch.nn as nn
import triton
import triton.language as tl
import triton.testing
from transformers import AutoConfig, AutoModelForCausalLM, GenerationConfig

from .checkpoint import Reader, local

GROUP = 128
CHUNK = 256                     # inputs per 16 words
PD_MAX = 64


def _interpreted(x):
    return not x.is_cuda


# ---- rearranging the packed codes ------------------------------------------------------------------------------------

def _digits(code, first, last, columns):
    """Rows [first, last) of a matrix packed with five codes per byte, as uint8 code + 1."""
    a, b = first * columns, last * columns
    byte = code[a // 5:(b + 4) // 5].to(torch.int16)
    digits = []
    for _ in range(5):
        digits.append(byte % 3)
        byte = byte // 3
    flat = torch.stack(digits, dim=1).reshape(-1)
    start = a - a // 5 * 5
    return flat[start:start + b - a].to(torch.uint8).view(last - first, columns)


def _words(c):
    """uint8 [R, I] -> int32 [R, I' / 16], I' rounded up to 256. Padding is code 0."""
    rows, columns = c.shape
    padded = -(-columns // CHUNK) * CHUNK
    c = torch.cat([c, c.new_ones(rows, padded - columns)], dim=1).to(torch.int64).view(rows, -1, 16, 16)
    shift = torch.arange(0, 32, 2, device=c.device).view(1, 1, 16, 1)
    w = (c << shift).sum(2)
    w = w - ((w >= 2 ** 31).to(torch.int64) << 32)          # as int32 bits
    return w.to(torch.int32).view(rows, -1)


@torch.no_grad()
def repack(code, rows, columns, block=2048):
    """Five codes per byte, flat -> int32 [I' / 16, O] for the kernels. Works block by block on the code's device."""
    if columns % GROUP:
        raise ValueError(f'the input size must be a multiple of {GROUP}')
    return torch.cat([_words(_digits(code, r, min(r + block, rows), columns)) for r in range(0, rows, block)]).t() \
        .contiguous()


def codes_of(packed, rows, columns):
    """Inverse of `repack`, for tests: float [O, I] in {-1, 0, +1}."""
    shift = torch.arange(0, 32, 2, device=packed.device, dtype=torch.int32).view(1, 1, 16, 1)
    c = (packed.t().reshape(rows, -1, 1, 16) >> shift) & 3
    return c.reshape(rows, -1)[:, :columns].float() - 1


# ---- kernels ---------------------------------------------------------------------------------------------------------
#
# Masking digit d of word w gives c * 2^(2d). Reinterpreted as float32, that is the subnormal c * 2^(2d - 149) for
# d <= 10, and the same holds for w >> 22 and the digits from 11 on. Multiplying by powers of two is exact, so
#     gemv: c * x = f * (x * 2^(100 - 2d)) * 2^49          (c - 1 by subtracting the sum of x separately)
#     pd:   (c - 1) * 2^-23 = f * 2^(126 - 2d) - 2^-23     (scaled back by 2^23 at the end)
# need one mask and one FMA per weight, with no shift or integer conversion. FMAs handle subnormals at full speed;
# flushing them to zero would break this.

_XS = tl.constexpr(2.0 ** 100)
_YS = tl.constexpr(2.0 ** 49)


@triton.jit
def _digit(w, high, d: tl.constexpr):
    if d < 11:
        return (w & (3 << (2 * d))).to(tl.float32, bitcast=True)
    else:
        return (high & (3 << (2 * (d - 11)))).to(tl.float32, bitcast=True)


@triton.jit
def _row(X, r: tl.constexpr, stride_xm, k, valid, M):
    return tl.load(X + r * stride_xm + k, mask=valid & (r < M), other=0.0).to(tl.float32)


@triton.jit
def _store(Y, r: tl.constexpr, stride_ym, offs_n, n_mask, M, y, SPLIT_K: tl.constexpr):
    mask = n_mask & (r < M)
    if SPLIT_K == 1:
        tl.store(Y + r * stride_ym + offs_n, y.to(Y.dtype.element_ty), mask=mask)
    else:
        tl.atomic_add(Y + r * stride_ym + offs_n, y, mask=mask, sem='relaxed')


@triton.jit
def _gemv_kernel(X, W, S, Y, M, N, K, MB, stride_xm, stride_wk, stride_sn, stride_ym,
                 GROUP: tl.constexpr, MM: tl.constexpr, BN: tl.constexpr, CH: tl.constexpr, SPLIT_K: tl.constexpr):
    """y = sum over groups of scale * (sum of c * x - sum of x), for up to MM (1, 2 or 4) rows of x."""
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_n = pid_n * BN + tl.arange(0, BN)
    n_mask = offs_n < N
    jj = tl.arange(0, 16 * CH)
    words = tl.cdiv(K, 256) * 16
    a0 = tl.zeros((16 * CH, BN), dtype=tl.float32)
    a1 = tl.zeros((16 * CH, BN), dtype=tl.float32)
    a2 = tl.zeros((16 * CH, BN), dtype=tl.float32)
    a3 = tl.zeros((16 * CH, BN), dtype=tl.float32)
    steps = tl.cdiv(words, 16 * CH)
    per = tl.cdiv(steps, SPLIT_K)
    for it in range(pid_k * per, tl.minimum(steps, (pid_k + 1) * per)):
        wi = it * 16 * CH + jj
        w = tl.load(W + wi[:, None] * stride_wk + offs_n[None, :], mask=(wi < words)[:, None] & n_mask[None, :],
                    other=0x55555555)
        k0 = (wi // 16) * 256 + (wi % 16)
        g0 = (wi // 16) * 2
        s_lo = tl.load(S + offs_n[None, :] * stride_sn + g0[:, None],
                       mask=(g0 * GROUP < K)[:, None] & n_mask[None, :], other=0.0).to(tl.float32)
        s_hi = tl.load(S + offs_n[None, :] * stride_sn + g0[:, None] + 1,
                       mask=((g0 + 1) * GROUP < K)[:, None] & n_mask[None, :], other=0.0).to(tl.float32)
        high = w >> 22
        p0 = tl.zeros((16 * CH, BN), dtype=tl.float32)
        p1 = tl.zeros((16 * CH, BN), dtype=tl.float32)
        p2 = tl.zeros((16 * CH, BN), dtype=tl.float32)
        p3 = tl.zeros((16 * CH, BN), dtype=tl.float32)
        q0 = tl.zeros((16 * CH,), dtype=tl.float32)
        q1 = tl.zeros((16 * CH,), dtype=tl.float32)
        q2 = tl.zeros((16 * CH,), dtype=tl.float32)
        q3 = tl.zeros((16 * CH,), dtype=tl.float32)
        for d in tl.static_range(16):
            if d == 8:                                      # digits 0-7 and 8-15 belong to different groups
                a0 += (p0 * _YS - q0[:, None]) * s_lo
                p0 = tl.zeros((16 * CH, BN), dtype=tl.float32)
                q0 = tl.zeros((16 * CH,), dtype=tl.float32)
                if MM > 1:
                    a1 += (p1 * _YS - q1[:, None]) * s_lo
                    p1 = tl.zeros((16 * CH, BN), dtype=tl.float32)
                    q1 = tl.zeros((16 * CH,), dtype=tl.float32)
                if MM > 2:
                    a2 += (p2 * _YS - q2[:, None]) * s_lo
                    a3 += (p3 * _YS - q3[:, None]) * s_lo
                    p2 = tl.zeros((16 * CH, BN), dtype=tl.float32)
                    p3 = tl.zeros((16 * CH, BN), dtype=tl.float32)
                    q2 = tl.zeros((16 * CH,), dtype=tl.float32)
                    q3 = tl.zeros((16 * CH,), dtype=tl.float32)
            f = _digit(w, high, d)
            k = k0 + 16 * d
            valid = k < K
            x0 = _row(X, 0, stride_xm, k, valid, M)
            q0 += x0
            p0 += f * (x0 * (_XS / (1 << (2 * (d % 11)))))[:, None]
            if MM > 1:
                x1 = _row(X, 1, stride_xm, k, valid, M)
                q1 += x1
                p1 += f * (x1 * (_XS / (1 << (2 * (d % 11)))))[:, None]
            if MM > 2:
                x2 = _row(X, 2, stride_xm, k, valid, M)
                x3 = _row(X, 3, stride_xm, k, valid, M)
                q2 += x2
                q3 += x3
                p2 += f * (x2 * (_XS / (1 << (2 * (d % 11)))))[:, None]
                p3 += f * (x3 * (_XS / (1 << (2 * (d % 11)))))[:, None]
        a0 += (p0 * _YS - q0[:, None]) * s_hi
        if MM > 1:
            a1 += (p1 * _YS - q1[:, None]) * s_hi
        if MM > 2:
            a2 += (p2 * _YS - q2[:, None]) * s_hi
            a3 += (p3 * _YS - q3[:, None]) * s_hi
    _store(Y, 0, stride_ym, offs_n, n_mask, M, tl.sum(a0, axis=0), SPLIT_K)
    if MM > 1:
        _store(Y, 1, stride_ym, offs_n, n_mask, M, tl.sum(a1, axis=0), SPLIT_K)
    if MM > 2:
        _store(Y, 2, stride_ym, offs_n, n_mask, M, tl.sum(a2, axis=0), SPLIT_K)
        _store(Y, 3, stride_ym, offs_n, n_mask, M, tl.sum(a3, axis=0), SPLIT_K)


@triton.jit
def _pd_kernel(X, W, S, Y, M, N, K, MB, stride_xm, stride_wk, stride_sn, stride_ym,
               GROUP: tl.constexpr, F32DOT: tl.constexpr, BN: tl.constexpr, BM: tl.constexpr, SPLIT_K: tl.constexpr):
    """One iteration = one chunk of 256 inputs (two groups). Digit d covers k = 256 c + 16 d + [0, 16)."""
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_k = tl.program_id(2)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_m = pid_m * BM + tl.arange(0, BM)
    n_mask = offs_n < N
    m_mask = offs_m < M
    j = tl.arange(0, 16)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    chunks = tl.cdiv(K, 256)
    per = tl.cdiv(chunks, SPLIT_K)
    for c in range(pid_k * per, tl.minimum(chunks, (pid_k + 1) * per)):
        w = tl.load(W + (c * 16 + j)[:, None] * stride_wk + offs_n[None, :], mask=n_mask[None, :], other=0x55555555)
        high = w >> 22
        s_lo = tl.load(S + offs_n * stride_sn + 2 * c, mask=n_mask, other=0.0).to(tl.float32)
        s_hi = tl.load(S + offs_n * stride_sn + 2 * c + 1, mask=n_mask & ((2 * c + 1) * GROUP < K),
                       other=0.0).to(tl.float32)
        lo = tl.zeros((BM, BN), dtype=tl.float32)
        hi = tl.zeros((BM, BN), dtype=tl.float32)
        for d in tl.static_range(16):
            t = (_digit(w, high, d) * (2.0 ** (126 - 2 * (d % 11))) - (2.0 ** -23)).to(tl.bfloat16)
            k = c * 256 + 16 * d + j
            xd = tl.load(X + offs_m[:, None] * stride_xm + k[None, :], mask=m_mask[:, None] & (k < K)[None, :],
                         other=0.0).to(tl.bfloat16)
            if F32DOT:          # the interpreter multiplies BF16 bit patterns, so it gets FP32 (the values are exact)
                xd, t = xd.to(tl.float32), t.to(tl.float32)
            if d < 8:
                lo = tl.dot(xd, t, lo)
            else:
                hi = tl.dot(xd, t, hi)
        acc += lo * s_lo[None, :] + hi * s_hi[None, :]
    acc = acc * (2.0 ** 23)
    pointer = Y + offs_m[:, None] * stride_ym + offs_n[None, :]
    mask = m_mask[:, None] & n_mask[None, :]
    if SPLIT_K == 1:
        tl.store(pointer, acc.to(Y.dtype.element_ty), mask=mask)
    else:
        tl.atomic_add(pointer, acc, mask=mask, sem='relaxed')


@triton.jit
def _deq_kernel(W, S, OUT, CNT, N, K, stride_we, stride_wk, stride_se, stride_sn, HAS_CNT: tl.constexpr,
                GROUP: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """Writes scale * code as BF16 [N, K]. The third grid axis is the expert; with CNT, experts without tokens skip."""
    e = tl.program_id(2)
    if HAS_CNT:
        if tl.load(CNT + e) == 0:
            return
    W += e * stride_we
    S += e * stride_se
    OUT += e.to(tl.int64) * N * K
    offs_n = tl.program_id(0) * BN + tl.arange(0, BN)
    k = tl.program_id(1) * BK + tl.arange(0, BK)
    n_mask = offs_n < N
    row = (k // 256) * 16 + (k % 16)
    shift = ((k // 16) % 16) * 2
    w = tl.load(W + row[:, None] * stride_wk + offs_n[None, :], mask=n_mask[None, :], other=0x55555555)
    c = ((w >> shift[:, None]) & 3).to(tl.float32) - 1.0
    inside = n_mask[None, :] & (k < K)[:, None]
    s = tl.load(S + offs_n[None, :] * stride_sn + (k // GROUP)[:, None], mask=inside, other=0.0).to(tl.float32)
    tl.store(OUT + offs_n[None, :] * K + k[:, None], (c * s).to(tl.bfloat16), mask=inside)


@triton.jit
def _tile(W, k, offs_n, n_mask, stride_wk):
    """Codes of inputs k as a BF16 tile [BK, BN]."""
    row = (k // 256) * 16 + (k % 16)
    shift = ((k // 16) % 16) * 2
    w = tl.load(W + row[:, None] * stride_wk + offs_n[None, :], mask=n_mask[None, :], other=0x55555555)
    c = (w >> shift[:, None]) & 3
    return ((c | 0x4B000000).to(tl.float32, bitcast=True) - 8388609.0).to(tl.bfloat16)       # c - 1, exact


# The autotuning candidates won on an H200 against wider sweeps.
def _config(num_warps, num_stages, **kw):
    return triton.Config(kw, num_warps=num_warps, num_stages=num_stages)


_GEMV = [_config(2, 2, BN=16, CH=1, SPLIT_K=8), _config(4, 3, BN=32, CH=1, SPLIT_K=4), _config(2, 3, BN=16, CH=1, SPLIT_K=4),
         _config(4, 4, BN=32, CH=2, SPLIT_K=8), _config(2, 3, BN=16, CH=2, SPLIT_K=4), _config(4, 2, BN=32, CH=1, SPLIT_K=8)]
_PD = [_config(4, 3, BM=16, BN=128, SPLIT_K=4), _config(4, 3, BM=16, BN=64, SPLIT_K=4), _config(8, 3, BM=16, BN=64, SPLIT_K=4),
       _config(4, 3, BM=16, BN=128, SPLIT_K=2), _config(4, 3, BM=16, BN=64, SPLIT_K=8),
       _config(4, 3, BM=32, BN=128, SPLIT_K=4), _config(4, 3, BM=32, BN=128, SPLIT_K=2)]


def _fewer_rows(configs, named_args, **kw):
    return [c for c in configs if c.kwargs['BM'] <= max(16, triton.next_power_of_2(named_args['M']))] or configs[:1]


def _bench(fn, quantiles):
    return triton.testing.do_bench_cudagraph(fn, rep=20, quantiles=quantiles)


_TUNE = dict(key=['N', 'K', 'MB'], reset_to_zero=['Y'], cache_results=True, do_bench=_bench)
_KERNELS = {'gemv': triton.autotune(configs=_GEMV, **_TUNE)(_gemv_kernel),
            'pd': triton.autotune(configs=_PD, prune_configs_by={'early_config_prune': _fewer_rows}, **_TUNE)(_pd_kernel)}
_FIXED = {'gemv': _GEMV[1], 'pd': _PD[1]}                   # without a GPU, where nothing can be timed
_LAUNCH = {}


def _bucket(m):
    """Rows rounded up to a power of two, so that the tuning does not run again for every length."""
    return 1 if m <= 1 else min(triton.next_power_of_2(m), 4096)


def linear(x, packed, scale, out_features):
    """F.linear(x, scale * code) without building scale * code. x [..., I] -> BF16 [..., O]."""
    shape, k = x.shape, x.shape[-1]
    xx = x.reshape(-1, k).to(torch.bfloat16)
    if xx.stride(-1) != 1:
        xx = xx.contiguous()
    m, n = xx.shape[0], out_features
    if m > PD_MAX:
        return nn.functional.linear(xx, dequant(packed, scale, n, k)).view(*shape[:-1], n)
    path, mb = 'gemv' if m == 1 else 'pd', _bucket(m)
    kernel = _KERNELS[path]
    kw = dict(GROUP=GROUP, **({'MM': mb} if path == 'gemv' else {'F32DOT': _interpreted(x)}))

    def grid(meta):
        blocks = triton.cdiv(n, meta['BN'])
        return (blocks, meta['SPLIT_K']) if path == 'gemv' else (blocks, triton.cdiv(m, meta['BM']), meta['SPLIT_K'])

    def args(y):
        return xx, packed, scale, y, m, n, k, mb, xx.stride(0), packed.stride(0), scale.stride(0), y.stride(0)

    if _interpreted(x):
        y, config = torch.zeros(m, n), _FIXED[path]
        kernel.fn[grid({**config.kwargs, **kw})](*args(y), **config.kwargs, **kw)
        return y.to(torch.bfloat16).view(*shape[:-1], n)
    # Calling the autotuner costs about 40 us per call, more than the kernel when decoding. So the first call of every
    # shape tunes and compiles, and later calls launch the compiled kernel directly. Triton specializes on whether
    # integers and pointers are multiples of 16, so the key includes those properties.
    key = (path, n, k, mb, m % 16 == 0, x.device.index, xx.data_ptr() % 16 == 0, xx.stride(0) % 16 == 0,
           scale.data_ptr() % 16 == 0, scale.stride(0) % 16 == 0, packed.data_ptr() % 16 == 0)
    if key in _LAUNCH:
        compiled, config, split, constants = _LAUNCH[key]
        y = torch.zeros(m, n, device=x.device) if split else torch.empty(m, n, device=x.device, dtype=torch.bfloat16)
        compiled[(*grid(config.kwargs), 1, 1)[:3]](*args(y), *constants)     # a compiled kernel takes a 3D grid
    else:
        y = torch.zeros(m, n, device=x.device)
        kernel[grid](*args(y), **kw)
        config = kernel.best_config
        split = config.kwargs['SPLIT_K'] > 1
        target = y if split else torch.empty(m, n, device=x.device, dtype=torch.bfloat16)
        values = {**kw, **config.kwargs}
        compiled = kernel.fn.warmup(*args(target), **values, num_warps=config.num_warps,
                                    num_stages=config.num_stages, grid=grid(config.kwargs))
        constants = tuple(values[name] for name in kernel.fn.arg_names[12:])
        _LAUNCH[key] = (compiled, config, split, constants)
    return y.to(torch.bfloat16).view(*shape[:-1], n)


@torch.no_grad()
def dequant(packed, scale, rows, columns, counts=None, out=None):
    """scale * code as BF16 [..., O, I]. With an expert axis and `counts`, only experts with counts != 0 are written."""
    lead = packed.shape[:-2]
    experts = packed.shape[0] if lead else 1
    if out is None:
        out = torch.empty(*lead, rows, columns, device=packed.device, dtype=torch.bfloat16)
    _deq_kernel[(triton.cdiv(rows, 64), triton.cdiv(columns, 64), experts)](
        packed, scale, out, scale if counts is None else counts, rows, columns,
        packed.stride(0) if lead else 0, packed.stride(-2), scale.stride(0) if lead else 0, scale.stride(-2),
        HAS_CNT=counts is not None, GROUP=GROUP, BN=64, BK=64)
    return out


# ---- mixture of experts ----------------------------------------------------------------------------------------------

@triton.jit
def _moe_kernel(X, W, S, Y, SID, EID, N, K, NV, TOPK, stride_xm, stride_we, stride_wk, stride_se, stride_sn, stride_ym,
                GROUP: tl.constexpr, F32DOT: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """Y[r] = X[r // TOPK] @ W[e].T for the BM pairs r of block pid_m, which all go to expert e = EID[pid_m]."""
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    e = tl.load(EID + pid_m)
    if e < 0:
        return
    rows = tl.load(SID + pid_m * BM + tl.arange(0, BM)).to(tl.int64)
    m_mask = rows < NV
    W += e.to(tl.int64) * stride_we
    S += e.to(tl.int64) * stride_se
    offs_n = pid_n * BN + tl.arange(0, BN)
    n_mask = offs_n < N
    r = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for it in range(tl.cdiv(K, BK)):
        k = it * BK + r
        t = _tile(W, k, offs_n, n_mask, stride_wk)
        xt = tl.load(X + (rows // TOPK)[:, None] * stride_xm + k[None, :], mask=m_mask[:, None] & (k < K)[None, :],
                     other=0.0).to(tl.bfloat16)
        s = tl.load(S + offs_n * stride_sn + (it * BK) // GROUP, mask=n_mask, other=0.0).to(tl.float32)
        if F32DOT:              # the interpreter multiplies BF16 bit patterns, so it gets FP32
            acc += tl.dot(xt.to(tl.float32), t.to(tl.float32)) * s[None, :]
        else:
            acc += tl.dot(xt, t) * s[None, :]
    tl.store(Y + rows[:, None] * stride_ym + offs_n[None, :], acc.to(Y.dtype.element_ty),
             mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _row_product(X, W, S, offs_n, n_mask, K, stride_wk, stride_sn, GROUP: tl.constexpr, BN: tl.constexpr):
    """Sum over k of x[k] * scale[n, k // 128] * code[n, k] for one row x: FP32 [BN]."""
    jj = tl.arange(0, 16)
    words = tl.cdiv(K, 256) * 16
    acc = tl.zeros((16, BN), dtype=tl.float32)
    for it in range(tl.cdiv(words, 16)):
        wi = it * 16 + jj
        inside = wi < words
        w = tl.load(W + wi[:, None] * stride_wk + offs_n[None, :], mask=inside[:, None] & n_mask[None, :],
                    other=0x55555555)
        k0 = (wi // 16) * 256 + (wi % 16)
        g0 = (wi // 16) * 2
        s_lo = tl.load(S + offs_n[None, :] * stride_sn + g0[:, None],
                       mask=(inside & (g0 * GROUP < K))[:, None] & n_mask[None, :], other=0.0).to(tl.float32)
        s_hi = tl.load(S + offs_n[None, :] * stride_sn + g0[:, None] + 1,
                       mask=(inside & ((g0 + 1) * GROUP < K))[:, None] & n_mask[None, :], other=0.0).to(tl.float32)
        lo = tl.zeros((16, BN), dtype=tl.float32)
        hi = tl.zeros((16, BN), dtype=tl.float32)
        for d in tl.static_range(16):
            c = ((w >> (2 * d)) & 3).to(tl.float32) - 1.0
            k = k0 + 16 * d
            x = tl.load(X + k, mask=inside & (k < K), other=0.0).to(tl.float32)
            if d < 8:
                lo += c * x[:, None]
            else:
                hi += c * x[:, None]
        acc += lo * s_lo + hi * s_hi
    return tl.sum(acc, axis=0)


@triton.jit
def _decode_up_kernel(X, GU, GS, H, IDX, K, N, TOPK, stride_xm, stride_we, stride_wk, stride_se, stride_sn, stride_hm,
                      GROUP: tl.constexpr, BN: tl.constexpr, INTERPRETED: tl.constexpr):
    """h[r] = silu(x @ gate[e].T) * (x @ up[e].T) for pair r, expert e = IDX[r] and x = X[r // TOPK]."""
    pid_n = tl.program_id(0)
    r = tl.program_id(1)
    e = tl.load(IDX + r).to(tl.int64)
    x = X + (r // TOPK).to(tl.int64) * stride_xm
    offs_n = pid_n * BN + tl.arange(0, BN)
    n_mask = offs_n < N
    w, s = GU + e * stride_we, GS + e * stride_se
    g = _row_product(x, w, s, offs_n, n_mask, K, stride_wk, stride_sn, GROUP, BN)
    u = _row_product(x, w + N, s + N * stride_sn, offs_n, n_mask, K, stride_wk, stride_sn, GROUP, BN)
    if not INTERPRETED:                     # rounded to BF16 like the Hugging Face model
        g = g.to(tl.bfloat16).to(tl.float32)
        u = u.to(tl.bfloat16).to(tl.float32)
    tl.store(H + r.to(tl.int64) * stride_hm + offs_n, (g / (1.0 + tl.exp(-g)) * u).to(H.dtype.element_ty), mask=n_mask)


@triton.jit
def _decode_down_kernel(H, DN, DS, WT, IDX, Y, K, N, TOPK, stride_hm, stride_we, stride_wk, stride_se, stride_sn,
                        stride_ym, GROUP: tl.constexpr, BN: tl.constexpr, INTERPRETED: tl.constexpr):
    """y[t] = sum over the TOPK experts j of token t of weight[t, j] * (h[t, j] @ down[e_j].T)."""
    pid_n = tl.program_id(0)
    t = tl.program_id(1).to(tl.int64)
    offs_n = pid_n * BN + tl.arange(0, BN)
    n_mask = offs_n < N
    acc = tl.zeros((BN,), dtype=tl.float32)
    for j in range(TOPK):
        r = t * TOPK + j
        e = tl.load(IDX + r).to(tl.int64)
        y = _row_product(H + r * stride_hm, DN + e * stride_we, DS + e * stride_se, offs_n, n_mask, K,
                         stride_wk, stride_sn, GROUP, BN)
        if not INTERPRETED:
            y = y.to(tl.bfloat16).to(tl.float32)
        acc += y * tl.load(WT + r).to(tl.float32)
    tl.store(Y + t * stride_ym + offs_n, acc.to(Y.dtype.element_ty), mask=n_mask)


DECODE_PAIRS = 16           # up to this many (token, expert) pairs, each pair is multiplied on its own


def _blocks(chosen, experts, bm):
    """Pairs sorted by expert in blocks of `bm`: pair ids (empty places hold the number of pairs) and the expert of
    every block (-1 for unused blocks). Needs no synchronization with the host."""
    flat = chosen.flatten().long()
    pairs, device = flat.numel(), flat.device
    order = torch.argsort(flat, stable=True)
    counts = torch.zeros(experts, dtype=torch.long, device=device).index_add_(0, flat, torch.ones_like(flat))
    padded = (counts + bm - 1) // bm * bm
    ends = padded.cumsum(0)
    sorted_experts = flat[order]
    place = (ends - padded)[sorted_experts] + torch.arange(pairs, device=device) - (counts.cumsum(0) - counts)[sorted_experts]
    blocks = (pairs + experts * (bm - 1)) // bm + 1
    ids = torch.full((blocks * bm,), pairs, dtype=torch.int32, device=device)
    ids[place] = order.to(torch.int32)
    owner = torch.searchsorted(ends, torch.arange(blocks, device=device) * bm, right=True)
    return ids, torch.where(owner < experts, owner, -1).to(torch.int32)


def _grouped(x, packed, scale, rows, ids, owner, pairs, topk, bm):
    interpreted = _interpreted(x)
    y = torch.empty(pairs, rows, device=x.device, dtype=torch.float32 if interpreted else torch.bfloat16)
    bn = 64 if bm <= 16 else 128
    _moe_kernel[(triton.cdiv(rows, bn), owner.numel())](
        x, packed, scale, y, ids, owner, rows, x.shape[1], pairs, topk, x.stride(0), packed.stride(0), packed.stride(1),
        scale.stride(0), scale.stride(1), y.stride(0), GROUP=GROUP, F32DOT=interpreted, BM=bm, BN=bn, BK=64, num_warps=4)
    return y.to(torch.bfloat16)


def _decode(x, chosen, weights, gu, gu_scale, dn, dn_scale, bn=32):
    tokens, topk = chosen.shape
    inner, hidden = dn_scale.shape[2] * GROUP, x.shape[1]
    index, weights = chosen.reshape(-1).contiguous(), weights.reshape(-1).contiguous()
    interpreted = _interpreted(x)
    dtype = torch.float32 if interpreted else torch.bfloat16
    h = torch.empty(tokens * topk, inner, device=x.device, dtype=dtype)
    _decode_up_kernel[(triton.cdiv(inner, bn), tokens * topk)](
        x, gu, gu_scale, h, index, hidden, inner, topk, x.stride(0), gu.stride(0), gu.stride(1), gu_scale.stride(0),
        gu_scale.stride(1), h.stride(0), GROUP=GROUP, BN=bn, INTERPRETED=interpreted, num_warps=4)
    y = torch.empty(tokens, hidden, device=x.device, dtype=dtype)
    _decode_down_kernel[(triton.cdiv(hidden, bn), tokens)](
        h, dn, dn_scale, weights, index, y, inner, hidden, topk, h.stride(0), dn.stride(0), dn.stride(1),
        dn_scale.stride(0), dn_scale.stride(1), y.stride(0), GROUP=GROUP, BN=bn, INTERPRETED=interpreted, num_warps=4)
    return y.to(torch.bfloat16)


_SCRATCH = {}


class PackedExperts(nn.Module):
    """Replaces the experts of a Qwen3-MoE layer. Takes the same arguments as the Hugging Face module.

    With `exact`, the experts that receive tokens are unpacked into a BF16 buffer that all layers share, and the
    original module runs on it.
    """

    def __init__(self, original, gu, gu_scale, dn, dn_scale, exact=False):
        super().__init__()
        del original.gate_up_proj, original.down_proj
        self.original = [original]                          # a list keeps it out of the module tree
        self.act_fn, self.exact = original.act_fn, exact
        for name, t in dict(gu=gu, gu_scale=gu_scale, dn=dn, dn_scale=dn_scale).items():
            self.register_buffer(name, t, persistent=False)

    def _unpacked(self, packed, scale, hit, name):
        experts, rows, columns = scale.shape[0], scale.shape[1], scale.shape[2] * GROUP
        key = (scale.device, name, experts, rows, columns)
        if key not in _SCRATCH:
            _SCRATCH[key] = torch.empty(experts, rows, columns, device=scale.device, dtype=torch.bfloat16)
        return dequant(packed, scale, rows, columns, counts=hit, out=_SCRATCH[key])

    @torch.no_grad()
    def forward(self, hidden_states, chosen, weights):
        if self.exact:
            original = self.original[0]
            hit = torch.zeros(self.gu.shape[0], dtype=torch.int32, device=chosen.device).index_fill_(0, chosen.flatten(), 1)
            original.gate_up_proj = self._unpacked(self.gu, self.gu_scale, hit, 'gu')
            original.down_proj = self._unpacked(self.dn, self.dn_scale, hit, 'dn')
            return original(hidden_states, chosen, weights)
        tokens, topk = chosen.shape
        x = hidden_states.to(torch.bfloat16).contiguous()
        if tokens * topk <= DECODE_PAIRS and type(self.act_fn).__name__ in ('SiLUActivation', 'SiLU'):
            return _decode(x, chosen, weights, self.gu, self.gu_scale, self.dn, self.dn_scale).to(hidden_states.dtype)
        experts, average = self.gu.shape[0], tokens * topk / self.gu.shape[0]
        bm = 16 if average <= 16 else 32 if average <= 32 else 64
        ids, owner = _blocks(chosen, experts, bm)
        gate, up = _grouped(x, self.gu, self.gu_scale, self.gu_scale.shape[1], ids, owner, tokens * topk, topk, bm) \
            .chunk(2, dim=-1)
        h = (self.act_fn(gate) * up).contiguous()
        y = _grouped(h, self.dn, self.dn_scale, self.dn_scale.shape[1], ids, owner, tokens * topk, 1, bm)
        y = y * weights.reshape(-1, 1).to(y.dtype)
        return y.view(tokens, topk, -1).sum(1).to(hidden_states.dtype)


# ---- model -----------------------------------------------------------------------------------------------------------

class PackedLinear(nn.Module):

    def __init__(self, packed, scale, exact=False):
        super().__init__()
        self.out_features, self.in_features = scale.shape[0], scale.shape[1] * GROUP
        self.exact = exact
        self.register_buffer('packed', packed, persistent=False)
        self.register_buffer('scale', scale, persistent=False)

    def forward(self, x):
        if self.exact:
            return nn.functional.linear(x, dequant(self.packed, self.scale, self.out_features, self.in_features))
        return linear(x, self.packed, self.scale, self.out_features)

    def extra_repr(self):
        return f'in_features={self.in_features}, out_features={self.out_features}'


class _Shared(nn.Module):
    """Layers that read the same input (q, k, v or gate, up), joined into one product. Each `_Part` takes its columns.
    The model calls the parts one after the other with the same tensor, so the first call computes all of them."""

    def __init__(self, layer, parts):
        super().__init__()
        self.layer, self.parts = layer, parts
        self.x = self.y = None
        self.left = 0

    def part(self, x):
        if self.x is not x or self.left == 0:
            self.x, self.y, self.left = x, self.layer(x), self.parts
        y, self.left = self.y, self.left - 1
        if self.left == 0:
            self.x = self.y = None
        return y


class _Part(nn.Module):

    def __init__(self, shared, start, end):
        super().__init__()
        self.shared = [shared]                              # a list keeps it out of the module tree
        self.start, self.end = start, end

    def forward(self, x):
        return self.shared[0].part(x)[..., self.start:self.end].contiguous()


JOIN = (('self_attn', ('q_proj', 'k_proj', 'v_proj')), ('mlp', ('gate_proj', 'up_proj')))


def _join(model):
    for module in list(model.modules()):
        for child, names in JOIN:
            owner = getattr(module, child, None)
            layers = [getattr(owner, name, None) for name in names]
            if owner is None or not all(isinstance(m, PackedLinear) for m in layers):
                continue
            joined = PackedLinear(torch.cat([m.packed for m in layers], 1), torch.cat([m.scale for m in layers]))
            shared = _Shared(joined, len(names))
            owner.add_module('joined_' + '_'.join(name.split('_')[0] for name in names), shared)
            start = 0
            for name, m in zip(names, layers):
                setattr(owner, name, _Part(shared, start, start + m.out_features))
                start += m.out_features


EXPERT = re.compile(r'(.*\.experts)\.(\d+)\.(gate|up|down)_proj$')


@torch.no_grad()
def load(path, device='cuda', exact=False):
    """Builds a Hugging Face model from a packed checkpoint (see checkpoint.py) that multiplies straight from the
    codes. Everything else is loaded in BF16. See the top of this file for `exact`."""
    path, device = local(path), torch.device(device)
    reader, config = Reader(path), AutoConfig.from_pretrained(path)
    with torch.device('meta'):
        model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16)

    def layer(name):
        scale = reader.get(f'{name}.scale').to(device, torch.bfloat16).contiguous()
        rows, columns = scale.shape[0], scale.shape[1] * GROUP
        return repack(reader.get(f'{name}.code').to(device), rows, columns), scale

    experts, state = set(), {}
    for key in reader.files:
        if key.endswith('.code'):
            name = key.removesuffix('.code')
            if hit := EXPERT.match(name):
                experts.add(hit[1])
                continue
            parent, _, child = name.rpartition('.')
            setattr(model.get_submodule(parent), child, PackedLinear(*layer(name), exact))
        elif not key.endswith('.scale'):
            state[key] = reader.get(key).to(device, torch.bfloat16)
    for prefix in sorted(experts):
        old = model.get_submodule(prefix)
        parts = [[layer(f'{prefix}.{e}.{p}_proj') for p in ('gate', 'up', 'down')] for e in range(old.num_experts)]
        gu = torch.stack([torch.cat([g[0], u[0]], 1) for g, u, _ in parts])
        gu_scale = torch.stack([torch.cat([g[1], u[1]]) for g, u, _ in parts])
        dn, dn_scale = torch.stack([d[0] for *_, d in parts]), torch.stack([d[1] for *_, d in parts])
        parent, _, child = prefix.rpartition('.')
        setattr(model.get_submodule(parent), child, PackedExperts(old, gu, gu_scale, dn, dn_scale, exact))
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    if unexpected or [k for k in missing if not (config.tie_word_embeddings and k == 'lm_head.weight')]:
        raise ValueError(f'the checkpoint does not match the model: missing {missing[:5]}, unexpected {unexpected[:5]}')
    model.tie_weights()
    for name, module in list(model.named_modules()):         # buffers that are not saved
        if not any(b.is_meta for b in module.buffers(recurse=False)):
            continue
        if hasattr(module, 'scalar_embed_scale'):           # Gemma scales its embeddings
            module.embed_scale = torch.tensor(module.scalar_embed_scale, device=device)
        else:                                               # rotary frequencies
            parent, _, child = name.rpartition('.')
            with torch.device(device):
                setattr(model.get_submodule(parent) if parent else model, child, type(module)(config=config))
    if not exact:                                           # joining changes the shapes of the products
        _join(model)
    if (path / 'generation_config.json').is_file():
        model.generation_config = GenerationConfig.from_pretrained(path)
    model.config.use_cache = True
    return model.eval()
