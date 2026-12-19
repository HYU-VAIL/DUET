import torch

from duet import kernels
from duet.layer import CodeConfig, Pending, StepState, TernaryLinear, Tokens, pack, unpack

O, I = 70, 256


def make(experts=1, **kw):
    torch.manual_seed(0)
    layer = TernaryLinear(I, O, CodeConfig(**kw), StepState(), range(1, experts + 1))
    for j in range(experts):
        code = torch.randint(0, 2, (O, I)) * 2 - 1 if kw.get('binary') else torch.randint(-1, 2, (O, I))
        layer.codes[j] = pack(code)
        layer.scales[j].data.uniform_(0.01, 0.05)
    return layer


def codes_of(layer, j=0):
    return unpack(layer.codes[j], O, I).float()


def weight_of(layer, j=0):
    return codes_of(layer, j) * layer.scales[j].detach().repeat_interleave(128, 1)


def test_pack_round_trip():
    code = torch.randint(-1, 2, (7, 13))
    assert torch.equal(unpack(pack(code), 7, 13), code.to(torch.int8))


def test_topk():
    """The kernel selects the same scores as torch.topk, also with equal scores, empty rows and NaN."""
    for seed, change in enumerate((lambda s: s, lambda s: (3 * s).clamp(max=1), lambda s: s * (s > 0.95),
                                   lambda s: (8 * s).floor() / 8, lambda s: s.masked_fill(s > 0.9, float('nan')))):
        torch.manual_seed(seed)
        score = change(torch.rand(2, 6, 384))
        score[0, 0] = 0
        budget = score.nansum(2).floor()
        budget[1, :3] += 1
        a, b = kernels.topk(score, budget, sort=False), kernels.topk(score, budget, sort=True)
        score = torch.nan_to_num(score)
        assert torch.equal(a.sum(2), b.sum(2))
        assert torch.equal((a * score).sort(2).values, (b * score).sort(2).values)
        assert not a[score == 0].any() and not b[score == 0].any()


def test_packed_compile_matches_the_eager_layer():
    """The compiled packed layer gives the output, gradients, signal and update of the packed forward pass."""
    for binary in (False, True):
        out = []
        for compiled in (False, True):
            config = dict(binary=binary, compress=False, accumulation='buffer', clip='global')
            torch.manual_seed(0)
            layer = TernaryLinear(I, O, CodeConfig(**config), StepState(), [1])
            layer.init_random()
            names = [name for name, _ in layer.named_parameters()], list(layer.state_dict())
            if compiled:
                layer.enable_packed_compile()
                layer.compile(fullgraph=True)
            for step in range(3):
                for micro in range(2):
                    x = torch.randn(5, I, generator=torch.Generator().manual_seed(10 * step + micro)).bfloat16().requires_grad_()
                    y = layer(x)
                    y.backward(torch.randn(5, O, generator=torch.Generator().manual_seed(99)).bfloat16())
                    Pending.finish()
                result = [y.detach(), x.grad, layer.grad, layer.scales[0].grad]
                result = [t.clone() for t in result]
                layer.scales[0].grad = None
                layer.settle()
                layer.update(1e-3)
            assert names == ([name for name, _ in layer.named_parameters()], list(layer.state_dict()))
            u = layer._adam(0)
            assert all(t.dtype == torch.float32 for t in (layer.m, layer.v, u, result[2]))
            out.append(result + [layer.m, layer.v, u, layer.codes])
        for a, b in zip(*out):
            assert torch.allclose(a.float(), b.float(), rtol=1e-4, atol=1e-5)


def test_compiled_weight_gradient_is_fp32():
    """No decoded weight survives forward, even when the input needs a gradient."""
    layer = make(compress=False, accumulation='buffer', clip='global')
    layer.enable_packed_compile()
    layer.compile(fullgraph=True)
    for train_input in (True, False):
        x = torch.randn(5, I).requires_grad_(train_input)
        dy = torch.randn(5, O).bfloat16()
        saved = []
        with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t) or t, lambda t: t):
            with torch.autocast('cpu', torch.bfloat16):
                y = layer(x)
        assert any(t.data_ptr() == layer.codes.data_ptr() for t in saved)
        assert not any(t.numel() == O * I and t.is_floating_point() for t in saved)
        assert not any(t.numel() == O * I and t.dtype == torch.bfloat16 for t in layer.buffers())
        y.backward(dy)
        Pending.finish()
        grad = dy.float().T @ x.detach().bfloat16().float()
        assert layer.grad.dtype == torch.float32
        torch.testing.assert_close(layer.grad[0], -grad * layer.scales[0].detach().repeat_interleave(128, 1))
        layer.grad = None


def test_forward_and_gradients():
    layer = make()
    w = weight_of(layer).requires_grad_()
    x = torch.randn(5, I, requires_grad=True)
    x2 = x.detach().clone().requires_grad_()
    t = torch.randn(5, O)
    (layer(x) * t).sum().backward()
    h = Pending.job[2].clone()                              # the signal, before it is folded into the moments
    Pending.finish()
    (x2 @ w.T * t).sum().backward()
    s = layer.scales[0].detach().repeat_interleave(128, 1)
    assert torch.allclose(x.grad, x2.grad, atol=1e-6)
    assert torch.allclose(h, -s * w.grad, atol=1e-6)
    expected = (w.grad * codes_of(layer)).view(O, -1, 128).sum(2)
    assert torch.allclose(layer.scales[0].grad, expected, atol=1e-4)
    assert torch.allclose(layer.norm_sq, h.square().sum())


def test_probe_measures_norms_without_moments():
    layer = make()
    w = weight_of(layer).requires_grad_()
    x, t = torch.randn(5, I), torch.randn(5, O)
    layer.state.probing = True
    (layer(x) * t).sum().backward()
    Pending.finish()
    layer.state.probing = False
    (x @ w.T * t).sum().backward()
    s = layer.scales[0].detach()
    groups = w.grad.view(O, -1, 128).norm(dim=2)
    assert torch.allclose(layer.norm_sq, (groups.square() * s.square()).sum())
    expected = (w.grad * codes_of(layer)).view(O, -1, 128).sum(2)
    assert torch.allclose(layer.probe_scale_sq, expected.square().sum(), rtol=1e-5)
    assert layer.scales[0].grad is None and not layer.m.any()


def test_experts_match_separate_layers():
    layer = make(experts=3)
    x = torch.randn(9, I, requires_grad=True)
    tokens = Tokens([0, 2], [4, 5])
    out = layer(x, tokens)
    expected = torch.cat([x[:4] @ weight_of(layer, 0).T, x[4:] @ weight_of(layer, 2).T])
    assert torch.allclose(out, expected, atol=1e-5)
    before = layer.codes.clone()
    out.square().sum().backward()
    Pending.finish()
    layer.update(1e-2)
    assert layer.steps == [1, 0, 1]
    assert torch.equal(before[1], layer.codes[1]) and not torch.equal(before[0], layer.codes[0])
    assert layer.scales[1].grad is None


def test_first_moment_is_unbiased():
    h = torch.randn(1, 64, I) * 1e-3
    m, e = torch.zeros(1, 64, I, dtype=torch.int8), torch.zeros(1, 64, I // 32, dtype=torch.uint8)
    index, total = torch.tensor([0]), torch.zeros(1, 64, I)
    for seed in range(64):
        m.zero_()
        kernels.update_first_moment_(h, m, e, index, torch.tensor([seed]), torch.tensor([0.9]), 0.1)
        total += m * torch.exp2(e.float() - 127).repeat_interleave(32, 2)
    step = torch.exp2(e.float() - 127).repeat_interleave(32, 2)
    error = total / 64 - 0.1 * h
    assert (error.abs() < 0.35 * step).all()
    assert abs((error / step).mean()) < 0.01


def test_direction_matches_adam_with_rank_one_v():
    layer = make()
    x = torch.randn(40, I)
    (layer(x) ** 2).sum().backward()
    Pending.finish()
    index, one = torch.tensor([0]), torch.tensor([1.0])
    u = kernels.direction(layer.m, layer.m_exp, index, layer.v_row, layer.v_col, one / 1e-3, one * 1e-4, 1e-8)[0]
    m = layer.m[0] * torch.exp2(layer.m_exp[0].float() - 127).repeat_interleave(32, 1) / 1e-3
    v = layer.v_row[0, :, None] * layer.v_col[0] / layer.v_row.sum() / 1e-4
    assert torch.allclose(u, m / (v.sqrt() + 1e-8), rtol=1e-3, atol=1e-5)


def flip_rate(binary):
    layer = make(binary=binary)
    before, u = codes_of(layer), torch.randn(1, O, I)
    layer.m.fill_(1)
    lr = 2e-3
    layer.flip(u, lr, [0])
    after = codes_of(layer)
    moved = before != after
    reach = (before + u[0].sign()).abs() <= 1 if not binary else before != u[0].sign()
    assert not (moved & ~reach).any()
    assert torch.equal((after - before)[moved], (u[0].sign() * (2 if binary else 1))[moved])
    assert torch.equal(layer.m[0] == 0, moved)
    s = layer.scales[0].detach().repeat_interleave(128, 1)
    demand = ((lr / s * u[0].abs() / (2 if binary else 1)).clamp(max=1) * reach).sum(1)
    budget = moved.sum(1)
    assert ((budget - demand).abs() < 1.001).all()


def test_flip_budget():
    flip_rate(False)


def test_flip_budget_binary():
    flip_rate(True)


def test_accumulation_modes():
    """Two micro-batches: the second moment is (h1 + h2)^2 with a buffer and h1^2 + h2^2 without."""
    x = torch.randn(2, 20, I)
    sums = {}
    for mode in ('buffer', 'replica'):
        layer = make(accumulation=mode)
        layer.state.micros = 2
        signals = []
        for layer.state.micro in range(2):
            (layer(x[layer.state.micro]) ** 2).sum().backward()
            signals.append(Pending.job[2].clone())
            Pending.finish()
        if mode == 'buffer':
            layer.settle()
        sums[mode] = layer.v_row[0] / (1 - layer.config.beta2)
        m = layer.m[0] * torch.exp2(layer.m_exp[0].float() - 127).repeat_interleave(32, 1) / (1 - layer.config.beta1)
        total = (signals[0] + signals[1])[0]
        assert (m - total).norm() < 0.02 * total.norm()
    assert torch.allclose(sums['buffer'], total.square().sum(1), rtol=1e-3)
    assert torch.allclose(sums['replica'], (signals[0] ** 2 + signals[1] ** 2)[0].sum(1), rtol=1e-3)


def test_accumulation_clips_by_estimate():
    """Without a buffer, micro-batch a clips by sqrt(A) |h_a|, and the average moves once by sqrt(sum c_a^2 |h_a|^2)."""
    x = torch.randn(2, 20, I)
    layer = make(accumulation='replica', clip='layer', clip_steps=0)
    layer.state.micros, average = 2, 1e-4
    layer.norm_avg.fill_(average)
    signals = []
    for layer.state.micro in range(2):
        (layer(x[layer.state.micro]) ** 2).sum().backward()
        signals.append(Pending.job[2].clone())
        Pending.finish()
    norms = torch.stack([s.norm() for s in signals])
    coefs = (layer.config.clip_factor * average / (2 ** 0.5 * norms)).clamp(max=1)
    assert coefs.max() < 1                                  # the clip is active
    m = layer.m[0] * torch.exp2(layer.m_exp[0].float() - 127).repeat_interleave(32, 1) / (1 - layer.config.beta1)
    total = (coefs[0] * signals[0] + coefs[1] * signals[1])[0]
    assert (m - total).norm() < 0.02 * total.norm()
    layer.close_window()
    beta = layer.config.clip_beta
    expected = beta * average + (1 - beta) * (coefs * norms).square().sum().sqrt()
    assert torch.allclose(layer.norm_avg, expected, rtol=1e-4) and layer.clipped_sq == 0

    layer = make(accumulation='replica', clip='layer', clip_steps=0)  # one micro-batch: the ordinary rule
    layer.norm_avg.fill_(average)
    (layer(x[0]) ** 2).sum().backward()
    norm = Pending.job[2].norm()
    Pending.finish()
    coef = min(1.0, layer.config.clip_factor * average / norm.item())
    assert torch.allclose(layer.norm_avg, beta * average + (1 - beta) * coef * norm, rtol=1e-4)
    layer.close_window()
    assert torch.allclose(layer.norm_avg, beta * average + (1 - beta) * coef * norm, rtol=1e-4)


def test_fp32_moments_match_adam():
    layer = make(compress=False, accumulation='buffer', clip='global')
    h = torch.zeros(1, O, I, requires_grad=True)
    adam = torch.optim.Adam([h], lr=1.0, betas=(0.999, 0.9999))
    for _ in range(3):
        (layer(torch.randn(8, I)) ** 2).sum().backward()
        Pending.finish()
        h.grad, before = -layer.grad, h.detach().clone()
        layer.settle()
        adam.step()
        layer.decay = [tuple(d * beta for d, beta in zip(layer.decay[0], layer._betas()))]
        assert torch.allclose(layer._adam(0), (h.detach() - before)[0], atol=1e-4)
