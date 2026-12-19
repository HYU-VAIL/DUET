"""Linear layers whose weights are ternary codes times one scale per 128 inputs, trained without master weights.

    W = scale * code,   code in {-1, 0, +1}  (or {-1, +1})

The scales are ordinary parameters. The codes are updated by flips: every row gets a budget of flips from the step its
optimizer direction asks for, and the codes with the largest scores move one level.
"""
import itertools
import math
import weakref
from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from . import kernels
from .kernels import GROUP, MX


@dataclass
class CodeConfig:
    beta1: float = 0.999
    beta2: float = 0.9999
    eps: float = 1e-8
    binary: bool = False
    compress: bool = True           # 8-bit first moment and row/column sums of the second moment instead of FP32 moments
    accumulation: str = 'adama'     # buffer | replica | adama, see TernaryLinear
    clip: str = 'layer'             # layer (AdaGC) | global
    clip_steps: int = 10            # steps that use the global norm before the per-layer clip takes over
    clip_factor: float = 1.02       # per-layer clip: this many times the running average of the layer's clipped norm
    clip_beta: float = 0.99
    follow_lr: bool = False         # shrink 1 - beta with the learning rate after warmup
    follow_floor: float = 0.1
    seed: int = 0

    def __post_init__(self):
        if self.accumulation not in ('buffer', 'replica', 'adama'):
            raise ValueError(f'unknown accumulation: {self.accumulation}')
        if self.accumulation != 'buffer' and not (self.compress and self.clip == 'layer'):
            raise ValueError('FP32 moments and the global clip need accumulation: buffer')


class StepState:
    """What every layer needs to know about the current step. Shared by all layers of a model."""
    step = 1                        # 1-based
    micro = 0                       # micro-batch within the step
    micros = 1                      # micro-batches per step
    probing = False                 # measure gradient norms only
    global_coef = 1.0               # clip coefficient from the global norm
    keep_probe_grad = False          # only rank 0 needs the raw gradients for the MoE norm
    probe_square = None             # squared global norm from the norm-measuring pass
    max_norm = 1.0                  # threshold of the global clip
    rate = 1.0                      # scales 1 - beta (follow_lr)


@dataclass
class Tokens:
    """Which experts received which rows of the flattened input. Dense layers use None instead."""
    experts: list[int]
    counts: list[int]

    def slices(self):
        start = 0
        for count in self.counts:
            yield slice(start, start + count)
            start += count


def active(tokens):
    return [0] if tokens is None else tokens.experts


def to_device(values, dtype, device):
    """A short list as a tensor on `device`. Copies from pinned memory, so the host does not wait for the GPU."""
    pinned = torch.device(device).type == 'cuda'
    return torch.tensor(values, dtype=dtype, pin_memory=pinned).to(device, non_blocking=pinned)


# ---- matrix products -------------------------------------------------------------------------------------------------

def amp(x):
    device = x.device.type
    return x.to(torch.get_autocast_dtype(device)) if torch.is_autocast_enabled(device) else x


def _matmul(x, weight, tokens):
    """x @ weight[j], where each expert j multiplies its own rows of x."""
    if tokens is None:
        return x @ weight[0]
    if not tokens.counts:
        return x.new_zeros(0, weight.shape[2])
    if x.is_cuda:
        ends = to_device(list(itertools.accumulate(tokens.counts)), torch.int32, x.device)
        return torch._grouped_mm(x, weight, offs=ends)
    return torch.cat([x[rows] @ w for rows, w in zip(tokens.slices(), weight)])


def _weight_gradient(x, dy, out):
    with torch.autocast(x.device.type, enabled=False):
        if x.is_cuda and x.dtype == torch.bfloat16:
            torch.mm(dy.T, x, out_dtype=torch.float32, out=out)
        else:
            torch.mm(dy.float().T, x.float(), out=out)


def _packed_forward(x, codes, scale, index, tokens=None):
    weight = kernels.unpack(codes, scale, index, x.shape[-1], x.dtype)
    return _matmul(x, weight.transpose(1, 2), tokens)


def _packed_backward(layer, dy, x, codes, scale, index, tokens, need_dx):
    dx = None
    if need_dx:
        dx = _matmul(dy, kernels.unpack(codes, scale, index, x.shape[-1], dy.dtype), tokens)
    layer.absorb(x.reshape(-1, x.shape[-1]).to(dy.dtype), dy.reshape(-1, dy.shape[-1]), codes, scale, index, tokens)
    return dx


# Like low-bit-training-v2, hide the two decodes from AOTAutograd so it cannot retain
# a dense weight across forward and backward. The ops call the same code as eager.
_compiled_layers = weakref.WeakValueDictionary()


@torch.library.custom_op('duet::packed_linear', mutates_args=())
def _linear_op(x: torch.Tensor, codes: torch.Tensor, scale: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    return _packed_forward(x, codes, scale, index)


@_linear_op.register_fake
def _(x, codes, scale, index):
    return x.new_empty((*x.shape[:-1], scale.shape[1]))


@torch.library.custom_op('duet::packed_backward', mutates_args=())
def _backward_op(dy: torch.Tensor, x: torch.Tensor, codes: torch.Tensor, scale: torch.Tensor,
                 index: torch.Tensor, key: int) -> tuple[torch.Tensor, torch.Tensor]:
    layer = _compiled_layers[key]
    with torch.autocast(x.device.type, enabled=False):
        dx = _packed_backward(layer, dy, x, codes, scale, index, None, True)
    return dx, layer.anchor.new_zeros(())


@_backward_op.register_fake
def _(dy, x, codes, scale, index, key):
    return x.new_empty(x.shape), scale.new_empty(())


# absorb accumulates the signal even when frozen embeddings have no input gradient.
torch.fx.node.has_side_effect(torch.ops.duet.packed_backward.default)


class _TernaryMatmul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, anchor, codes, scale, index, layer, tokens):
        ctx.save_for_backward(x, codes, scale, index)
        ctx.layer, ctx.tokens = layer, tokens
        if isinstance(layer, int):
            return _linear_op(x, codes, scale, index)
        return _packed_forward(x, codes, scale, index, tokens)

    @staticmethod
    def backward(ctx, dy):
        if isinstance(ctx.layer, int):
            dx, anchor_grad = _backward_op(dy, *ctx.saved_tensors, ctx.layer)
        else:
            dx = _packed_backward(ctx.layer, dy, *ctx.saved_tensors, ctx.tokens, ctx.needs_input_grad[0])
            anchor_grad = None
        return dx, anchor_grad, None, None, None, None, None


# ---- shared gradient buffer -------------------------------------------------------------------------------------------

class Pending:
    """The weight gradient of the last layer, which travels to its owner while the backward pass goes on."""
    buffer = None                                           # one per process
    job = None

    @classmethod
    def take(cls, shape, device):
        cls.finish()
        size = math.prod(shape)
        if cls.buffer is None or cls.buffer.numel() < size or cls.buffer.device != device:
            cls.buffer = None
            cls.buffer = torch.empty(size, device=device)
        return cls.buffer[:size].view(shape)

    @classmethod
    def finish(cls):
        """Call after every backward pass."""
        job, cls.job = cls.job, None
        if job is not None:
            layer, works, *rest = job
            for work in works:
                work.wait()
            if layer.mine:
                layer.receive(*rest)
            elif layer.config.accumulation == 'buffer' and layer.sums_once:
                layer.hold_gradient(rest[0], rest[-1])


# ---- layer -----------------------------------------------------------------------------------------------------------

def _squares(h):
    """Row sums and column sums of the squared signal."""
    return [torch.linalg.vector_norm(h, dim=dim).square() for dim in (2, 1)]


class TernaryLinear(nn.Module):
    """A stack of ternary matrices: one for a dense layer, one per local expert for an MoE projection.

    The optimizer works on the signal h = -scale * gradient. With P GPUs and A micro-batches, the first moment receives
    the sum of all h[p, a]. `accumulation` says what the second moment receives:

        buffer    (sum over p and a of h)^2     exact; stores the weight gradient until the step
        replica   sum over a of (sum over p of h)^2     exact when A = 1
        adama     sum over p and a of h^2       (AdamA, the default)

    `replica` and `adama` fold each signal into the moments during the backward pass and store no gradient.

    On several GPUs, a dense layer has an `owner`, the only GPU that keeps its moments and updates it. The signal is
    summed onto the owner, or onto every GPU if `reduce_to_owner` is False. If the layer also has a `stream`, the other
    GPUs do not even store the weight. Without an owner, every GPU does the same update.
    """

    def __init__(self, in_features, out_features, config: CodeConfig, state: StepState, layer_ids=(0,),
                 owner=None, stream=None, group=None, device=None, reduce_to_owner=True, is_expert=False):
        super().__init__()
        if in_features % GROUP:
            raise ValueError(f'in_features must be a multiple of {GROUP}, got {in_features}')
        self.in_features, self.out_features = in_features, out_features
        self.config, self.state = config, state
        self._compile_key = None
        self.layer_ids = list(layer_ids)                    # one per matrix, seeds its random draws
        self.owner, self.stream = owner, stream
        self.reduce_to_owner = reduce_to_owner              # False: every GPU receives the summed signal (ZeRO-1)
        self.group = group                                  # process group that shares the experts of an MoE layer
        self.is_expert = is_expert or group is not None
        self.size = in_features * out_features
        self.experts = len(self.layer_ids)
        self.steps = [0] * self.experts                     # updates each matrix has received
        self.decay = [(1.0, 1.0)] * self.experts            # products of the betas so far, for the bias correction
        self.grad = None
        self.local_scale_grad = None                        # scale gradient of this GPU, with sums_once
        self.probe_scale_sq = None                          # |scale gradient|^2 from the norm-measuring pass
        self.probe_scale_grad = None                        # the scale gradient itself, summed over the GPUs
        self.generator = None                               # draws of the row budgets, reseeded per matrix
        self.touched = set()                                # matrices that received a signal in this step

        o, i, kw = out_features, in_features, dict(device=device)
        held = self.experts if self.mine or stream is None else 0
        self.register_buffer('codes', torch.zeros(held, (self.size + 4) // 5, dtype=torch.uint8, **kw))
        self.scales = nn.ParameterList(nn.Parameter(torch.ones(o, i // GROUP, **kw)) for _ in range(held))
        e = self.experts if self.mine else 0
        if config.compress:
            self.register_buffer('m', torch.zeros(e, o, i, dtype=torch.int8, **kw))
            self.register_buffer('m_exp', torch.zeros(e, o, i // MX, dtype=torch.uint8, **kw))
            self.register_buffer('v_row', torch.zeros(e, o, **kw))
            self.register_buffer('v_col', torch.zeros(e, i, **kw))
        else:
            self.register_buffer('m', torch.zeros(e, o, i, **kw))
            self.register_buffer('v', torch.zeros(e, o, i, **kw))
        self.register_buffer('norm_avg', torch.zeros((), **kw))
        self.register_buffer('norm_sq', torch.zeros((), **kw), persistent=False)
        self.register_buffer('probe_norm_sq', torch.zeros((), **kw), persistent=False)   # |H|^2 of the measuring pass
        self.register_buffer('clipped_sq', torch.zeros((), **kw), persistent=False)      # sum over a of c_a^2 |h_a|^2
        self.register_buffer('anchor', torch.zeros((), **kw), persistent=False)
        self.register_buffer('first', torch.zeros(1, dtype=torch.int64, **kw), persistent=False)
        if self.grouped:
            # |scale * G|^2 of each expert before the clip, from this step and from the norm-measuring pass
            self.register_buffer('code_q', torch.zeros(e, **kw), persistent=False)
            self.register_buffer('probe_q', torch.zeros(e, **kw), persistent=False)

    def extra_repr(self):
        return f'in_features={self.in_features}, out_features={self.out_features}, matrices={self.experts}'

    def get_extra_state(self):
        return {'steps': self.steps, 'decay': self.decay}

    def set_extra_state(self, state):
        self.steps, self.decay = state['steps'], state['decay']

    @property
    def mine(self):
        return self.owner is None or self.owner == dist.get_rank()

    @property
    def grouped(self):
        """The experts of an MoE projection, folded together straight from their weight gradients."""
        return self.is_expert and self.config.compress and self.config.accumulation != 'buffer'

    @property
    def replicated(self):
        """Every GPU holds and updates the same copy."""
        return self.owner is None and self.group is None

    @property
    def sums_once(self):
        """ZeRO-0 and 1. With `accumulation: buffer`, every GPU then stores the gradient of the layer until the step: it adds
        up its micro-batches, and the sum over the GPUs takes place once. With ZeRO-2 and 3, every micro-batch goes to the
        owner, and the other GPUs store no gradient."""
        return self.group is None and (self.owner is None or not self.reduce_to_owner)

    # ---- forward and backward ----

    def index(self, experts):
        if experts == [0]:
            return self.first                               # dense layers: always the same index
        return to_device(experts, torch.int64, self.anchor.device)

    def positive_scales(self, experts):
        if not experts:
            return torch.empty(0, self.out_features, self.in_features // GROUP, device=self.anchor.device)
        return torch.stack([self.scales[j].detach() for j in experts]).abs().clamp_min(1e-8)

    def weights(self, tokens):
        if self.stream is not None:
            return self.stream.fetch(self)
        return self.codes, self.positive_scales(active(tokens))

    def enable_packed_compile(self):
        """Register the dense layer for the backward op before Dynamo traces the model."""
        self._compile_key = id(self)
        _compiled_layers[self._compile_key] = self
        self.anchor.requires_grad_()

    def _reduce(self, *tensors):
        """Starts the sums over the GPUs, onto the owner with ZeRO-2 and 3."""
        if not dist.is_initialized():
            return []
        return [dist.reduce(t, dst=self.owner, async_op=True) if self.owner is not None and self.reduce_to_owner else
                dist.all_reduce(t, async_op=True) for t in tensors]

    def forward(self, x, tokens=None):
        codes, scale = self.weights(tokens)
        index = self.index(active(tokens))
        x = amp(x)
        # A scalar anchor keeps backward active for frozen inputs. Custom ops take
        # a layer key because their schema cannot carry a Python module.
        if self._compile_key is not None:
            anchor, layer = self.anchor, self._compile_key
        else:
            anchor, layer = self.anchor.detach().requires_grad_(True), self
        return _TernaryMatmul.apply(x, anchor, codes, scale, index, layer, tokens)

    def absorb(self, x, dy, codes, scale, index, tokens):
        """Computes the signal of this GPU and micro-batch and sends it to the GPUs that update the layer."""
        h = Pending.take((len(index), self.out_features, self.in_features), x.device)
        for j, rows in enumerate([slice(None)] if tokens is None else tokens.slices()):
            _weight_gradient(x[rows], dy[rows], h[j])
        if self.state.probing and self.group is None and not self.grouped:
            self._probe(h, codes, scale, index)
            return
        if self.grouped:
            self._absorb_experts(h, codes, scale, index, active(tokens))
            return
        scale_grad, works, squares = kernels.signal_(h, codes, scale, index), [], None
        if self.config.accumulation == 'buffer' and self.sums_once and self.state.micros > 1 and dist.is_initialized():
            if self.state.micro < self.state.micros - 1:
                if self.grad is None:
                    self.grad = torch.zeros_like(h)
                self.grad.add_(h)
                self.local_scale_grad = scale_grad if self.local_scale_grad is None else self.local_scale_grad + scale_grad
                return
            if self.local_scale_grad is not None:
                h.add_(self.grad)
                scale_grad += self.local_scale_grad
                self.grad, self.local_scale_grad = self.grad.zero_(), None
        if self.group is None and dist.is_initialized():
            if self.config.accumulation == 'adama':
                squares = _squares(h)
            works += self._reduce(h, scale_grad, *(squares or ()))
        Pending.job = (self, works, h, scale_grad, squares, active(tokens))
        if self.group is not None:
            Pending.finish()                                # the clip needs a collective in the same order everywhere

    @torch.no_grad()
    def _probe(self, g, codes, scale, index):
        """The norm-measuring pass of a dense layer. Every GPU gets the summed gradient G and the summed scale gradient
        and keeps only norms: q = sum over groups of |G_g|^2 * scale^2, and |scale gradient|^2."""
        scale_grad = kernels.signal_(g, codes, scale, index, overwrite=False)
        if dist.is_initialized():
            dist.all_reduce(g)
            dist.all_reduce(scale_grad)
        n = torch.linalg.vector_norm(g[0].view(self.out_features, -1, GROUP), dim=-1, dtype=torch.float32)
        s = scale[0].float()
        self.norm_sq.copy_(((n * n) * (s * s)).sum())
        self.probe_norm_sq.copy_(self.norm_sq)
        if self.state.keep_probe_grad:
            self.probe_scale_grad = scale_grad[0]
        self.probe_scale_sq = scale_grad[0].float().pow(2).sum()

    @torch.no_grad()
    def _absorb_experts(self, g, codes, scale, index, experts):
        """The experts of an MoE projection on this GPU, as in the paper's code. G already holds the share of this GPU
        (the loss is a mean over all GPUs), so nothing is summed over the GPUs except the norm of the clip.

        q = sum over groups of |G_g|^2 * scale^2 for each expert, before the clip. The clip coefficient c of the
        projection multiplies G before the moments see it; the scale gradient comes from c * G and is divided by c."""
        n = len(experts)
        q = None
        if n:
            norms = torch.linalg.vector_norm(g.view(n, self.out_features, -1, GROUP), dim=-1, dtype=torch.float32)
            q = (norms * norms * (scale * scale)).sum((1, 2))
        if self.state.probing:
            if n:
                self.probe_q.index_add_(0, index, q)
                self._add_scale_grads(kernels.expert_moments_(g, codes, self.m, self.m_exp, self.v_row, self.v_col,
                                                              scale, self._table(experts, []), 1.0, 1.0, False, True),
                                      experts)
            return
        coef = self._clip_experts(q, experts)
        if not n:
            return
        first = [j not in self.touched for j in experts]   # the moments decay once per step
        self.touched.update(experts)
        g.mul_(coef.view(n, 1, 1).to(g.dtype))
        self.code_q.index_add_(0, index, q)
        beta1, beta2 = self._betas()
        scale_grad = kernels.expert_moments_(g, codes, self.m, self.m_exp, self.v_row, self.v_col, scale,
                                             self._table(experts, first), beta1, beta2, True, True)
        self._add_scale_grads(scale_grad / coef.view(n, 1, 1), experts)

    def _table(self, experts, first):
        seeds = [(((self.config.seed * 1000003 + self.layer_ids[j]) * 2654435761 + self.steps[j] + 1) * 131
                  + self.state.micro) & 0xFFFFFFFF for j in experts]
        rows = [[j, int(f), s] for j, f, s in itertools.zip_longest(experts, first, seeds, fillvalue=False)]
        return to_device(rows, torch.int64, self.anchor.device)

    def _clip_experts(self, q, experts):
        """AdaGC over all experts of the projection, on all GPUs: every GPU adds the q of its experts, and the
        warmup requires a probe from this step and an active expert window within `clip_steps`."""
        cfg, average, device = self.config, self.norm_avg, self.norm_avg.device
        square = q.clamp_min(0).sum() if q is not None and q.numel() else torch.zeros((), device=device)
        if self._accumulates():
            # Use the merged probe once during warmup. Empty ranks participate in the projection sum too.
            if self.state.step <= cfg.clip_steps:
                if self.state.micro == 0:
                    self.probe_norm_sq.copy_(self.probe_q.sum())
                    if self.group is not None:
                        dist.all_reduce(self.probe_norm_sq, group=self.group)
                coef = torch.as_tensor(self.state.global_coef, device=device)
            else:
                if self.group is not None:
                    dist.all_reduce(square, group=self.group)
                coef = self._clip(square.sqrt())
            return coef.expand(len(experts)).contiguous()
        window = torch.full((), float(max((self.steps[j] + 1 for j in experts), default=-1)), device=device)
        if dist.is_initialized() and dist.get_world_size(self.group) > 1:
            world, me = dist.get_world_size(self.group), dist.get_rank(self.group)
            every = torch.zeros(world * 2, device=device)
            every[2 * me] = square.float()
            every[2 * me + 1] = window
            dist.all_reduce(every, group=self.group)
            square, window = every[0::2].sum(), every[1::2].max()
        norm = square.sqrt()
        tau = float(self.state.max_norm)
        measured = torch.zeros((), device=device) if self.state.probe_square is None else self.state.probe_square
        known = average > 0
        warm = (window <= cfg.clip_steps) & (self.state.step <= cfg.clip_steps)
        warm_coef = torch.where((measured > 0) & (tau > 0), (tau / measured.clamp_min(1e-30).sqrt()).clamp(max=1.0),
                                torch.ones_like(norm))
        clipped = warm_coef * norm
        warm_average = torch.where(clipped > 0, torch.where(known, torch.minimum(average, clipped), clipped), average)
        coef = torch.where(known, (cfg.clip_factor * average / norm.clamp_min(1e-30)).clamp(max=1.0), torch.ones_like(norm))
        later_average = torch.where(known, cfg.clip_beta * average + (1.0 - cfg.clip_beta) * coef * norm, norm)
        average.copy_(torch.where(warm, warm_average, later_average))
        return torch.where(warm, warm_coef, coef).expand(len(experts)).contiguous()

    def _add_scale_grads(self, scale_grad, experts):
        signed = torch.stack([self.scales[j].detach() for j in experts]) if experts else scale_grad
        scale_grad = scale_grad * signed.sign() * (signed.abs() >= 1e-8)
        for j, g in zip(experts, scale_grad):
            p = self.scales[j]
            p.grad = g if p.grad is None else p.grad + g

    @torch.no_grad()
    def receive(self, h, scale_grad, squares, experts):
        self._add_scale_grads(scale_grad, experts)
        if self.config.accumulation == 'buffer':
            self.hold_gradient(h, experts)
            self.touched.update(experts)
        else:
            self._fold(h, squares, experts)

    def hold_gradient(self, h, experts):
        if self.grad is None:
            self.grad = torch.zeros(self.experts, self.out_features, self.in_features, device=h.device)
        self.grad.index_add_(0, self.index(experts), h)

    # ---- moments ----

    def code_norm_sq(self):
        """Squared norm before clipping, summed across micro-batches for unbuffered updates."""
        if self.grad is not None:
            return torch.linalg.vector_norm(self.grad).square()
        return self.norm_sq

    @torch.no_grad()
    def settle(self):
        """With accumulation: buffer, call after the last backward pass, on every GPU and in the same layer order."""
        if self.mine:
            experts, self.touched = sorted(self.touched), set()
            h, self.grad = self.grad, None
            if len(experts) < self.experts:
                h = h[self.index(experts)] if experts else self.anchor.new_empty(0, self.out_features, self.in_features)
            self._fold(h, None, experts)
        else:
            self.grad = None

    def _fold(self, h, squares, experts):
        norm_sq = torch.linalg.vector_norm(h).square()
        if self.state.micro and self.config.accumulation != 'buffer' and self.state.micros > 1:
            self.norm_sq.add_(norm_sq)
        else:
            self.norm_sq.copy_(norm_sq)
        if self.group is not None:
            dist.all_reduce(norm_sq, group=self.group)
        if self.state.probing:
            self.probe_norm_sq.copy_(norm_sq)               # experts measure in the ordinary fold
            return
        coef = self._clip(norm_sq.sqrt())
        if not experts:
            return
        h.mul_(coef)
        beta1, beta2 = self._betas()
        first = [j not in self.touched for j in experts]    # the moments decay once per step
        self.touched.update(experts)
        if not self.config.compress:
            for k, j in enumerate(experts):
                self.m[j].mul_(beta1 if first[k] else 1.0).add_(h[k], alpha=1 - beta1)
                self.v[j].mul_(beta2 if first[k] else 1.0).addcmul_(h[k], h[k], value=1 - beta2)
            return
        seeds = [(((self.config.seed * 1000003 + self.layer_ids[j]) * 2654435761 + self.steps[j] + 1) * 131
                  + self.state.micro) & 0xFFFFFFFF for j in experts]
        index, first = self.index(experts), to_device(first, torch.bool, h.device)
        kernels.update_first_moment_(h, self.m, self.m_exp, index, to_device(seeds, torch.int64, h.device),
                                     torch.where(first, beta1, 1.0),
                                     1 - beta1)
        decay = torch.where(first, beta2, 1.0)[:, None]
        if squares is None:                                 # sums of the squared signal, matrix by matrix
            h.square_()
            squares = [torch.stack([x.sum(1) for x in h]), torch.stack([x.sum(0) for x in h])]
        else:
            squares = [s * coef.square() for s in squares]
        for v, square, summed in zip((self.v_row, self.v_col), squares, (self.in_features, self.out_features)):
            old = decay * v[index]
            kernels.fold_sums_(old, square + summed * 1e-30, 1 - beta2)
            v[index] = old

    def _betas(self):
        """With follow_lr, the moments remember longer as the learning rate decays."""
        return [1 - (1 - beta) * self.state.rate for beta in (self.config.beta1, self.config.beta2)]

    def _accumulates(self):
        """Several micro-batches fold one by one, so the norm of the whole step is not known when they arrive."""
        return self.state.micros > 1 and self.config.accumulation != 'buffer'

    def _clip(self, norm):
        """AdaGC: clips the layer to a multiple of the running average of its clipped norm.

        With several micro-batches and no buffer, micro-batch a clips by the estimate sqrt(A) |h_a| of the step norm,
        and the running average moves once per step, by sqrt(sum over a of c_a^2 |h_a|^2) (see `close_window`).
        """
        cfg, average = self.config, self.norm_avg
        if cfg.clip == 'global' or self.state.step <= cfg.clip_steps:
            coef = torch.as_tensor(self.state.global_coef, device=norm.device)
            if cfg.clip == 'layer' and self._accumulates():
                return coef                                 # the average moves in close_window, by the measured norm
            clipped = coef * norm
            new = torch.where(average > 0, torch.minimum(average, clipped), clipped)
            average.copy_(torch.where(clipped > 0, new, average))
            return coef
        if self._accumulates():
            estimate = norm * math.sqrt(self.state.micros)
            coef = torch.where(average > 0, (cfg.clip_factor * average / estimate.clamp_min(1e-30)).clamp(max=1), 1.0)
            self.clipped_sq.add_(coef.square() * norm.square())
            return coef
        known = average > 0
        coef = torch.where(known, (cfg.clip_factor * average / norm.clamp_min(1e-30)).clamp(max=1), 1.0)
        average.copy_(torch.where(known, cfg.clip_beta * average + (1 - cfg.clip_beta) * coef * norm, norm))
        return coef

    # ---- update ----

    @torch.no_grad()
    def close_window(self):
        """After the last micro-batch of a step: moves the running average of the clipped norm once."""
        cfg, average = self.config, self.norm_avg
        if not (self.mine and cfg.clip == 'layer' and self._accumulates()):
            return
        if self.state.step <= cfg.clip_steps:
            clipped = torch.as_tensor(self.state.global_coef, device=average.device) * self.probe_norm_sq.sqrt()
            new = torch.where(average > 0, torch.minimum(average, clipped), clipped)
            average.copy_(torch.where(clipped > 0, new, average))
        else:
            clipped = self.clipped_sq.sqrt()
            average.copy_(torch.where(average > 0, cfg.clip_beta * average + (1 - cfg.clip_beta) * clipped, clipped))
        self.clipped_sq.zero_()

    @torch.no_grad()
    def update(self, lr):
        self.close_window()
        experts, self.touched = sorted(self.touched), set()
        if not experts:
            return
        for j in experts:
            self.steps[j] += 1
            self.decay[j] = tuple(d * beta for d, beta in zip(self.decay[j], self._betas()))
        index, eps = self.index(experts), self.config.eps
        if self.config.compress:
            # 1 - beta^t in double; the inverse of the first is rounded to FP32 once (with follow_lr: 1 - product)
            corrections = [[max(1 - self.decay[j][k], 1e-12) if self.config.follow_lr else
                            max(1 - beta ** self.steps[j], 1e-12) for j in experts]
                           for k, beta in enumerate((self.config.beta1, self.config.beta2))]
            inverse1, correction2 = to_device([[1 / c for c in corrections[0]], corrections[1]], torch.float32,
                                              self.m.device)
            u = kernels.direction(self.m, self.m_exp, index, self.v_row[index], self.v_col[index], inverse1,
                                  correction2, eps)
        else:
            u = torch.stack([self._adam(j) for j in experts]) if len(experts) > 1 else self._adam(experts[0])[None]
        self.flip(u, lr, experts)

    def _adam(self, j):
        decay1, decay2 = self.decay[j]
        denominator = (self.v[j] / (1 - decay2)).sqrt_().add_(self.config.eps)
        return (self.m[j] / (1 - decay1)).div_(denominator)

    def _seed(self, j, bits=32):
        return (((self.config.seed * 1000003 + self.layer_ids[j]) * 2654435761 + self.steps[j]) * 31 + 1) & ((1 << bits) - 1)

    def _draws(self, experts, device):
        """One number in [0, 1) per row of each matrix. Every GPU draws the same numbers; they are the ones of the
        paper's runs (a torch generator seeded with 63 bits of `_seed`)."""
        if self.generator is None or self.generator.device != device:
            self.generator = torch.Generator(device=device)
        draw = torch.empty(len(experts), self.out_features, device=device)
        for k, j in enumerate(experts):
            torch.rand(self.out_features, generator=self.generator.manual_seed(self._seed(j, 63)), device=device,
                       out=draw[k])
        return draw

    @torch.no_grad()
    def flip(self, u, lr, experts):
        """Moves codes in the direction u and clears their first moment."""
        index, coeff = self.index(experts), lr / self.positive_scales(experts)
        if self.config.binary:
            coeff = coeff * 0.5                             # a flip moves twice as far
        score = kernels.flip_score(self.codes, u, coeff, index)
        demand = torch.nan_to_num(score.sum(2))
        draw = self._draws(experts, u.device)
        budget = demand.floor()
        budget += draw < demand - budget
        kernels.flip_(self.codes, u, kernels.topk(score, budget), self.m, index, self.config.binary)

    def share(self):
        """Sends the updated weight from its owner to the other GPUs. Returns the pending transfers."""
        if self.owner is None or self.stream is not None:
            return []
        return [dist.broadcast(t, src=self.owner, async_op=True) for t in (self.codes, *(p.data for p in self.scales))]

    @torch.no_grad()
    def init_random(self):
        """Uniform codes, with the scale of a standard initialization."""
        for j in range(len(self.codes)):
            r = torch.rand(self.out_features, self.in_features, generator=torch.Generator().manual_seed(self._seed(j)))
            code = (r < 0.5).int() * 2 - 1 if self.config.binary else (r > 2 / 3).int() - (r < 1 / 3).int()
            self.codes[j].copy_(pack(code))
            self.scales[j].fill_(0.5 / math.sqrt(self.in_features))


# ---- packing without a GPU -------------------------------------------------------------------------------------------

def pack(code):
    """{-1, 0, +1} -> five base-3 digits per byte, lowest digit first."""
    digits = code.reshape(-1).to(torch.int16) + 1
    digits = F.pad(digits, (0, -len(digits) % 5)).view(-1, 5)
    return (digits * torch.tensor([1, 3, 9, 27, 81], dtype=torch.int16, device=code.device)).sum(1).to(torch.uint8)


def unpack(codes, rows, columns):
    digits = torch.stack([codes.int() // 3 ** j % 3 - 1 for j in range(5)], dim=1)
    return digits.reshape(-1)[:rows * columns].view(rows, columns).to(torch.int8)
