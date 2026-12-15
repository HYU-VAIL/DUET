"""Mixture-of-experts block whose experts are split over the GPUs. Tokens travel to the GPU that holds their expert."""
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.autograd.function import once_differentiable

from .layer import Tokens

CHUNK_BYTES = 64 << 20


class _AllToAll(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, send, recv):
        ctx.send, ctx.recv = send, recv
        out = x.new_empty(sum(recv), *x.shape[1:])
        dist.all_to_all_single(out, x.contiguous(), recv, send)
        return out

    @staticmethod
    def backward(ctx, grad):
        out = grad.new_empty(sum(ctx.send), *grad.shape[1:])
        dist.all_to_all_single(out, grad.contiguous(), ctx.send, ctx.recv)
        return out, None, None


def _inverse(order):
    inverse = torch.empty_like(order)
    inverse[order] = torch.arange(len(order), device=order.device)
    return inverse


class _Combine(torch.autograd.Function):
    """Weighted sum of each token's expert outputs, in chunks so that the gathered copy stays small.

    As in the paper's code, the k outputs of a token are added with index_add_, whose atomic additions on the GPU run in
    no fixed order. With `deterministic`, they are added along the k axis instead (the paper's code with
    QAT_DETERMINISTIC_MOE=1), so that two runs give the same numbers."""

    @staticmethod
    def forward(ctx, y, weights, inverse, deterministic):
        tokens, k = weights.shape
        width = y.shape[-1]
        ctx.chunk = max(1, CHUNK_BYTES // (k * width * y.element_size()))
        ctx.save_for_backward(y, weights, inverse)
        out = y.new_zeros((tokens, width))
        token = torch.arange(min(tokens, ctx.chunk), device=y.device).repeat_interleave(k)
        for a in range(0, tokens, ctx.chunk):
            b = min(tokens, a + ctx.chunk)
            part = y.index_select(0, inverse[a * k:b * k])
            part.mul_(weights[a:b].reshape(-1, 1).to(y.dtype))
            if deterministic:
                out[a:b] = part.view(b - a, k, width).sum(dim=1)
            else:
                out[a:b].index_add_(0, token[:(b - a) * k], part)
            del part
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        y, weights, inverse = ctx.saved_tensors
        tokens, k = weights.shape
        dy = torch.empty_like(y) if ctx.needs_input_grad[0] else None
        dw = torch.empty_like(weights) if ctx.needs_input_grad[1] else None
        for a in range(0, tokens, ctx.chunk):
            b = min(tokens, a + ctx.chunk)
            at = inverse[a * k:b * k]
            g = grad[a:b].repeat_interleave(k, dim=0)
            if dw is not None:
                part = y.index_select(0, at)
                part.mul_(g)
                dw[a:b] = part.sum(dim=-1).view(b - a, k).to(weights.dtype)
                del part
            if dy is not None:
                g.mul_(weights[a:b].reshape(-1, 1).to(y.dtype))
                dy.index_copy_(0, at, g)
            del g
        return dy, dw, None, None


class _Dispatch(torch.autograd.Function):
    """x.index_select(0, order // k) whose backward adds the k gradients of a token along the k axis, in a fixed order.
    The plain index_select adds them with atomics."""

    @staticmethod
    def forward(ctx, x, order, k):
        ctx.save_for_backward(order)
        ctx.k, ctx.tokens = k, x.shape[0]
        return x.index_select(0, order // k)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        (order,) = ctx.saved_tensors
        return grad.index_select(0, _inverse(order)).view(ctx.tokens, ctx.k, -1).sum(dim=1), None, None


class MoEBlock(nn.Module):

    def __init__(self, router, gate_proj, up_proj, down_proj, act_fn, num_experts, deterministic=False):
        super().__init__()
        self.gate = router
        self.gate_proj, self.up_proj, self.down_proj = gate_proj, up_proj, down_proj
        self.act_fn = act_fn
        self.deterministic = deterministic
        self.world = dist.get_world_size() if dist.is_initialized() else 1
        self.local = num_experts // self.world

    def experts(self, x, expert):
        """Runs the local experts on rows of x sorted by expert."""
        counts = torch.bincount(expert, minlength=self.local).tolist()
        tokens = Tokens([j for j, c in enumerate(counts) if c], [c for c in counts if c])
        h = self.act_fn(self.gate_proj(x, tokens)) * self.up_proj(x, tokens)
        return self.down_proj(h, tokens)

    def forward(self, hidden_states):
        x = hidden_states.flatten(0, 1)
        _, weights, chosen = self.gate(x)
        k = chosen.shape[1]
        expert, order = chosen.flatten().sort(stable=True)
        if self.deterministic and torch.is_grad_enabled() and x.requires_grad:
            x = _Dispatch.apply(x, order, k)
        else:
            x = x.index_select(0, order // k)
        if self.world == 1:
            y = self.experts(x, expert)
        else:
            send = torch.bincount(expert // self.local, minlength=self.world)
            recv = torch.empty_like(send)
            dist.all_to_all_single(recv, send)
            send, recv = send.tolist(), recv.tolist()
            x = _AllToAll.apply(x, send, recv)
            expert, arrived = _AllToAll.apply(expert, send, recv).remainder(self.local).sort(stable=True)
            y = _AllToAll.apply(self.experts(x[arrived], expert).index_select(0, _inverse(arrived)), recv, send)
        return _Combine.apply(y, weights, _inverse(order), self.deterministic).view_as(hidden_states)
