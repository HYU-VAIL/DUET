"""Learning-rate schedules, and AdamW for everything that is not a code."""
import math

import torch
import torch.distributed as dist
import torch.nn as nn

from .kernels import GROUP
from .parallel import rank, world_size


def schedule(cfg, steps):
    """Returns f(step), the multiplier on every learning rate. Steps count from 0."""
    warmup = math.ceil(cfg.warmup * steps)

    def cosine(progress):
        return cfg.min_lr + (1 - cfg.min_lr) * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))

    def f(step):
        if step < warmup:
            if cfg.warmup_start > 0:
                return cfg.warmup_start + (1 - cfg.warmup_start) * step / warmup
            return (step + 1) / (warmup + 1)
        if cfg.schedule == 'cosine':
            return cosine((step - warmup) / (cfg.decay_steps or max(steps - warmup, 1)))
        if (1 - cfg.cooldown) * steps < warmup:             # wsd whose cooldown starts in the warmup: decay after it
            return cosine((step - warmup) / max(steps - warmup, 1))
        progress = min(step / max(steps, 1), 1.0)           # wsd: constant, then a cosine cooldown
        if progress < 1 - cfg.cooldown:
            return 1.0
        return cosine((progress - (1 - cfg.cooldown)) / cfg.cooldown)

    return f


class AdamW:
    """The scales follow the LSQ rule: lr * K / sqrt(128), with the weight decay adjusted to match.

    With ZeRO, each GPU updates a slice of the rows of every shared matrix and keeps only the moments of that slice.
    """

    def __init__(self, scales, others, cfg):
        self.slices = []                                    # (shared matrix, this GPU's rows of it)
        matrices = []
        for p in others:
            if p.dim() >= 2 and cfg.zero and world_size() > 1 and len(p) % world_size() == 0:
                part = nn.Parameter(p.data.chunk(world_size())[rank()])
                self.slices.append((p, part))
                matrices.append(part)
            elif p.dim() >= 2:
                matrices.append(p)
        ratio, lr = cfg.scale_k / math.sqrt(GROUP), cfg.param_lr or cfg.lr
        groups = [{'params': scales, 'lr': lr * ratio, 'weight_decay': cfg.weight_decay / ratio},
                  {'params': matrices, 'lr': lr, 'weight_decay': cfg.weight_decay},
                  {'params': [p for p in others if p.dim() < 2], 'lr': lr, 'weight_decay': 0.0}]
        self.params = [*scales, *others]
        self.inner = torch.optim.AdamW([{**g, 'peak': g['lr']} for g in groups if g['params']], betas=tuple(cfg.betas),
                                       eps=cfg.eps, fused=self.params[0].is_cuda)

    def zero_grad(self):
        for p in [*self.params, *(part for _, part in self.slices)]:
            p.grad = None

    @torch.no_grad()
    def step(self, multiplier):
        for group in self.inner.param_groups:
            group['lr'] = group['peak'] * multiplier
        for p, part in self.slices:
            part.grad = p.grad.chunk(world_size())[rank()]
        self.inner.step()
        self.zero_grad()
        for p, part in self.slices:
            dist.all_gather_into_tensor(p.data, part.data.clone())
