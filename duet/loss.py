"""Cross entropy in chunks, so that the logits of the whole batch are never in memory."""
import torch
import torch.nn.functional as F

from .layer import amp

CHUNK = 2048        # tokens


def _cross_entropy(hidden, weight, target, count):
    return F.cross_entropy(F.linear(hidden, weight).float(), target, reduction='sum') / count


class _ChunkedLoss(torch.autograd.Function):
    """Computes the gradients during the forward pass."""

    @staticmethod
    def forward(ctx, hidden, weight, target, count):
        train_weight = ctx.needs_input_grad[1]
        w = amp(weight.detach()).requires_grad_(train_weight)
        grad, total = torch.empty_like(hidden), torch.zeros((), device=hidden.device)
        weight_grad = torch.zeros_like(weight) if train_weight else None
        for a in range(0, len(hidden), CHUNK):
            with torch.enable_grad():
                h = hidden[a:a + CHUNK].detach().requires_grad_()
                loss = _cross_entropy(h, w, target[a:a + CHUNK], count)
            grad[a:a + CHUNK], *rest = torch.autograd.grad(loss, (h, w) if train_weight else (h,))
            if train_weight:
                weight_grad += rest[0]
            total += loss.detach()
        ctx.save_for_backward(grad, weight_grad)
        return total

    @staticmethod
    def backward(ctx, scale):
        grad, weight_grad = ctx.saved_tensors
        return grad * scale, None if weight_grad is None else weight_grad * scale, None, None


def causal_loss(model, batch, count):
    """Sum of the next-token losses divided by `count`."""
    hidden = model.model(input_ids=batch['input_ids'], attention_mask=batch.get('attention_mask'), use_cache=False)[0]
    hidden = hidden.flatten(0, 1)
    target = F.pad(batch['labels'], (0, 1), value=-100)[:, 1:].flatten()
    head = model.lm_head
    weight = head.full() if hasattr(head, 'full') else head.weight
    if torch.is_grad_enabled():
        return _ChunkedLoss.apply(hidden, weight, target, count)
    weight = amp(weight)
    return sum(_cross_entropy(h, weight, t, count) for h, t in zip(hidden.split(CHUNK), target.split(CHUNK)))
