"""Distribution of the dense layers over the GPUs."""
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F


def world_size():
    return dist.get_world_size() if dist.is_initialized() else 1


def rank():
    return dist.get_rank() if dist.is_initialized() else 0


def assign_owners(sizes, world):
    """Largest layer first, always to the GPU that holds the least."""
    load, owners = [0] * world, [0] * len(sizes)
    for i in sorted(range(len(sizes)), key=lambda i: (-sizes[i], i)):
        owners[i] = min(range(world), key=lambda r: (load[r], r))
        load[owners[i]] += sizes[i]
    return owners


class WeightStream:
    """Broadcasts packed layers from their owners. The order repeats every step, so the next layers are sent ahead."""

    def __init__(self, ahead=2):
        self.group = dist.new_group()
        self.ahead = ahead
        self.expected, self.seen, self.sent = [], [], {}

    def begin(self):
        """Call before every forward pass."""
        self._drop()
        self.expected, self.seen = self.seen, []

    def _drop(self):
        for _, work in self.sent.values():
            work.wait()
        self.sent = {}

    def _send(self, layer):
        o, ng = layer.out_features, layer.in_features // 128
        split = 4 * o * ng
        if layer.mine:
            scale = layer.positive_scales([0]).contiguous()
            message = torch.cat([scale.view(torch.uint8).flatten(), layer.codes.flatten()])
        else:
            message = torch.empty(split + (layer.size + 4) // 5, dtype=torch.uint8, device=layer.anchor.device)
        return message, dist.broadcast(message, src=layer.owner, group=self.group, async_op=True)

    def fetch(self, layer):
        i = len(self.seen)
        self.seen.append(layer)
        if i >= len(self.expected) or self.expected[i] is not layer:
            self._drop()
            self.expected = []
        message, work = self.sent.pop(i, None) or self._send(layer)
        for j in range(i + 1, min(i + 1 + self.ahead, len(self.expected))):
            if j not in self.sent:
                self.sent[j] = self._send(self.expected[j])
        work.wait()
        o, ng = layer.out_features, layer.in_features // 128
        split = 4 * o * ng
        return message[split:].view(1, -1), message[:split].view(torch.float32).view(1, o, ng)


class FrozenTable(nn.Module):
    """A frozen embedding or output matrix. If `split`, each GPU keeps a slice of the rows."""

    def __init__(self, weight, split=False):
        super().__init__()
        self.world = world_size() if split else 1
        if isinstance(weight, FrozenTable):                 # tied to another table
            self.rows, self.world = weight.rows, weight.world
            self.register_buffer('part', weight.part, persistent=False)
            return
        self.rows = weight.shape[0]
        if self.world > 1:
            part = -(-self.rows // self.world)
            mine = weight[rank() * part:(rank() + 1) * part]
            weight = F.pad(mine, (0, 0, 0, part - len(mine)))
        self.register_buffer('part', weight.detach().clone(), persistent=False)

    def full(self):
        if self.world == 1:
            return self.part
        out = self.part.new_empty(len(self.part) * self.world, self.part.shape[1])
        dist.all_gather_into_tensor(out, self.part)
        return out[:self.rows]


class FrozenEmbedding(FrozenTable):

    def forward(self, ids):
        return F.embedding(ids, self.full())


class FrozenHead(FrozenTable):

    def forward(self, hidden):
        return F.linear(hidden, self.full())
