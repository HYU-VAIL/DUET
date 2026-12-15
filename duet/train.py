"""Training loop.

    torchrun --nproc_per_node 4 -m duet.train configs/finetune.yaml output=runs/14b

Any option of `Config` can be given in the YAML file or as key=value on the command line.
"""
import os
import sys
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import torch
import torch.distributed as dist
import yaml
from transformers import AutoTokenizer

from .checkpoint import save
from .data import Conversations, load
from .layer import CodeConfig, Pending, TernaryLinear
from .loss import causal_loss
from .model import build
from .moe import MoEBlock
from .optim import AdamW, schedule
from .parallel import rank, world_size


@dataclass
class Config:
    model: str                      # packed ternary checkpoint, or the directory of a config.json to start from scratch
    data: str                       # .json with conversations or .bin with tokens
    output: str
    val_data: str = ''
    tokenizer: str = ''             # default: `model`
    train_embeddings: bool = True   # embeddings and output matrix; always trained from scratch
    zero: int = 3                   # 0, 1, 2 or 3, see model.py
    checkpointing: bool = False     # recompute activations in the backward pass
    compile: bool = False           # torch.compile the transformer blocks; FP32 moments with accumulation: buffer,
                                    # ZeRO 0, 1 or 2, dense models only
    seq_len: int = 256
    batch_size: int = 128           # over all GPUs
    micro_batch: int = 0            # rows per GPU and backward pass; default: batch_size / GPUs
    epochs: int = 1                 # used when `steps` is 0
    steps: int = 0
    lr: float = 2e-6                # peak for the codes
    param_lr: float = 0.0           # peak for everything else; default: `lr`
    scale_k: float = 2.0            # the scales train with param_lr * scale_k / sqrt(128)
    betas: tuple = (0.9, 0.999)     # AdamW, for everything that is not a code
    eps: float = 1e-8
    weight_decay: float = 0.0
    max_norm: float = 1.0
    deterministic_moe: bool = False # add the outputs of a token's experts in a fixed order (slower, reproducible)
    schedule: str = 'wsd'           # wsd | cosine
    warmup: float = 0.03            # fraction of the steps
    warmup_start: float = 0.0
    cooldown: float = 0.1           # fraction of the steps (wsd)
    decay_steps: int = 0            # length of the cosine; default: all steps after the warmup
    min_lr: float = 0.1             # final multiplier
    log_every: int = 10
    eval_every: int = 0
    save_every: int = 0             # write a checkpoint to resume from
    seed: int = 0
    code: CodeConfig = field(default_factory=CodeConfig)


def load_config(argv):
    raw = yaml.safe_load(Path(argv[0]).read_text())
    for item in argv[1:]:
        key, _, value = item.partition('=')
        target = raw
        if key.startswith('code.'):
            target, key = raw.setdefault('code', {}), key[5:]
        target[key] = yaml.safe_load(value)

    def build(cls, values):
        kinds = {f.name: f.type for f in fields(cls)}
        if unknown := set(values) - set(kinds):
            raise ValueError(f'unknown options: {sorted(unknown)}')
        return cls(**{k: float(v) if kinds[k] is float else v for k, v in values.items()})    # YAML reads 1e-6 as text

    code = build(CodeConfig, {'seed': raw.get('seed', 0), **raw.pop('code', {})})
    cfg = build(Config, {**raw, 'code': code})
    cfg.betas = tuple(float(b) for b in cfg.betas)
    return cfg


def total(value):
    """Sum over all GPUs."""
    if world_size() > 1:
        dist.all_reduce(value)
    return value


def check_compile(cfg):
    """torch.compile fuses the blocks around the ternary layers, which stay eager (graph breaks).

    Only the FP32 path qualifies. With compressed moments, or with accumulation replica or adama, a layer folds its
    signal into the optimizer state during the backward pass, which the compiled graph cannot contain. ZeRO-3 gathers
    each weight in a hook, and every hook would break the graph again.
    """
    if cfg.code.compress or cfg.code.accumulation != 'buffer':
        raise ValueError('compile needs FP32 moments: code.compress=false code.accumulation=buffer')
    if cfg.zero == 3:
        raise ValueError('compile needs zero 0, 1 or 2')


class Trainer:

    def __init__(self, cfg):
        self.cfg = cfg
        self.device = torch.device('cuda', int(os.environ.get('LOCAL_RANK', 0))) if torch.cuda.is_available() \
            else torch.device('cpu')
        torch.manual_seed(cfg.seed)
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.tokenizer or cfg.model)
        if cfg.compile:
            check_compile(cfg)
        self.model, self.state, self.stream = build(cfg.model, cfg.code, cfg.zero, cfg.train_embeddings, self.device,
                                                    cfg.deterministic_moe)
        self.state.max_norm = cfg.max_norm
        if cfg.checkpointing:
            self.model.gradient_checkpointing_enable({'use_reentrant': False})
        if cfg.compile:
            if any(m.experts > 1 or m.group is not None for m in self.model.modules() if isinstance(m, TernaryLinear)):
                raise ValueError('compile: MoE models run eagerly (all-to-all and grouped experts)')
            self.model.model.compile()      # in place, so parameter and checkpoint names stay the same
        self.layers = [m for m in self.model.modules() if isinstance(m, TernaryLinear)]
        inside = {id(p) for m in self.layers for p in m.parameters()}
        self.scales = [p for m in self.layers if m.mine for p in m.parameters()]
        self.others = [p for p in self.model.parameters() if id(p) not in inside]
        # The global norm adds its terms in the order of model.parameters(); a layer stands for its scales.
        self.norm_order = []
        seen = set(inside)  # Tied embeddings and output heads share a single gradient.
        for module in self.model.modules():
            if isinstance(module, TernaryLinear):
                self.norm_order.append(module)
            else:
                for p in module.parameters(recurse=False):
                    if id(p) not in seen:
                        self.norm_order.append(p)
                        seen.add(id(p))
        self.optimizer = AdamW(self.scales, self.others, cfg)
        self.grouped = [m for m in self.layers if m.grouped]
        if self.grouped:
            self._order_experts()
            self.state.keep_probe_grad = rank() == 0

        self.train_data = load(cfg.data, self.tokenizer, cfg.seq_len)
        self.val_data = load(cfg.val_data, self.tokenizer, cfg.seq_len) if cfg.val_data else None
        if isinstance(self.train_data, Conversations):
            self.train_data.keep_full_batches(cfg.batch_size)
        self.micro = cfg.micro_batch or cfg.batch_size // world_size()
        self.accumulate = cfg.batch_size // (self.micro * world_size())
        if self.micro * self.accumulate * world_size() != cfg.batch_size:
            raise ValueError(f'batch_size {cfg.batch_size} is not a multiple of {self.micro} rows on {world_size()} GPUs')
        self.state.micros = self.accumulate
        self.buffered = cfg.code.accumulation == 'buffer'
        self.per_epoch = len(self.train_data) // cfg.batch_size
        self.steps = cfg.steps or cfg.epochs * self.per_epoch
        self.schedule = schedule(cfg, self.steps)
        self.epoch = None

    def to_device(self, batch):
        return {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}

    def micro_batches(self, step, merged=False):
        """This GPU's share of the batch of one step."""
        epoch, at = divmod(step, self.per_epoch)
        if self.epoch != epoch:
            self.epoch, self.rows = epoch, self.train_data.order(epoch, self.cfg.seed)
        parts = []
        for a in range(self.accumulate):
            first = at * self.cfg.batch_size + (a * world_size() + rank()) * self.micro
            parts.append(list(self.rows[first:first + self.micro]))
        if merged:
            parts = [sum(parts, [])]
        return [self.to_device(self.train_data.batch(rows)) for rows in parts]

    def loss(self, batch, count):
        if self.stream is not None:
            self.stream.begin()
        with torch.autocast(self.device.type, torch.bfloat16):
            return causal_loss(self.model, batch, count)

    def backward(self, batches):
        """Gradients of the token mean over all GPUs and micro-batches. They are summed, never averaged."""
        count = total(sum((b['labels'][:, 1:] != -100).sum() for b in batches))
        value = torch.zeros((), device=self.device)
        for self.state.micro, batch in enumerate(batches):
            loss = self.loss(batch, count)
            loss.backward()
            Pending.finish()  # The last layer still needs this micro-batch's index for its norm and rounding seed.
            value += loss.detach()
        if world_size() > 1:
            for p in self.others:                           # the layers have already reduced their own gradients
                dist.all_reduce(p.grad)
        return total(value)

    def norm(self):
        """Global gradient norm, summed in the same order as the paper's code: the codes of all layers first, then the
        scales and the other parameters one by one in the order of model.parameters().

        Without a gradient buffer, the codes only count if there is one micro-batch. In the norm-measuring pass, every
        GPU already has the summed gradients of the dense layers.
        """
        probing, layers = self.state.probing, self.layers
        codes = self.buffered or self.accumulate == 1 or probing
        zero = torch.zeros((), device=self.device)

        def counted(m):
            if probing and m.group is None:
                return rank() == 0
            return m.mine and (rank() == 0 or not m.replicated)

        terms = []
        for item in self.norm_order:
            if isinstance(item, TernaryLinear):
                if not counted(item):
                    terms.append(zero)
                elif probing and item.group is None:
                    terms.append(item.probe_scale_sq)
                else:
                    grads = [p.grad.float().pow(2).sum() for p in item.parameters() if p.grad is not None]
                    terms.append(sum(grads[1:], grads[0]) if grads else zero)
            else:
                terms.append(item.grad.float().pow(2).sum() if item.grad is not None and rank() == 0 else zero)
        q = [m.code_norm_sq() if codes and counted(m) else zero for m in layers]
        values = total(torch.stack(q + terms))
        square = values[:len(q)].sum()
        if probing:                                         # (codes) + ((0 + t1) + t2 + ...)
            square = square + sum(values[len(q):].unbind(), zero)
        else:                                               # (((codes) + t1) + t2) + ...
            for t in values[len(q):].unbind():
                square = square + t
        return square

    def _order_experts(self):
        """With MoE experts, the global norm follows the order of the paper's code, whose model has one module per
        expert and projection: experts.0.gate_proj, experts.0.up_proj, experts.0.down_proj, experts.1.gate_proj, ..."""
        self.shared = [item for item in self.norm_order if not (isinstance(item, TernaryLinear) and item.grouped)]
        self.expert_slots, self.code_slots = [], []
        for module in self.model.modules():
            if isinstance(module, MoEBlock) and module.gate_proj.grouped:
                slots = [(p, j) for j in range(module.local) for p in (module.gate_proj, module.up_proj, module.down_proj)]
                self.expert_slots += slots
                self.code_slots += slots
            elif isinstance(module, TernaryLinear) and not module.grouped:
                self.code_slots.append((module, None))
        self.expert_projections = [p for m in self.model.modules() if isinstance(m, MoEBlock) and m.gate_proj.grouped
                                   for p in (m.gate_proj, m.up_proj, m.down_proj)]

    def expert_norm(self):
        """Global gradient norm with MoE experts, as the paper's code takes it (`ep_clip_grad_norm_`):

            sqrt((shared + codes of shared layers) / GPUs + (experts + codes of experts))

        where the shared parameters (scales of the dense layers, norms, routers) are counted by every GPU and the
        experts by their own GPU only. Each term is a sum of squared per-tensor norms."""
        probing, zero = self.state.probing, torch.zeros((), device=self.device)
        shared = torch.zeros(len(self.shared), device=self.device)
        held, at = [], []
        for i, item in enumerate(self.shared):
            if isinstance(item, TernaryLinear):
                if probing:
                    grad = item.probe_scale_grad if rank() == 0 else None
                elif item.mine and (rank() == 0 or not item.replicated):
                    grad = item.scales[0].grad
                else:
                    grad = None
            else:
                grad = item.grad if rank() == 0 else None
            if grad is not None:
                held.append(grad)
                at.append(i)
        if held:
            shared[at] = torch.stack(torch._foreach_norm(held, 2, dtype=torch.float32))
        shared = total(shared)                              # every value comes from one GPU
        shared = shared.square_().sum()
        grads = [p.scales[j].grad for p, j in self.expert_slots if p.scales[j].grad is not None]
        experts = torch.stack(torch._foreach_norm(grads, 2, dtype=torch.float32)).square_().sum() if grads else zero
        if probing:
            q = torch.stack([m.norm_sq if j is None else m.probe_q[j] for m, j in self.code_slots])
            mask = torch.tensor([j is not None for _, j in self.code_slots], device=self.device)
            codes = torch.stack((torch.where(mask, 0.0, q).sum(), torch.where(mask, q, 0.0).sum()))
        else:
            dense = [m for m, j in self.code_slots if j is None]
            q = total(torch.stack([m.code_norm_sq() if m.mine and (rank() == 0 or not m.replicated) else zero
                                   for m in dense] or [zero]))
            first = zero
            for value in q.unbind()[:len(dense)]:
                first = first + value
            second = zero
            for p in self.expert_projections:
                second = second + p.code_q.sum()
                p.code_q.zero_()
            codes = torch.stack((first, second))
        norms = torch.cat((torch.stack((shared, experts)), codes))
        norms = total(norms)
        return (norms[0::2].sum() / world_size() + norms[1::2].sum()).sqrt()

    def clip_coef(self, norm):
        return (self.cfg.max_norm / (norm + 1e-6)).clamp(max=1.0)

    def warmup_coef(self, square):
        """The clip of the codes during the first steps, from the measured squared norm."""
        inverse = torch.reciprocal(torch.sqrt(square.clamp_min(1e-30)))
        return torch.where(square > 0, (inverse * self.cfg.max_norm).clamp(max=1.0), torch.ones_like(square))

    def probe(self, step):
        """Measures the squared global norm of the step in one backward pass that updates nothing."""
        self.state.probing = True
        recompute = self.accumulate > 1 and not self.cfg.checkpointing          # the whole batch is in memory at once
        if recompute:
            self.model.gradient_checkpointing_enable({'use_reentrant': False})
        for layer in self.grouped:
            layer.probe_q.zero_()
        self.backward(self.micro_batches(step, merged=True))
        try:
            square = self.expert_norm().pow(2) if self.grouped else self.norm()
        finally:
            if self.state.keep_probe_grad:
                for layer in self.layers:
                    layer.probe_scale_grad = None
        if recompute:
            self.model.gradient_checkpointing_disable()
        self.optimizer.zero_grad()
        self.state.probing = False
        return square

    def train_step(self, step):
        code, multiplier = self.cfg.code, self.schedule(step)
        self.state.step = step + 1
        if code.follow_lr and step >= self.cfg.warmup * self.steps:
            self.state.rate = max(multiplier, code.follow_floor)
        # The first steps clip the codes by the global norm. Without a buffer, it has to be known before the gradients
        # arrive, so a first backward pass measures it.
        if step < code.clip_steps and not self.buffered:
            square = self.probe(step)
            self.state.global_coef, self.state.probe_square = self.warmup_coef(square), square
        loss = self.backward(self.micro_batches(step))
        norm = self.expert_norm() if self.grouped else self.norm().sqrt()   # the scales and other parameters clip by this
        coef = self.clip_coef(norm)
        if self.buffered:
            self.state.global_coef = coef
            for layer in self.layers:
                layer.settle()
        torch._foreach_mul_([p.grad for p in self.scales + self.others if p.grad is not None], coef)
        self.optimizer.step(multiplier)
        sent = []
        for layer in self.layers:
            layer.update(self.cfg.lr * multiplier)
            sent += layer.share()
        for work in sent:
            work.wait()
        return loss, norm

    @torch.no_grad()
    def evaluate(self):
        """Mean loss over all validation tokens."""
        self.model.eval()
        size, stats = self.micro, torch.zeros(2, dtype=torch.float64, device=self.device)
        batches = range(0, len(self.val_data), size)
        rounds = -(-len(batches) // world_size())           # every GPU runs the same number of forward passes
        for i in range(rounds):
            k = i * world_size() + rank()
            start = batches[min(k, len(batches) - 1)]
            batch = self.to_device(self.val_data.batch(range(start, min(start + size, len(self.val_data)))))
            loss = self.loss(batch, 1)
            if k < len(batches):
                stats += torch.stack([loss.double(), (batch['labels'][:, 1:] != -100).sum().double()])
        self.model.train()
        loss, count = total(stats).tolist()
        return loss / count

    def resume_file(self):
        return Path(self.cfg.output) / f'checkpoint-{rank()}-of-{world_size()}.pt'

    def save_resume(self, step):
        """Every GPU writes its own layers and optimizer state."""
        path, part = self.resume_file(), self.resume_file().with_suffix('.tmp')
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({'step': step, 'model': self.model.state_dict(), 'optimizer': self.optimizer.inner.state_dict()}, part)
        total(torch.zeros((), device=self.device))          # wait until every GPU has written its file
        part.rename(path)

    def resume(self):
        path, step = self.resume_file(), 0
        if path.is_file():
            saved = torch.load(path, map_location='cpu', weights_only=True)
            self.model.load_state_dict(saved['model'])
            self.optimizer.inner.load_state_dict(saved['optimizer'])
            step = saved['step']
        if total(torch.tensor(step, device=self.device)) != step * world_size():
            raise RuntimeError(f'the checkpoints in {path.parent} are from different steps')
        return step

    def run(self):
        cfg, start = self.cfg, self.resume()
        output = Path(cfg.output)
        if rank() == 0:
            output.mkdir(parents=True, exist_ok=True)
            tmp = output / 'config.yaml.tmp'
            tmp.write_text(yaml.safe_dump(asdict(cfg), sort_keys=False), encoding='utf-8')
            tmp.replace(output / 'config.yaml')

        def log(text):
            if rank() == 0:
                print(text, flush=True)
                with (output / 'train.log').open('a', encoding='utf-8') as stream:
                    print(text, file=stream)

        if start:
            log(f'resumed from step {start}')
        log(f'{self.steps} steps, {len(self.train_data)} rows, {world_size()} GPUs, '
            f'{self.accumulate} x {self.micro} rows per GPU')
        self.model.train()
        clock = time.time()
        for step in range(start, self.steps):
            loss, norm = self.train_step(step)
            done = step + 1
            if done % cfg.log_every == 0 or done == self.steps:
                speed = (time.time() - clock) / (cfg.log_every if done % cfg.log_every == 0 else done % cfg.log_every)
                memory = torch.cuda.max_memory_allocated() / 2 ** 30 if self.device.type == 'cuda' else 0
                log(f'step {done}/{self.steps}  loss {loss.item():.4f}  norm {norm.item():.3f}  '
                    f'lr {cfg.lr * self.schedule(step):.2e}  {speed:.2f} s/step  {memory:.1f} GiB')
                clock = time.time()
            if self.val_data is not None and (done == self.steps or cfg.eval_every and done % cfg.eval_every == 0):
                log(f'step {done}/{self.steps}  validation loss {self.evaluate():.4f}')
            if cfg.save_every and done % cfg.save_every == 0 and done < self.steps:
                self.save_resume(done)
                log(f'saved checkpoint at step {done}')
        save(self.model, output / 'ternary', cfg.model)
        if rank() == 0:
            self.tokenizer.save_pretrained(output / 'ternary')
        log(f"saved {output / 'ternary'}")


def main():
    cfg = load_config(sys.argv[1:])
    if int(os.environ.get('WORLD_SIZE', 1)) > 1:
        if torch.cuda.is_available():
            torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
        dist.init_process_group('nccl' if torch.cuda.is_available() else 'gloo')
    Trainer(cfg).run()
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
