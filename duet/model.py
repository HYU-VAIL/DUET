"""Builds models whose linear layers are ternary. The output matrix, norms and MoE routers are not quantized."""
import contextlib

import torch
import torch.distributed as dist
import torch.nn as nn
from transformers import AutoConfig, AutoModelForCausalLM

from .checkpoint import Reader, is_packed, local
from .layer import StepState, TernaryLinear
from .moe import MoEBlock
from .parallel import FrozenEmbedding, FrozenHead, WeightStream, assign_owners, rank, world_size

PROJECTIONS = ('gate_proj', 'up_proj', 'down_proj')


def _replace(model, name, module):
    parent, _, leaf = name.rpartition('.')
    setattr(model.get_submodule(parent), leaf, module)


def build(path, code_config, zero=3, train_embeddings=True, device=None, deterministic_moe=False):
    """Loads a packed ternary checkpoint, or starts from random weights if `path` only has a config.json.

    `zero` distributes the dense layers over the GPUs:
        0   every GPU holds everything
        1   each layer's optimizer state is on one GPU; with a gradient buffer, every GPU holds the gradients of all layers
            and the sum over the GPUs takes place once per step
        2   each layer's optimizer state and summed gradient are on one GPU, which receives every micro-batch
        3   each layer's optimizer state and weight are on one GPU
    MoE experts are always split over the GPUs. `deterministic_moe` adds the outputs of a token's experts in a fixed
    order (see moe.py).
    """
    if zero not in (0, 1, 2, 3):
        raise ValueError('zero must be 0, 1, 2 or 3')
    path = local(path)
    reader = Reader(path) if is_packed(path) else None
    if reader is None:
        weights = ('model.safetensors', 'model.safetensors.index.json', 'pytorch_model.bin', 'pytorch_model.bin.index.json')
        if any((path / name).is_file() for name in weights):
            raise ValueError(f'{path} contains unpacked weights. Run tools/convert.py first or use a config-only '
                             'directory for random initialization.')
    config = AutoConfig.from_pretrained(path)
    config.use_cache = False
    with torch.device('meta') if reader else contextlib.nullcontext():
        model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16 if reader else torch.float32)

    state, world, next_id = StepState(), world_size(), 1
    dense = [(name, m) for name, m in model.named_modules() if isinstance(m, nn.Linear) and name != 'lm_head']
    owners = dict(zip([name for name, _ in dense], assign_owners([m.weight.numel() for _, m in dense], world)))
    stream = WeightStream() if world > 1 and zero == 3 else None

    def ternary(names, ids, rows, columns, **kw):
        layer = TernaryLinear(columns, rows, code_config, state, ids, device=device, **kw)
        layer.names = names
        if reader is None:
            layer.init_random()
            return layer
        with torch.no_grad():
            for codes, scale, name in zip(layer.codes, layer.scales, names):
                packed = reader.get(f'{name}.code')
                if code_config.binary:
                    # The digit 1 represents zero. Ignore padding in the last byte.
                    for j in range(5):
                        count = (rows * columns + 4 - j) // 5
                        if ((packed[:count] // (3 ** j)) % 3 == 1).any():
                            raise ValueError(f'{name} contains zeros. code.binary=true requires binary codes.')
                codes.copy_(packed)
                scale.copy_(reader.get(f'{name}.scale'))
        return layer

    for name, module in list(model.named_modules()):
        if name in owners:
            if module.bias is not None:
                raise ValueError(f'{name} has a bias, which ternary layers do not support')
            owner = owners[name] if world > 1 and zero else None
            _replace(model, name, ternary([name], [next_id], module.out_features, module.in_features,
                                          owner=owner, stream=stream, reduce_to_owner=zero >= 2))
            next_id += 1
        elif type(module).__name__ == 'Qwen3MoeSparseMoeBlock':
            total = module.experts.num_experts
            if total % world:
                raise ValueError(f'{total} experts cannot be split evenly over {world} GPUs')
            local_experts = range(total // world * rank(), total // world * (rank() + 1))
            wide, narrow = config.hidden_size, config.moe_intermediate_size
            parts = []
            for p, projection in enumerate(PROJECTIONS):
                names = [f'{name}.experts.{e}.{projection}' for e in local_experts]
                shape = (wide, narrow) if projection == 'down_proj' else (narrow, wide)
                parts.append(ternary(names, [next_id + 3 * e + p for e in local_experts], *shape,
                                     group=dist.group.WORLD if world > 1 else None, is_expert=True))
            _replace(model, name, MoEBlock(module.gate, *parts, module.experts.act_fn, total, deterministic_moe))
            next_id += 3 * total

    if reader is None:
        return model.to(device), state, stream
    tied, embedding = config.tie_word_embeddings, model.model.embed_tokens
    if type(embedding) is not nn.Embedding:
        raise ValueError(f'{config.model_type} models can only be trained from scratch')
    if not train_embeddings:
        table = FrozenEmbedding(reader.get('model.embed_tokens.weight').to(device), zero == 3)
        model.model.embed_tokens = table
        model.lm_head = FrozenHead(table if tied else reader.get('lm_head.weight').to(device), zero == 3)
    for name, p in list(model.named_parameters()):
        if p.is_meta:
            _replace(model, name, nn.Parameter(reader.get(name).to(device, torch.float32)))
    if train_embeddings and tied:
        model.lm_head.weight = embedding.weight
    model.model.rotary_emb = type(model.model.rotary_emb)(config=config, device=device)
    return model, state, stream
