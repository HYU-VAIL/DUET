"""The packed ternary checkpoint.

    <layer>.code    uint8, five codes from {-1, 0, +1} per byte (base 3, lowest digit first)
    <layer>.scale   [out, in / 128], one scale per 128 inputs
    other tensors   under their Hugging Face names

`ternary.safetensors` holds everything, or `ternary.safetensors.index.json` lists several files.
"""
import json
import shutil
from pathlib import Path

import torch
import torch.distributed as dist
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file

NAME = 'ternary.safetensors'
SIDE_FILES = ('config.json', 'generation_config.json', 'tokenizer.json', 'tokenizer_config.json', 'vocab.json',
              'merges.txt', 'special_tokens_map.json', 'added_tokens.json', 'chat_template.jinja')


def local(path):
    """The directory of a model, downloaded first if `path` is a Hugging Face name."""
    return Path(path) if Path(path).is_dir() else Path(snapshot_download(str(path)))


def is_packed(path):
    return (path / NAME).is_file() or (path / f'{NAME}.index.json').is_file()


def copy_side_files(source, output):
    """Copies the config and the tokenizer."""
    for name in SIDE_FILES:
        if (local(source) / name).is_file():
            shutil.copy(local(source) / name, output / name)


class Reader:

    def __init__(self, path):
        self.path = local(path)
        index = self.path / f'{NAME}.index.json'
        if index.is_file():
            self.files = json.loads(index.read_text())['weight_map']
        else:
            with safe_open(self.path / NAME, 'pt') as f:
                self.files = dict.fromkeys(f.keys(), NAME)
        self.open = {}

    def __contains__(self, key):
        return key in self.files

    def get(self, key):
        name = self.files[key]
        if name not in self.open:
            self.open[name] = safe_open(self.path / name, 'pt')
        return self.open[name].get_tensor(key)


class Writer:
    """Writes tensors to numbered files of limited size, then the index."""

    def __init__(self, path, prefix='ternary', limit=20 * 10 ** 9):
        self.path, self.prefix, self.limit = Path(path), prefix, limit
        self.path.mkdir(parents=True, exist_ok=True)
        self.part, self.size, self.files = {}, 0, {}

    def add(self, key, tensor):
        tensor = tensor.detach().cpu().contiguous()
        size = tensor.numel() * tensor.element_size()
        if self.part and self.size + size > self.limit:
            self.flush()
        self.part[key] = tensor
        self.size += size

    def flush(self):
        if self.part:
            name = f'{self.prefix}-{len(set(self.files.values())):05d}.safetensors'
            save_file(self.part, self.path / name, metadata={'format': 'pt'})
            self.files.update(dict.fromkeys(self.part, name))
            self.part, self.size = {}, 0

    def finish(self, source, dtype='bfloat16'):
        """Call on every rank. Rank 0 writes the index, the config and the tokenizer files found in `source`."""
        self.flush()
        files = self.files
        if dist.is_initialized():
            parts = [None] * dist.get_world_size()
            dist.all_gather_object(parts, files)
            files = {k: v for part in parts for k, v in part.items()}
            if dist.get_rank():
                return
        index = self.path / f'{NAME}.index.json'
        if len(set(files.values())) == 1:
            (self.path / next(iter(files.values()))).rename(self.path / NAME)
            index.unlink(missing_ok=True)  # A previous sharded save must not shadow the new file.
        else:
            index.write_text(json.dumps({'weight_map': dict(sorted(files.items()))}, indent=1))
        layers = sum(k.endswith('.code') for k in files)
        (self.path / 'ternary_config.json').write_text(json.dumps(
            {'format': 'ternary-group', 'group': 128, 'dtype': dtype, 'ternary_layers': layers}, indent=1))
        copy_side_files(source, self.path)


@torch.no_grad()
def save(model, path, source):
    """Saves a model built by `model.py`. Each GPU writes the layers it owns."""
    from .layer import TernaryLinear
    from .parallel import FrozenTable, rank
    writer = Writer(path, prefix=f'ternary-rank{rank()}')
    inside = set()
    for name, module in model.named_modules():
        if isinstance(module, TernaryLinear):
            inside.update(f'{name}.{n}' for n, _ in module.named_parameters())
            if rank() == 0 if module.replicated else module.mine:
                for j, key in enumerate(module.names):
                    writer.add(f'{key}.code', module.codes[j])
                    writer.add(f'{key}.scale', module.scales[j].abs().clamp_min(1e-8).to(torch.bfloat16))
        elif isinstance(module, FrozenTable):
            weight = module.full()
            if rank() == 0 and not (name == 'lm_head' and model.config.tie_word_embeddings):
                writer.add(f'{name}.weight', weight.to(torch.bfloat16))
    if rank() == 0:
        for name, p in model.named_parameters():
            if name not in inside:
                writer.add(name, p.to(torch.bfloat16))
    writer.finish(source)
