"""Creates the packed ternary checkpoint that training starts from.

    python tools/convert.py Qwen/Qwen3-14B checkpoints/qwen3-14b --catq qwen3-14B
    python tools/convert.py <any Llama or Qwen3 model> checkpoints/my-model

With --catq, all weights come from the ternary GGUF file in a folder of the Hugging Face repository
IntelLabsChina/CAT-Q. Only the config and the tokenizer of the given Qwen3 model are downloaded. Without --catq,
every group of 128 weights is divided by its mean absolute value and rounded.
"""
import argparse
import json
import re
import struct
import sys
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from duet.checkpoint import Writer  # noqa: E402
from duet.layer import pack  # noqa: E402

GROUP = 128
SIDE_FILES = ['*.json', '*.txt', '*.jinja']


def weight_files(path):
    """Tensor name -> file, for a Hugging Face checkpoint."""
    index = path / 'model.safetensors.index.json'
    if index.is_file():
        return json.loads(index.read_text())['weight_map']
    with safe_open(path / 'model.safetensors', 'pt') as f:
        return dict.fromkeys(f.keys(), 'model.safetensors')


class GGUF:
    """Reads the tensors of a GGUF file: F32, F16 and the ternary Q2_0 blocks of CAT-Q."""

    F32, F16, Q2_0 = 0, 1, 42
    SCALARS = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}
    STRING, ARRAY = 8, 9
    BLOCK = np.dtype([('scale', '<f2'), ('code', 'u1', GROUP // 4)])  # 128 weights: one scale, then 2 bits each

    def __init__(self, path):
        self.data = np.memmap(path, np.uint8, 'r')
        self.at = 4
        if bytes(self.data[:4]) != b'GGUF' or self.read('I') != 3:
            raise ValueError(f'{path} is not a GGUF version 3 file')
        tensors, entries = self.read('Q'), self.read('Q')
        metadata = {}
        for _ in range(entries):
            key = self.string()
            metadata[key] = self.value(self.read('I'))
        self.tensors = {}
        for _ in range(tensors):
            name = self.string()
            shape = [self.read('Q') for _ in range(self.read('I'))][::-1]
            self.tensors[name] = shape, self.read('I'), self.read('Q')
        align = metadata.get('general.alignment', 32)
        self.start = -(-self.at // align) * align

    def read(self, kind):
        value, = struct.unpack_from(f'<{kind}', self.data, self.at)
        self.at += struct.calcsize(f'<{kind}')
        return value

    def string(self):
        size = self.read('Q')
        self.at += size
        return bytes(self.data[self.at - size:self.at]).decode()

    def value(self, kind):
        if kind == self.STRING:
            return self.string()
        if kind == self.ARRAY:
            kind, size = self.read('I'), self.read('Q')
            return [self.value(kind) for _ in range(size)]
        return self.read(self.SCALARS[kind])

    def array(self, name, dtype, count):
        return np.frombuffer(self.data, dtype, count, self.start + self.tensors[name][2])

    def dense(self, name):
        shape, kind, _ = self.tensors[name]
        dtype = {self.F32: '<f4', self.F16: '<f2'}[kind]
        return torch.from_numpy(self.array(name, dtype, int(np.prod(shape))).reshape(shape).copy())

    def ternary(self, name):
        """One (code, scale) pair per matrix. Expert tensors hold one matrix per expert."""
        *experts, rows, columns = self.tensors[name][0]
        size = rows * columns // GROUP
        blocks = self.array(name, self.BLOCK, size * int(np.prod(experts, dtype=int)))
        for part in blocks.reshape(-1, size):
            code = part['code'][..., None] >> np.array([0, 2, 4, 6], np.uint8) & 3
            if code.max() > 2:
                raise ValueError(f'{name} is not ternary')
            yield (torch.from_numpy(code.astype(np.int8) - 1).view(rows, columns),
                   torch.from_numpy(part['scale'].astype(np.float32)).view(rows, -1))


TOP = {'token_embd': 'model.embed_tokens', 'output_norm': 'model.norm', 'output': 'lm_head'}
BLOCK = {'attn_q': 'self_attn.q_proj', 'attn_k': 'self_attn.k_proj', 'attn_v': 'self_attn.v_proj',
         'attn_output': 'self_attn.o_proj', 'attn_q_norm': 'self_attn.q_norm', 'attn_k_norm': 'self_attn.k_norm',
         'attn_norm': 'input_layernorm', 'ffn_norm': 'post_attention_layernorm', 'ffn_gate': 'mlp.gate_proj',
         'ffn_up': 'mlp.up_proj', 'ffn_down': 'mlp.down_proj', 'ffn_gate_inp': 'mlp.gate',
         'ffn_gate_exps': 'mlp.experts.{}.gate_proj', 'ffn_up_exps': 'mlp.experts.{}.up_proj',
         'ffn_down_exps': 'mlp.experts.{}.down_proj'}


def huggingface_name(name):
    """GGUF name -> Hugging Face module name, with {} for the expert."""
    name = name.removesuffix('.weight')
    match = re.match(r'blk\.(\d+)\.(.+)$', name)
    return f'model.layers.{match[1]}.{BLOCK[match[2]]}' if match else TOP[name]


def convert_catq(folder, writer):
    path = Path(snapshot_download('IntelLabsChina/CAT-Q', allow_patterns=[f'{folder}/*.gguf']))
    files = list((path / folder).glob('*.gguf'))
    if len(files) != 1:
        raise FileNotFoundError(f'IntelLabsChina/CAT-Q has no folder {folder} with one GGUF file')
    gguf, layers = GGUF(files[0]), 0
    for name, (_, kind, _) in gguf.tensors.items():
        key = huggingface_name(name)
        if kind == GGUF.Q2_0:
            for expert, (code, scale) in enumerate(gguf.ternary(name)):
                writer.add(f'{key.format(expert)}.code', pack(code))
                writer.add(f'{key.format(expert)}.scale', scale)
                layers += 1
        else:                                               # embeddings, norms and MoE routers
            writer.add(f'{key}.weight', gguf.dense(name).to(torch.bfloat16))
    print(f'{files[0].name}: {layers} ternary layers', flush=True)


def absmean(weight):
    g = weight.float().reshape(-1, GROUP)
    scale = g.abs().mean(-1, keepdim=True).clamp_min(1e-5)
    return torch.round(torch.clamp(g / scale, -1, 1)), scale


def convert_absmean(source, writer):
    layers, files = 0, weight_files(source)
    for file in sorted(set(files.values())):
        with safe_open(source / file, 'pt') as f:
            for name in f.keys():
                weight = f.get_tensor(name)
                if name.endswith('_proj.weight'):
                    code, scale = absmean(weight)
                    key = name.removesuffix('.weight')
                    writer.add(f'{key}.code', pack(code))
                    writer.add(f'{key}.scale', scale.view(weight.shape[0], -1))
                    layers += 1
                else:
                    writer.add(name, weight)
        print(f'{file}: {layers} ternary layers', flush=True)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('model', help='Hugging Face name or directory of the full-precision model')
    parser.add_argument('output')
    parser.add_argument('--catq', metavar='FOLDER', help='e.g. qwen3-14B or qwen3-moe-30B-A3B')
    args = parser.parse_args()

    source = Path(args.model)
    if not source.is_dir():
        source = Path(snapshot_download(args.model, allow_patterns=SIDE_FILES + ['*.safetensors'] * (not args.catq)))
    torch.set_num_threads(min(8, torch.get_num_threads()))  # expert matrices are small; more threads slow them down
    writer = Writer(args.output)
    if args.catq:
        convert_catq(args.catq, writer)
    else:
        convert_absmean(source, writer)
    writer.finish(source, dtype='float32')


if __name__ == '__main__':
    main()
