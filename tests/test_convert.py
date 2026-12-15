"""Conversion of a small GGUF file laid out like the CAT-Q checkpoints."""
import struct

import numpy as np
import pytest
import torch

from duet.checkpoint import Reader
from duet.layer import unpack
from tools import convert


def string(text):
    return struct.pack('<Q', len(text)) + text.encode()


def blocks(code, scale):
    """Ternary matrices -> one F16 scale and 32 bytes of 2-bit codes for every 128 weights."""
    digits = (code.reshape(-1, 32, 4) + 1).astype(np.uint8)
    packed = (digits << np.array([0, 2, 4, 6], np.uint8)).sum(-1).astype(np.uint8)
    return b''.join(s.tobytes() + c.tobytes() for s, c in zip(scale.reshape(-1).astype('<f2'), packed))


def write_gguf(path, tensors):
    metadata = (string('general.architecture') + struct.pack('<I', 8) + string('qwen3moe')
                + string('tokenizer.ggml.tokens') + struct.pack('<IIQ', 9, 8, 2) + string('a') + string('bc')
                + string('general.file_type') + struct.pack('<II', 4, 41))
    table, data = b'', b''
    for name, shape, kind, raw in tensors:
        table += string(name) + struct.pack(f'<I{len(shape)}Q', len(shape), *shape[::-1])
        table += struct.pack('<IQ', kind, len(data))
        data += raw + bytes(-len(raw) % 32)
    head = b'GGUF' + struct.pack('<IQQ', 3, len(tensors), 3) + metadata + table
    path.write_bytes(head + bytes(-len(head) % 32) + data)


@pytest.fixture
def catq(tmp_path, monkeypatch):
    (tmp_path / 'small').mkdir()
    monkeypatch.setattr(convert, 'snapshot_download', lambda *_, **__: str(tmp_path))
    return tmp_path / 'small' / 'small-catq-q2_0.gguf'


def test_catq_gguf(catq, tmp_path):
    rng = np.random.default_rng(0)
    table, router = rng.normal(size=(6, 256)).astype('<f2'), rng.normal(size=(2, 256)).astype('<f4')
    query, query_scale = rng.integers(-1, 2, (8, 256)), rng.random((8, 2)).astype('<f2')
    down, down_scale = rng.integers(-1, 2, (2, 256, 128)), rng.random((2, 256, 1)).astype('<f2')
    write_gguf(catq, [('token_embd.weight', (6, 256), 1, table.tobytes()),
                      ('blk.3.attn_q.weight', (8, 256), 42, blocks(query, query_scale)),
                      ('blk.3.ffn_gate_inp.weight', (2, 256), 0, router.tobytes()),
                      ('blk.3.ffn_down_exps.weight', (2, 256, 128), 42, blocks(down, down_scale))])
    writer = convert.Writer(tmp_path / 'out')
    convert.convert_catq('small', writer)
    writer.finish(tmp_path, dtype='float32')

    out = Reader(tmp_path / 'out')
    layer = 'model.layers.3'
    assert torch.equal(out.get('model.embed_tokens.weight'), torch.tensor(table).to(torch.bfloat16))
    assert torch.equal(out.get(f'{layer}.mlp.gate.weight'), torch.tensor(router).to(torch.bfloat16))
    for key, code, scale in [(f'{layer}.self_attn.q_proj', query, query_scale),
                             (f'{layer}.mlp.experts.0.down_proj', down[0], down_scale[0]),
                             (f'{layer}.mlp.experts.1.down_proj', down[1], down_scale[1])]:
        assert np.array_equal(unpack(out.get(f'{key}.code'), *code.shape).numpy(), code)
        assert np.array_equal(out.get(f'{key}.scale').numpy(), scale.astype(np.float32))


def test_reject_fourth_level(catq, tmp_path):
    code = np.zeros((1, 128), int)
    code[0, 5] = 2
    write_gguf(catq, [('blk.0.attn_q.weight', (1, 128), 42, blocks(code, np.ones(1)))])
    with pytest.raises(ValueError, match='not ternary'):
        convert.convert_catq('small', convert.Writer(tmp_path / 'out'))
