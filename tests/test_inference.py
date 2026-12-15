"""Packed inference against the unpacked model, with the Triton interpreter."""
import json

import pytest
import torch
from transformers import AutoModelForCausalLM, Gemma3TextConfig, LlamaConfig, Qwen3MoeConfig

from duet import inference
from duet.checkpoint import Writer
from duet.layer import pack

GROUP = 128


def test_repack_round_trip():
    torch.manual_seed(0)
    code = torch.randint(-1, 2, (70, 384))
    assert torch.equal(inference.codes_of(inference.repack(pack(code), 70, 384), 70, 384), code.float())


@pytest.mark.parametrize('rows', [1, 3, 20, 100])
def test_linear(rows):
    torch.manual_seed(0)
    code, scale = torch.randint(-1, 2, (96, 384)), (torch.rand(96, 3) * 0.05).to(torch.bfloat16)
    x = torch.randn(rows, 384).to(torch.bfloat16)
    weight = code.float() * scale.float().repeat_interleave(GROUP, 1)
    y = inference.linear(x, inference.repack(pack(code), 96, 384), scale, 96)
    expected = x.float() @ weight.T
    assert y.dtype == torch.bfloat16 and torch.allclose(y.float(), expected, rtol=2e-2, atol=2e-2)


def packed_copy(model, path):
    """Rounds every projection of `model` to ternary in place and writes the packed checkpoint."""
    writer = Writer(path)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith('_proj.weight') and 'experts' not in name:
                g = p.float().view(-1, GROUP)
                scale = g.abs().mean(1, keepdim=True).to(torch.bfloat16)
                code = (g / scale.float()).round().clamp(-1, 1)
                p.copy_((code * scale.float()).view_as(p))
                writer.add(name.replace('.weight', '.code'), pack(code))
                writer.add(name.replace('.weight', '.scale'), scale.view(p.shape[0], -1))
            elif name.endswith('experts.gate_up_proj') or name.endswith('experts.down_proj'):
                parts = {'gate_up_proj': (('gate', 0), ('up', 1)), 'down_proj': (('down', 0),)}[name.rsplit('.', 1)[1]]
                for e in range(p.shape[0]):
                    for part, half in parts:
                        w = p[e].chunk(len(parts))[half]
                        g = w.float().reshape(-1, GROUP)
                        scale = g.abs().mean(1, keepdim=True).to(torch.bfloat16)
                        code = (g / scale.float()).round().clamp(-1, 1)
                        w.copy_((code * scale.float()).view_as(w))
                        key = f"{name.rsplit('.', 1)[0]}.{e}.{part}_proj"
                        writer.add(f'{key}.code', pack(code))
                        writer.add(f'{key}.scale', scale.view(w.shape[0], -1))
            elif not (name == 'lm_head.weight' and model.config.tie_word_embeddings):
                writer.add(name, p.to(torch.bfloat16))
    writer.finish(path)
    model.config.save_pretrained(path)


SIZE = dict(vocab_size=64, hidden_size=256, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
            head_dim=128, max_position_embeddings=64)
CONFIGS = {'llama': LlamaConfig(**SIZE, intermediate_size=512),
           'gemma': Gemma3TextConfig(**SIZE, intermediate_size=512),
           'moe': Qwen3MoeConfig(**SIZE, intermediate_size=512, moe_intermediate_size=256, num_experts=4,
                                 num_experts_per_tok=2, decoder_sparse_step=1, mlp_only_layers=[])}


@pytest.mark.parametrize('kind', CONFIGS)
def test_model_matches_unpacked(tmp_path, kind):
    torch.manual_seed(0)
    reference = AutoModelForCausalLM.from_config(CONFIGS[kind], dtype=torch.bfloat16).eval()
    packed_copy(reference, tmp_path)
    assert json.loads((tmp_path / 'ternary_config.json').read_text())['ternary_layers'] > 0
    model = inference.load(tmp_path, device='cpu')
    ids = torch.randint(0, 64, (2, 40))
    with torch.no_grad():
        for rows in (ids, ids[:1, :1]):                     # prefill and pd paths, then the single-row path
            a, b = model(input_ids=rows).logits.float(), reference(input_ids=rows).logits.float()
            assert (a - b).abs().max() < 0.05 * b.abs().max()
        out = model.generate(ids[:, :8], max_new_tokens=4, do_sample=False)
        assert out.shape == (2, 12)
        exact = inference.load(tmp_path, device='cpu', exact=True)
        for rows in (ids, ids[:1, :1]):
            assert torch.equal(exact(input_ids=rows).logits, reference(input_ids=rows).logits)


def test_evaluate_tool(tmp_path):
    """tools/evaluate.py on a packed model and on its unpacked copy, with and without threads."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    from test_train import make_tokenizer
    root = Path(__file__).resolve().parent.parent
    torch.manual_seed(0)
    config = LlamaConfig(**{**SIZE, 'hidden_size': 128, 'num_hidden_layers': 1}, intermediate_size=256, pad_token_id=0,
                         eos_token_id=1, bos_token_id=None)
    packed_copy(AutoModelForCausalLM.from_config(config), tmp_path / 'packed')
    make_tokenizer(tmp_path / 'packed')
    data = tmp_path / 'data'
    data.mkdir()
    for task in ('boolq', 'piqa', 'social_i_qa', 'hellaswag', 'winogrande', 'ARC-Challenge', 'ARC-Easy', 'openbookqa'):
        (data / f'{task}.json').write_text(json.dumps([{'instruction': f'w{i} w{i + 1}', 'answer': 'w3'} for i in range(2)]))
    env = {**os.environ, 'PYTHONPATH': str(root), 'OMP_NUM_THREADS': '2'}
    subprocess.run([sys.executable, 'tools/unpack.py', tmp_path / 'packed', tmp_path / 'hf'], cwd=root, env=env, check=True)
    for model, extra in (('packed', []), ('packed', ['--exact']), ('hf', []), ('hf', ['--threads', '2'])):
        done = subprocess.run([sys.executable, 'tools/evaluate.py', tmp_path / model, '--data', data, '--batch-size', '2',
                               *extra], cwd=root, env=env, capture_output=True, text=True)
        assert done.returncode == 0 and 'average' in done.stdout, done.stderr[-3000:]
