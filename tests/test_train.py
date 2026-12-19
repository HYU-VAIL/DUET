"""Small end-to-end runs: pretraining, fine-tuning from the saved checkpoint, and the same on two processes."""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import AutoConfig, Gemma3TextConfig, LlamaConfig, PreTrainedTokenizerFast, Qwen3MoeConfig

from duet.checkpoint import Reader, Writer
from duet.layer import pack

ROOT = Path(__file__).resolve().parent.parent
WORDS = 60


def run(config, processes=1, **options):
    path = Path(options['output'])
    path.mkdir(parents=True, exist_ok=True)
    (path / 'run.yaml').write_text(yaml.safe_dump({**config, **options}))
    launch = ['-m', 'torch.distributed.run', '--nproc_per_node', str(processes), '--standalone']
    env = {**os.environ, 'PYTHONPATH': str(ROOT), 'OMP_NUM_THREADS': '2'}
    launch = launch if processes > 1 else []
    done = subprocess.run([sys.executable, *launch, '-m', 'duet.train', str(path / 'run.yaml')],
                          env=env, cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr[-6000:]
    print(done.stdout)
    return [float(x) for x in re.findall(r'  loss ([\d.]+)', done.stdout)], done.stdout


def make_tokenizer(path):
    vocab = {'<pad>': 0, '</s>': 1, **{f'w{i}': i + 2 for i in range(WORDS)}}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token='<pad>'))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, pad_token='<pad>', eos_token='</s>').save_pretrained(path)


@pytest.fixture(scope='module')
def folder(tmp_path_factory):
    path = tmp_path_factory.mktemp('runs')
    for name in ('llama', 'gemma', 'moe'):
        make_tokenizer(path / name)
    size = dict(vocab_size=64, hidden_size=128, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
                head_dim=64, max_position_embeddings=64, pad_token_id=0, bos_token_id=None, eos_token_id=1)
    LlamaConfig(**size, intermediate_size=256, tie_word_embeddings=True).save_pretrained(path / 'llama')
    Gemma3TextConfig(**size, intermediate_size=256).save_pretrained(path / 'gemma')
    Qwen3MoeConfig(**size, intermediate_size=256, moe_intermediate_size=128, num_experts=4, num_experts_per_tok=2,
                   decoder_sparse_step=1, mlp_only_layers=[], norm_topk_prob=True).save_pretrained(path / 'moe')
    rng = np.random.default_rng(0)
    tokens = (np.arange(64 * 400) * 7 % WORDS + 2).astype(np.uint16)
    documents = np.where(np.arange(len(tokens)) % 32 < 24, tokens, 1).astype(np.uint16)
    for name, data, pad in (('train', tokens, None), ('val', tokens[:64 * 9], None), ('documents', documents, 1)):
        data.tofile(path / f'{name}.bin')
        (path / f'{name}.json').write_text(json.dumps({'dtype': 'uint16', 'row': 32 if pad else 0, 'pad': pad}))
    rows = []
    for _ in range(80):
        words = [f'w{i}' for i in rng.integers(0, WORDS, rng.integers(3, 12))]
        rows.append({'prompt': ' '.join(words) + ' ', 'answer': f'{words[0]} {words[1]} '})
    (path / 'sft.json').write_text(json.dumps(rows))
    return path


PRETRAIN = dict(zero=0, seq_len=32, batch_size=16, steps=5, lr=2e-3, betas=[0.9, 0.98], weight_decay=0.1,
                schedule='cosine', warmup=0.2, warmup_start=0.01, log_every=1,
                code=dict(follow_lr=True, compress=False, accumulation='buffer', clip='global'))
# replica is exact without micro-batches, so one and two GPUs agree; the default adama drops the products between GPUs
FINETUNE = dict(train_embeddings=False, seq_len=32, batch_size=16, steps=3, lr=1e-3, log_every=1,
                code=dict(clip_steps=1, accumulation='replica'))


def same_codes(a, b, share=0.8):
    """Compares the packed codes of two runs. `share` is the part of the bytes that has to agree."""
    a, b = Reader(a / 'ternary'), Reader(b / 'ternary')
    assert a.files.keys() == b.files.keys()
    for key in a.files:
        if key.endswith('.code'):
            assert (a.get(key) == b.get(key)).float().mean() >= share


@pytest.mark.parametrize('model', ['llama', 'gemma'])
def test_pretrain(folder, model):
    common = dict(model=str(folder / model), data=str(folder / 'train.bin'), val_data=str(folder / 'val.bin'))
    one, text = run(PRETRAIN, output=str(folder / f'{model}-pre'), **common)
    assert one[-1] < one[0] and 'validation loss' in text
    for zero in (0, 1, 2, 3):
        two, _ = run(PRETRAIN, 2, output=str(folder / f'{model}-pre{zero}'), **{**common, 'zero': zero})
        assert np.allclose(one, two, atol=0.02)
        same_codes(folder / f'{model}-pre', folder / f'{model}-pre{zero}')
        same_codes(folder / f'{model}-pre0', folder / f'{model}-pre{zero}', share=1)
    half, _ = run(PRETRAIN, output=str(folder / f'{model}-half'), micro_batch=8, **common)
    assert np.allclose(one, half, atol=0.02)


def test_compile(folder):
    """Compiled models follow the eager run on one GPU and with ZeRO 0, 1 and 2, also with micro-batches and checkpointing;
    the compressed path and ZeRO-3 refuse to compile."""
    common = dict(model=str(folder / 'llama'), data=str(folder / 'train.bin'), val_data=str(folder / 'val.bin'))
    eager, _ = run(PRETRAIN, output=str(folder / 'eager'), **common)
    compiled, _ = run({**PRETRAIN, 'compile': True}, output=str(folder / 'compiled'), **common)
    assert np.allclose(eager, compiled, atol=0.02)
    same_codes(folder / 'eager', folder / 'compiled')
    half, _ = run({**PRETRAIN, 'compile': True}, output=str(folder / 'compiled-half'), micro_batch=8, **common)
    assert np.allclose(eager, half, atol=0.02)
    for zero in (0, 1, 2):
        two, _ = run({**PRETRAIN, 'compile': True}, 2, output=str(folder / f'compiled{zero}'), zero=zero, **common)
        assert np.allclose(eager, two, atol=0.02)
        same_codes(folder / 'eager', folder / f'compiled{zero}')
        two, _ = run({**PRETRAIN, 'compile': True}, 2, output=str(folder / f'compiled-small{zero}'), zero=zero,
                     micro_batch=4, checkpointing=True, **common)
        assert np.allclose(eager, two, atol=0.02)
    for refused in ({'zero': 3}, {'code': dict(PRETRAIN['code'], compress=True, accumulation='replica', clip='layer')}):
        with pytest.raises(AssertionError, match='compile needs'):
            run({**PRETRAIN, 'compile': True, **refused}, output=str(folder / 'refused'), **common)


HOLDS = """
import sys
import torch
import torch.distributed as dist
from duet.train import Trainer, load_config

dist.init_process_group('gloo')
trainer = Trainer(load_config([sys.argv[1]]))
norm, zero, checked = trainer.norm, trainer.cfg.zero, []


def check():
    mine = [dist.get_rank() == layer.owner for layer in trainer.layers]
    assert zero == 0 or any(mine) and not all(mine)
    for layer, own in zip(trainer.layers, mine):
        full = layer.in_features * layer.out_features
        assert layer.m.numel() == layer.v.numel() == (full if zero == 0 or own else 0)              # ZeRO-1 shards these
        assert (0 if layer.grad is None else layer.grad.numel()) == (full if zero < 2 or own else 0)    # ZeRO-2 also these
        assert (layer.codes.numel() > 0) == (zero < 3 or own)                                       # ZeRO-3 also these
        assert not any(t.is_floating_point() and t.numel() == full and t.dtype == torch.bfloat16
                       for t in layer.buffers())
    checked.append(True)
    return norm()


trainer.norm = check
for step in range(2):
    trainer.train_step(step)
    assert all(layer.grad is None for layer in trainer.layers)
assert len(checked) == 2
"""


@pytest.mark.parametrize('zero, compiled', [(0, False), (1, False), (2, False), (3, False), (0, True), (1, True), (2, True)])
@pytest.mark.parametrize('micro_batch', [8, 4])
def test_what_every_gpu_holds(folder, zero, compiled, micro_batch):
    """At the end of the backward passes: ZeRO-1 shards the moments, ZeRO-2 also the gradients, ZeRO-3 also the codes."""
    out = folder / f'holds{zero}{compiled}{micro_batch}'
    out.mkdir()
    (out / 'run.yaml').write_text(yaml.safe_dump({**PRETRAIN, 'zero': zero, 'compile': compiled, 'micro_batch': micro_batch,
        'model': str(folder / 'llama'), 'data': str(folder / 'train.bin'), 'output': str(out)}))
    (out / 'holds.py').write_text(HOLDS)
    done = subprocess.run([sys.executable, '-m', 'torch.distributed.run', '--nproc_per_node', '2', '--standalone',
                           str(out / 'holds.py'), str(out / 'run.yaml')], cwd=ROOT, capture_output=True, text=True,
                          env={**os.environ, 'PYTHONPATH': str(ROOT), 'OMP_NUM_THREADS': '2'})
    assert done.returncode == 0, done.stdout + done.stderr[-6000:]


def test_finetune(folder):
    write_dense(folder / 'llama', folder / 'packed')
    common = dict(model=str(folder / 'packed'), data=str(folder / 'sft.json'), val_data=str(folder / 'sft.json'))
    one, _ = run(FINETUNE, output=str(folder / 'ft'), **common)
    for zero in (0, 1, 2, 3):
        two, _ = run(FINETUNE, 2, output=str(folder / f'ft{zero}'), checkpointing=True, zero=zero, **common)
        assert np.allclose(one, two, atol=0.02)
        same_codes(folder / 'ft', folder / f'ft{zero}')
        same_codes(folder / 'ft0', folder / f'ft{zero}', share=1)


def test_run_files(folder, capsys):
    from duet.train import Trainer, load_config

    output = folder / 'run-files'
    source = folder / 'source.yaml'
    source.write_text(yaml.safe_dump(dict(PRETRAIN, model=str(folder / 'llama'), data=str(folder / 'train.bin'),
                                         val_data=str(folder / 'val.bin'), output=str(folder / 'unused'))))
    cfg = load_config([str(source), f'output={output}', 'steps=1', 'lr=1e-4', 'code.binary=true'])
    Trainer(cfg).run()
    saved = load_config([str(output / 'config.yaml')])
    assert saved == cfg and saved.code.binary and saved.lr == 1e-4
    log = (output / 'train.log').read_text()
    assert log == capsys.readouterr().out
    assert 'step 1/1  loss' in log and 'validation loss' in log and f"saved {output / 'ternary'}" in log


def test_documents_and_trained_embeddings(folder):
    """Quantization-aware training of a converted model, and a run that is stopped and resumed."""
    write_dense(folder / 'llama', folder / 'packed')
    common = dict(model=str(folder / 'packed'), data=str(folder / 'documents.bin'), train_embeddings=True, param_lr=1e-2,
                  steps=4, schedule='cosine', save_every=2)
    one, _ = run(FINETUNE, output=str(folder / 'qat'), **common)
    two, _ = run(FINETUNE, 2, output=str(folder / 'qat2'), **common)
    assert one[-1] < one[0] and np.allclose(one, two, atol=0.02)
    before, after = Reader(folder / 'packed'), Reader(folder / 'qat2/ternary')
    key = 'model.embed_tokens.weight'
    assert before.files.keys() == after.files.keys() and not torch.equal(before.get(key).to(torch.bfloat16), after.get(key))
    log = folder / 'qat2/train.log'
    previous = log.read_text()
    assert previous.count('saved checkpoint at step 2') == 1
    again, text = run(FINETUNE, 2, output=str(folder / 'qat2'), **common)
    assert 'resumed from step 2' in text and np.allclose(again, two[2:], atol=2e-3)
    assert log.read_text() == previous + text


def test_accumulation(folder):
    write_dense(folder / 'llama', folder / 'dense-packed')
    common = dict(model=str(folder / 'dense-packed'), data=str(folder / 'sft.json'))
    reference, _ = run(FINETUNE, 2, output=str(folder / 'acc'), **common)
    for mode in ('buffer', 'replica', 'adama'):
        losses, _ = run({**FINETUNE, 'code': dict(clip_steps=1, accumulation=mode)}, 2, micro_batch=4,
                        output=str(folder / f'acc-{mode}'), **common)
        # buffer is exact; replica and adama approximate the second moment and estimate the per-layer clip
        assert np.allclose(reference, losses, atol=0.03 if mode == 'buffer' else 0.3)


def write_dense(source, path):
    """A random packed Llama checkpoint."""
    torch.manual_seed(0)
    config, writer = AutoConfig.from_pretrained(source), Writer(path)
    wide, narrow = config.hidden_size, config.intermediate_size
    shapes = {**{f'self_attn.{p}_proj': (wide, wide) for p in 'qkvo'},
              'mlp.gate_proj': (narrow, wide), 'mlp.up_proj': (narrow, wide), 'mlp.down_proj': (wide, narrow)}
    for i in range(config.num_hidden_layers):
        for name, (rows, columns) in shapes.items():
            writer.add(f'model.layers.{i}.{name}.code', pack(torch.randint(-1, 2, (rows, columns))))
            writer.add(f'model.layers.{i}.{name}.scale', torch.full((rows, columns // 128), 0.05))
        for p in ('input', 'post_attention'):
            writer.add(f'model.layers.{i}.{p}_layernorm.weight', torch.ones(wide))
    writer.add('model.norm.weight', torch.ones(wide))
    writer.add('model.embed_tokens.weight', torch.randn(config.vocab_size, wide) * 0.1)
    writer.finish(source)


def write_moe(source, path):
    """A random packed Qwen3-MoE checkpoint."""
    torch.manual_seed(0)
    config, writer = AutoConfig.from_pretrained(source), Writer(path)
    wide, narrow = config.hidden_size, config.moe_intermediate_size

    def ternary(name, rows, columns):
        writer.add(f'{name}.code', pack(torch.randint(-1, 2, (rows, columns))))
        writer.add(f'{name}.scale', torch.full((rows, columns // 128), 0.05))

    for i in range(config.num_hidden_layers):
        layer = f'model.layers.{i}'
        for p in 'qkvo':
            ternary(f'{layer}.self_attn.{p}_proj', wide, wide)
        for p in 'qk':
            writer.add(f'{layer}.self_attn.{p}_norm.weight', torch.ones(config.head_dim))
        for p in ('input', 'post_attention'):
            writer.add(f'{layer}.{p}_layernorm.weight', torch.ones(wide))
        writer.add(f'{layer}.mlp.gate.weight', torch.randn(config.num_experts, wide) * 0.1)
        for e in range(config.num_experts):
            ternary(f'{layer}.mlp.experts.{e}.gate_proj', narrow, wide)
            ternary(f'{layer}.mlp.experts.{e}.up_proj', narrow, wide)
            ternary(f'{layer}.mlp.experts.{e}.down_proj', wide, narrow)
    writer.add('model.norm.weight', torch.ones(wide))
    for name in ('model.embed_tokens', 'lm_head'):
        writer.add(f'{name}.weight', torch.randn(config.vocab_size, wide))
    writer.finish(source)


def test_finetune_moe(folder):
    write_moe(folder / 'moe', folder / 'moe-packed')
    common = dict(model=str(folder / 'moe-packed'), data=str(folder / 'sft.json'), checkpointing=True)
    one, _ = run(FINETUNE, output=str(folder / 'moe1'), **common)
    two, _ = run(FINETUNE, 2, output=str(folder / 'moe2'), **common)
    assert np.allclose(one, two, atol=0.05)
    a, b = Reader(folder / 'moe1/ternary'), Reader(folder / 'moe2/ternary')
    assert a.files.keys() == b.files.keys() == Reader(folder / 'moe-packed').files.keys()


@pytest.mark.parametrize('kind', ['llama', 'gemma', 'packed'])
def test_tied_embedding_norm(folder, kind):
    from duet.train import Config, Trainer
    if kind == 'packed':
        write_dense(folder / 'llama', folder / 'packed-tied')
        kind = 'packed-tied'
    cfg = Config(model=str(folder / kind), data=str(folder / 'train.bin'), output=str(folder / 'norm'),
                 batch_size=4, seq_len=32)
    trainer = Trainer(cfg)
    weight = trainer.model.model.embed_tokens.weight
    assert weight is trainer.model.lm_head.weight
    weight.grad = torch.zeros_like(weight)
    weight.grad[0, :2] = torch.tensor([3., 4.])
    assert trainer.norm().item() == 25


def test_reject_unconverted_model(folder):
    from transformers import AutoModelForCausalLM
    from duet.layer import CodeConfig
    from duet.model import build
    path = folder / 'unconverted'
    model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(folder / 'llama'))
    model.save_pretrained(path)
    with pytest.raises(ValueError, match='tools/convert.py'):
        build(path, CodeConfig(), train_embeddings=False, device='cpu')


def test_binary_checkpoint_codes(folder):
    from duet.checkpoint import save
    from duet.layer import CodeConfig, TernaryLinear, unpack
    from duet.model import build
    cfg = CodeConfig(binary=True)
    path = folder / 'binary'
    model, _, _ = build(folder / 'llama', cfg, device='cpu')
    save(model, path, folder / 'llama')
    loaded, _, _ = build(path, cfg, device='cpu')
    for layer in loaded.modules():
        if isinstance(layer, TernaryLinear):
            assert unpack(layer.codes[0], layer.out_features, layer.in_features).abs().eq(1).all()
    write_dense(folder / 'llama', folder / 'not-binary')
    with pytest.raises(ValueError, match='requires binary codes'):
        build(folder / 'not-binary', cfg, device='cpu')
