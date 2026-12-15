"""Accuracy on the eight commonsense tasks, from generated answers.

    python tools/evaluate.py runs/14b/ternary --data data/commonsense/test
    torchrun --nproc_per_node 4 tools/evaluate.py ...          (one model per GPU, each takes part of the batches)
    python tools/evaluate.py runs/14b/hf --device-map auto --threads 4

A packed checkpoint is evaluated straight from its codes (duet/inference.py); a standard Hugging Face checkpoint (see
unpack.py) is evaluated in BF16. With --exact, the packed model gives the same outputs as the unpacked one, bit for
bit (slower; the weights still stay packed in memory).

With --device-map auto, one model is split over all visible GPUs, and --threads lets several batches pass through the
GPUs at the same time. The batches and the results stay the same.
"""
import argparse
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import torch.distributed as dist
from prepare_commonsense import prompt
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from duet.checkpoint import is_packed, local  # noqa: E402
from duet.inference import load  # noqa: E402

ANSWERS = {
    'boolq': 'true|false',
    'piqa': 'solution[12]',
    'social_i_qa': 'answer[1-5]',
    'hellaswag': 'ending[1-4]',
    'winogrande': 'option[12]',
    'ARC-Challenge': 'answer[1-5]',
    'ARC-Easy': 'answer[1-5]',
    'openbookqa': 'answer[1-5]',
}


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('model')
    parser.add_argument('--data', type=Path, default='data/commonsense/test')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--device-map', default='', help="'auto' splits one model over all visible GPUs")
    parser.add_argument('--exact', action='store_true', help='packed model: the same outputs as the unpacked model')
    parser.add_argument('--threads', type=int, default=1, help='batches in flight at once (with --device-map auto)')
    args = parser.parse_args()
    rank, world = int(os.environ.get('RANK', 0)), int(os.environ.get('WORLD_SIZE', 1))
    if world > 1:
        dist.init_process_group('gloo')
    device = f"cuda:{os.environ.get('LOCAL_RANK', 0)}" if torch.cuda.is_available() else 'cpu'
    if torch.cuda.is_available():
        torch.cuda.set_device(device)

    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side='left')
    if is_packed(local(args.model)):
        if args.threads > 1 or args.device_map:
            raise SystemExit('a packed model runs on one GPU per process; use torchrun instead of --threads')
        model = load(args.model, device, exact=args.exact)
    else:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                                     device_map=args.device_map or device).eval()
    # Match evaluation after training. Qwen's chat generation config adds a second stop token.
    generation = GenerationConfig(num_beams=4, do_sample=False, max_new_tokens=32, use_cache=True,
                                  eos_token_id=model.config.eos_token_id, pad_token_id=tokenizer.pad_token_id)

    def score(part, pattern):
        inputs = tokenizer([prompt(r['instruction'], r.get('input')) for r in part], return_tensors='pt', padding=True)
        out = model.generate(**inputs.to(model.device), generation_config=generation)
        texts = tokenizer.batch_decode(out[:, inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        found = [re.search(pattern, text) for text in texts]
        return sum(f is not None and f[0] == r['answer'] for f, r in zip(found, part))

    scores = []
    for task, pattern in ANSWERS.items():
        rows = json.loads((args.data / f'{task}.json').read_text())
        parts = [rows[a:a + args.batch_size] for a in range(rank * args.batch_size, len(rows), world * args.batch_size)]
        if args.threads > 1 and len(parts) > 1:
            correct = score(parts[0], pattern)              # the first call initializes the kernels
            with ThreadPoolExecutor(args.threads) as pool:
                correct += sum(pool.map(score, parts[1:], [pattern] * (len(parts) - 1)))
        else:
            correct = sum(score(part, pattern) for part in parts)
        if world > 1:
            count = torch.tensor(correct)
            dist.all_reduce(count)
            correct = int(count)
        scores.append(100 * correct / len(rows))
        if rank == 0:
            print(f'{task:14s} {scores[-1]:6.2f}', flush=True)
    if rank == 0:
        print(f"{'average':14s} {sum(scores) / len(scores):6.2f}")


if __name__ == '__main__':
    main()
