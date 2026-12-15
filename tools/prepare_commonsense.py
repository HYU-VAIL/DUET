"""Downloads Commonsense170K and the eight test sets of LLM-Adapters.

    python tools/prepare_commonsense.py data/commonsense

Writes train.json (170,300 rows), val.json (120 rows) and test/<task>.json.
"""
import json
import sys
from pathlib import Path
from urllib.request import urlopen

from datasets import Dataset

SOURCE = 'https://raw.githubusercontent.com/AGI-Edgerunners/LLM-Adapters/main'
TASKS = ('boolq', 'piqa', 'social_i_qa', 'hellaswag', 'winogrande', 'ARC-Challenge', 'ARC-Easy', 'openbookqa')


def prompt(instruction, context=''):
    user = instruction.strip() + (f'\n\nInput:\n{context.strip()}' if context else '')
    return ('<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n'
            f'<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n')


def main(output):
    output = Path(output)
    (output / 'test').mkdir(parents=True, exist_ok=True)
    rows = json.load(urlopen(f'{SOURCE}/ft-training_set/commonsense_170k.json'))
    split = Dataset.from_list(rows).train_test_split(test_size=120, shuffle=True, seed=42)
    for name, part in (('train', split['train']), ('val', split['test'])):
        out = [{'prompt': prompt(r['instruction'], r['input']), 'answer': f"{r['output'].strip()}<|im_end|>\n"}
               for r in part]
        (output / f'{name}.json').write_text(json.dumps(out, ensure_ascii=False))
        print(f'{name}: {len(out)} rows')
    for task in TASKS:
        (output / 'test' / f'{task}.json').write_bytes(urlopen(f'{SOURCE}/dataset/{task}/test.json').read())


if __name__ == '__main__':
    if len(sys.argv) != 2 or sys.argv[1].startswith('-'):
        sys.exit(__doc__)
    main(sys.argv[1])
