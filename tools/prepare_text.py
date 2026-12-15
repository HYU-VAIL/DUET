"""Downloads web text and tokenizes it for training.

    python tools/prepare_text.py data/c4 --files 20
    python tools/prepare_text.py data/c4-gemma --files 139 --tokenizer google/gemma-3-1b-pt
    python tools/prepare_text.py data/ultrafineweb --source ultrafineweb --files 23 \\
        --tokenizer meta-llama/Llama-3.2-1B --row 1024

Writes train.bin and val.bin, each with a .json that describes it. By default, the documents are joined by end-of-text
tokens. With --row, every row holds one document, cut or padded to that many tokens.
"""
import argparse
import functools
import json
from pathlib import Path

import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer

load_tokenizer = functools.cache(AutoTokenizer.from_pretrained)


def encode(batch, column, name, row):
    tokenizer = load_tokenizer(name)        # loaded in every worker, because a copied T5 tokenizer breaks ties differently
    if row:
        return {'ids': tokenizer(batch[column], add_special_tokens=False, truncation=True, max_length=row)['input_ids']}
    ids = tokenizer(batch[column], add_special_tokens=False)['input_ids']
    return {'ids': [x + [tokenizer.eos_token_id] for x in ids]}


def write(documents, path, args):
    tokenizer = load_tokenizer(args.tokenizer)
    dtype = np.uint16 if len(tokenizer) < 65536 else np.uint32
    pad = None
    if args.row:
        pad = tokenizer.eos_token_id if tokenizer.pad_token_id is None else tokenizer.pad_token_id
    column = 'text' if args.source == 'c4' else 'content'
    documents = documents.map(encode, batched=True, num_proc=args.workers, remove_columns=documents.column_names,
                              fn_kwargs=dict(column=column, name=args.tokenizer, row=args.row))
    total = 0
    with open(path, 'wb') as f:
        for batch in documents.with_format('numpy').iter(10000):
            rows = list(batch['ids'])
            if args.row:
                rows = [np.pad(x, (0, args.row - len(x)), constant_values=pad) for x in rows]
            tokens = np.concatenate(rows).astype(dtype)
            tokens.tofile(f)
            total += len(tokens)
    path.with_suffix('.json').write_text(json.dumps({'dtype': np.dtype(dtype).name, 'row': args.row, 'pad': pad}))
    print(f'{path}: {total:,} tokens')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('output', type=Path)
    parser.add_argument('--source', choices=['c4', 'ultrafineweb'], default='c4')
    parser.add_argument('--files', type=int, default=20, help='number of training files (C4 has 1,024, Ultra-FineWeb 2,048)')
    parser.add_argument('--tokenizer', default='google-t5/t5-base')
    parser.add_argument('--row', type=int, default=0, help='tokens per document (default: join the documents)')
    parser.add_argument('--workers', type=int, default=16)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    def load(name, files):
        return load_dataset(name, data_files=files, split='train', verification_mode='no_checks')

    if args.source == 'c4':
        train = load('allenai/c4', [f'en/c4-train.{i:05d}-of-01024.json.gz' for i in range(args.files)])
        val = load('allenai/c4', ['en/c4-validation.00000-of-00008.json.gz']).select(range(5000))
    else:
        files = [f'data/ultrafineweb_en/ultrafineweb-en-part-{i + 1:04d}-of-2048.parquet' for i in range(args.files)]
        data = load('openbmb/Ultra-FineWeb', files)
        val, train = data.select(range(4000)), data.select(range(4000, len(data)))
    write(val, args.output / 'val.bin', args)
    write(train, args.output / 'train.bin', args)


if __name__ == '__main__':
    main()
