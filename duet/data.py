"""Training data. Both datasets return the rows of one micro-batch as a dictionary of tensors."""
import json
from pathlib import Path

import numpy as np
import torch


class Conversations:
    """A JSON list of {"prompt", "answer"}. Only the answer and the end-of-text token are trained."""

    def __init__(self, path, tokenizer, seq_len):
        rows = json.loads(Path(path).read_text())
        self.pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        self.rows = []
        for a in range(0, len(rows), 1000):
            part = rows[a:a + 1000]
            text = [r['prompt'] + r['answer'] + tokenizer.eos_token for r in part]
            tokens = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
            for r, ids, offsets in zip(part, tokens['input_ids'], tokens['offset_mapping']):
                start = len(r['prompt'])
                labels = [t if e > s >= start else -100 for t, (s, e) in zip(ids, offsets)][:seq_len]
                if any(t != -100 for t in labels):
                    self.rows.append((np.array(ids[:seq_len], np.int32), np.array(labels, np.int32)))

    def __len__(self):
        return len(self.rows)

    def keep_full_batches(self, batch_size):
        """Trim once before shuffling so the same seed selects the same examples."""
        if batch_size < 1 or len(self) < batch_size:
            raise ValueError(f'Cannot form a training batch of {batch_size} from {len(self)} conversations')
        del self.rows[len(self) // batch_size * batch_size:]

    def order(self, epoch, seed):
        return torch.randperm(len(self), generator=torch.Generator().manual_seed(seed + epoch)).tolist()

    def batch(self, indices):
        rows = [self.rows[i] for i in indices]
        length = -(-max(len(ids) for ids, _ in rows) // 8) * 8
        out = {'input_ids': torch.full((len(rows), length), self.pad), 'labels': torch.full((len(rows), length), -100),
               'attention_mask': torch.zeros(len(rows), length, dtype=torch.long)}
        for k, (ids, labels) in enumerate(rows):
            n = len(ids)
            out['input_ids'][k, :n] = torch.from_numpy(ids)
            out['labels'][k, :n] = torch.from_numpy(labels)
            out['attention_mask'][k, :n] = 1
        return out


class TokenFile:
    """Tokens written by tools/prepare_text.py, cut into rows of `seq_len`.

    The file holds either documents joined by end-of-text tokens, which are read in order, or one document per row with
    padding, which are shuffled. The padding is trained as well.
    """

    def __init__(self, path, seq_len):
        info = json.loads(Path(path).with_suffix('.json').read_text())
        self.tokens, self.seq_len, self.pad = np.memmap(path, dtype=info['dtype'], mode='r'), seq_len, info['pad']
        if self.pad is not None and info['row'] != seq_len:
            raise ValueError(f"{path} has rows of {info['row']} tokens, but seq_len is {seq_len}")

    def __len__(self):
        return len(self.tokens) // self.seq_len

    def order(self, epoch, seed):
        return range(len(self)) if self.pad is None else np.random.default_rng(seed + epoch).permutation(len(self))

    def batch(self, indices):
        rows = [self.tokens[i * self.seq_len:(i + 1) * self.seq_len].astype(np.int64) for i in map(int, indices)]
        ids = torch.from_numpy(np.stack(rows))
        out = {'input_ids': ids, 'labels': ids}
        if self.pad is not None:
            out['attention_mask'] = (ids != self.pad).long()
        return out


def load(path, tokenizer, seq_len):
    return Conversations(path, tokenizer, seq_len) if str(path).endswith('.json') else TokenFile(path, seq_len)
