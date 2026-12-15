"""Turns a packed ternary checkpoint into a standard BF16 Hugging Face checkpoint.

    python tools/unpack.py runs/14b/ternary runs/14b/hf

The result loads with AutoModelForCausalLM.from_pretrained. No GPU is needed.
"""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from duet.checkpoint import Reader, Writer, copy_side_files  # noqa: E402
from duet.layer import unpack  # noqa: E402


def main(source, output):
    reader, writer = Reader(source), Writer(output, prefix='model', limit=5 * 10 ** 9)
    for key in sorted(reader.files):
        if key.endswith('.code'):
            layer = key.removesuffix('.code')
            scale = reader.get(f'{layer}.scale').to(torch.bfloat16)
            rows, groups = scale.shape
            code = unpack(reader.get(key), rows, groups * 128)
            writer.add(f'{layer}.weight', code.to(torch.bfloat16) * scale.repeat_interleave(128, 1))
        elif not key.endswith('.scale'):
            writer.add(key, reader.get(key))
    writer.flush()
    index = {'metadata': {}, 'weight_map': writer.files}
    (writer.path / 'model.safetensors.index.json').write_text(json.dumps(index, indent=1))
    copy_side_files(reader.path, writer.path)


if __name__ == '__main__':
    if len(sys.argv) != 3 or sys.argv[1].startswith('-'):
        sys.exit(__doc__)
    main(*sys.argv[1:])
