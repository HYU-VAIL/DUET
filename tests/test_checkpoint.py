import pytest
import torch

from duet.checkpoint import Reader, Writer


@pytest.mark.parametrize('prefix', ['ternary', 'ternary-rank0'])
def test_single_file_replaces_sharded_index(tmp_path, prefix):
    source, out = tmp_path / 'source', tmp_path / 'out'
    source.mkdir()
    writer = Writer(out, limit=4)
    writer.add('weight', torch.tensor([1.]))
    writer.add('old', torch.tensor([2.]))
    writer.finish(source)
    assert Reader(out).get('weight').item() == 1

    writer = Writer(out, prefix=prefix)
    writer.add('weight', torch.tensor([9.]))
    writer.finish(source)
    current = Reader(out)
    assert current.get('weight').item() == 9
    assert 'old' not in current
