import ast
from pathlib import Path

import pytest
import torch

from duet.data import Conversations
from duet.layer import CodeConfig, StepState, TernaryLinear


def test_standalone_package():
    root = Path(__file__).resolve().parents[1]
    assert not (root / 'src').exists()
    for folder in ('duet', 'tools'):
        for path in (root / folder).rglob('*.py'):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.Import):
                    assert all(item.name.split('.')[0] != 'src' for item in node.names), path
                if isinstance(node, ast.ImportFrom):
                    assert (node.module or '').split('.')[0] != 'src', path


def test_first_batch_order_and_tail():
    data = Conversations.__new__(Conversations)
    data.rows = list(range(148690))
    data.keep_full_batches(128)
    assert len(data) == 148608
    assert data.order(0, 0)[:8] == [64556, 15902, 28915, 131763, 18683, 88396, 71137, 125823]
    with pytest.raises(ValueError, match='Cannot form'):
        data.keep_full_batches(148609)


def test_budget_draws_are_per_matrix_and_step():
    layer = TernaryLinear(128, 12, CodeConfig(), StepState(), layer_ids=[13, 21])
    layer.steps[:] = [1, 3]
    expected = []
    for j in (1, 0):
        seed = ((layer.layer_ids[j] * 2654435761 + layer.steps[j]) * 31 + 1) & ((1 << 63) - 1)
        assert layer._seed(j, 63) == seed
        expected.append(torch.rand(12, generator=torch.Generator().manual_seed(seed)))
    assert torch.equal(layer._draws([1, 0], torch.device('cpu')), torch.stack(expected))
