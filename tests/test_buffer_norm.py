import torch

from duet.layer import CodeConfig, StepState, TernaryLinear
from duet.train import Trainer


def test_buffer_norm_reads_current_gradient_before_settle():
    trainer = Trainer.__new__(Trainer)
    trainer.device = torch.device('cpu')
    trainer.state = StepState()
    layer = TernaryLinear(128, 1, CodeConfig(accumulation='buffer'), trainer.state)
    trainer.layers = trainer.norm_order = [layer]
    trainer.buffered = True
    trainer.accumulate = 2
    layer.norm_sq.fill_(49)
    for i, value in enumerate((3., 4.)):
        gradient = torch.zeros(1, 1, 128)
        gradient[0, 0, i] = value
        layer.receive(gradient, torch.zeros(1, 1, 1), None, [0])
    assert trainer.norm().item() == 25
