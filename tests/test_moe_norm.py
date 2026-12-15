"""Small checks for clipping statistics. The tests run on CPU with the Triton interpreter."""
import copy

import torch

from duet.layer import CodeConfig, StepState, TernaryLinear, Tokens
from duet.train import Trainer


def test_single_rank_probe_includes_second_expert():
    state = StepState()
    state.probing = True
    layer = TernaryLinear(128, 1, CodeConfig(), state, layer_ids=[1, 2], is_expert=True)
    # Default packed bytes are zero, so all code values are -1. Only the second expert has a nonzero gradient.
    experts = [0, 1]
    layer.absorb(torch.ones(2, 128), torch.tensor([[0.], [1.]]), layer.codes,
                 layer.positive_scales(experts), layer.index(experts), Tokens(experts, [1, 1]))
    torch.testing.assert_close(layer.probe_q, torch.tensor([0., 128.]))
    torch.testing.assert_close(layer.scales[1].grad, torch.tensor([[-128.]]))


def test_dense_probe_drops_raw_gradient():
    state = StepState()
    state.probing = True
    layer = TernaryLinear(128, 1, CodeConfig(), state)
    layer._probe(torch.ones(1, 1, 128), layer.codes, layer.positive_scales([0]), layer.index([0]))
    assert layer.probe_scale_grad is None
    assert layer.probe_scale_sq.item() == 128 ** 2


def test_sparse_expert_clip_after_resume():
    def make():
        state = StepState()
        state.step = 2
        return TernaryLinear(128, 1, CodeConfig(clip_steps=1), state, layer_ids=[1, 2], group=object())

    live, resumed = make(), make()
    live.steps = [1, 0]
    live.norm_avg.fill_(0.5)
    live.state.probe_square = torch.tensor(100.)
    resumed.load_state_dict(copy.deepcopy(live.state_dict()))
    for layer in (live, resumed):
        coef = layer._clip_experts(torch.tensor([4.]), [1])
        torch.testing.assert_close(coef, torch.tensor([0.255]))


def test_moe_norm_accumulates_dense_code_across_micro_batches():
    trainer = Trainer.__new__(Trainer)
    trainer.device = torch.device('cpu')
    trainer.state = StepState()
    trainer.state.micros = 2
    trainer.state.step = 2
    dense = TernaryLinear(128, 1, CodeConfig(clip_steps=1), trainer.state)
    trainer.shared = [dense]
    trainer.expert_slots = []
    trainer.expert_projections = []
    trainer.code_slots = [(dense, None)]
    for order in ((3., 4.), (4., 3.)):
        for trainer.state.micro, value in enumerate(order):
            g = torch.zeros(1, 1, 128)
            g[0, 0, 0] = value
            dense._fold(g, None, [0])
        torch.testing.assert_close(trainer.expert_norm(), torch.tensor(5.))


def test_last_pending_layer_resets_norm_each_step():
    trainer = Trainer.__new__(Trainer)
    trainer.device = torch.device('cpu')
    trainer.state = StepState()
    trainer.state.micros = 2
    trainer.others = []
    dense = TernaryLinear(128, 1, CodeConfig(clip_steps=0), trainer.state)
    trainer.loss = lambda batch, count: dense(batch['x']).sum()
    for step in (1, 2):
        trainer.state.step = step
        batches = []
        for value in (3., 4.):
            x = torch.zeros(1, 128)
            x[0, 0] = value
            batches.append({'labels': torch.zeros(1, 2, dtype=torch.long), 'x': x})
        trainer.backward(batches)
        torch.testing.assert_close(dense.code_norm_sq(), torch.tensor(25.))


def test_expert_accumulation_updates_average_once_per_step():
    state = StepState()
    state.micros = 2
    cfg = CodeConfig(clip_steps=1)
    layer = TernaryLinear(128, 1, cfg, state, layer_ids=[1, 2], is_expert=True)
    layer.probe_q.copy_(torch.tensor([9., 16.]))
    state.global_coef = torch.tensor(0.2)
    state.probe_square = torch.tensor(25.)
    for state.micro, square in enumerate([9., 16.]):
        coef = layer._clip_experts(torch.tensor([square]), [state.micro])
        torch.testing.assert_close(coef, torch.tensor([0.2]))
        assert layer.norm_avg.item() == 0
    layer.close_window()
    torch.testing.assert_close(layer.norm_avg, torch.tensor(1.))

    state.step = 2
    for state.micro, square in enumerate([9., 16.]):
        coef = layer._clip_experts(torch.tensor([square]), [state.micro])
        torch.testing.assert_close(coef, torch.tensor([cfg.clip_factor / (2 * square) ** 0.5]))
    layer.close_window()
    torch.testing.assert_close(layer.norm_avg, torch.tensor(cfg.clip_beta + (1 - cfg.clip_beta) * cfg.clip_factor))
    assert layer.clipped_sq.item() == 0
