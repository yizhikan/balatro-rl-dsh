"""Isolated CPU regressions for the candidate-conditioned card-Joker graph."""

from __future__ import annotations

import inspect

import pytest
import torch

from prnt.env import (
    ACTION_DIM,
    D_GLOBAL,
    D_PREVIEW,
    D_TOKEN,
    MAX_TOKENS,
    NUM_SUBSETS,
)
from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat
from prnt.ppo import build_muon_adamw_optimizers


SMALL = dict(
    d_model=32,
    n_layers=1,
    n_heads=4,
    d_ff=64,
    d_subset=16,
    num_value_bins=8,
    value_min=-0.5,
    value_max=9.0,
)


def _model_inputs() -> tuple[torch.Tensor, ...]:
    g = torch.zeros(2, D_GLOBAL)
    g[:, 1] = 1.0
    valid = torch.zeros(2, MAX_TOKENS, dtype=torch.bool)
    valid[:, :10] = True
    valid[:, 16:18] = True
    kind = torch.zeros(2, MAX_TOKENS, dtype=torch.long)
    kind[:, 16:18] = 2
    center = torch.zeros(2, MAX_TOKENS, dtype=torch.long)
    slot = torch.zeros(2, MAX_TOKENS, dtype=torch.long)
    feats = torch.randn(2, MAX_TOKENS, D_TOKEN) * 0.1
    previews = torch.randn(2, NUM_SUBSETS, D_PREVIEW) * 0.1
    mask = torch.zeros(2, ACTION_DIM, dtype=torch.bool)
    mask[:, :12] = True
    return g, valid, kind, center, slot, feats, previews, mask


def test_card_joker_graph_disabled_budget_and_adam_only() -> None:
    torch.manual_seed(8101)
    base = BalatroEntityNet(ModelConfig(**SMALL))
    assert not any(
        name.startswith("play_card_joker_graph_")
        for name, _ in base.named_parameters()
    )

    adapted = BalatroEntityNet(
        ModelConfig(**SMALL, play_card_joker_graph_dim=16)
    )
    keys = {
        name
        for name in adapted.state_dict()
        if name.startswith("play_card_joker_graph_")
    }
    assert keys == {
        "play_card_joker_graph_node_norm.weight",
        "play_card_joker_graph_node_norm.bias",
        "play_card_joker_graph_query.weight",
        "play_card_joker_graph_query.bias",
        "play_card_joker_graph_key.weight",
        "play_card_joker_graph_key.bias",
        "play_card_joker_graph_value.weight",
        "play_card_joker_graph_value.bias",
        "play_card_joker_graph_merge.weight",
        "play_card_joker_graph_merge.bias",
        "play_card_joker_graph_score.0.weight",
        "play_card_joker_graph_score.0.bias",
        "play_card_joker_graph_score.2.weight",
        "play_card_joker_graph_score.2.bias",
    }
    # ds=16,d=32, hidden=8: LN 64 + Q 272 + K/V 1056 +
    # merge 784 + score 136+9 = 2321.
    assert sum(
        p.numel()
        for name, p in adapted.named_parameters()
        if name.startswith("play_card_joker_graph_")
    ) == 2321
    assert torch.count_nonzero(
        adapted.play_card_joker_graph_score[-1].weight
    ) == 0
    assert torch.count_nonzero(
        adapted.play_card_joker_graph_score[-1].bias
    ) == 0

    muon, adamw = build_muon_adamw_optimizers(adapted)
    branch_ids = {
        id(p)
        for name, p in adapted.named_parameters()
        if name.startswith("play_card_joker_graph_")
    }
    muon_ids = {id(p) for group in muon.param_groups for p in group["params"]}
    adam_ids = {id(p) for group in adamw.param_groups for p in group["params"]}
    assert branch_ids <= adam_ids
    assert branch_ids.isdisjoint(muon_ids)

    with pytest.raises(ValueError, match="must equal d_subset"):
        BalatroEntityNet(ModelConfig(**SMALL, play_card_joker_graph_dim=32))


def test_card_joker_graph_preserves_parent_at_zero_output() -> None:
    torch.manual_seed(8102)
    base = BalatroEntityNet(ModelConfig(**SMALL)).eval()
    adapted = BalatroEntityNet(
        ModelConfig(**SMALL, play_card_joker_graph_dim=16)
    ).eval()
    load_state_dict_compat(adapted, base.state_dict())
    inputs = _model_inputs()
    with torch.inference_mode():
        expected = base(*inputs, None)
        actual = adapted(*inputs, None)
    assert len(expected) == len(actual) == 7
    for left, right in zip(expected, actual):
        assert torch.equal(left, right)


def test_card_joker_graph_masks_invalid_and_requires_real_joker_kind() -> None:
    torch.manual_seed(8103)
    model = BalatroEntityNet(
        ModelConfig(**SMALL, play_card_joker_graph_dim=16)
    ).eval()
    d = model.cfg.d_model
    play_h = torch.randn(3, 12, 16)
    valid = torch.zeros(3, 12, dtype=torch.bool)
    valid[0, :5] = True
    valid[1, :5] = True
    # Row 2 intentionally has no legal action.
    play_h[2] = float("nan")
    play_h[2, 6:] = float("nan")

    ent = torch.randn(3, MAX_TOKENS, d)
    tok_valid = torch.zeros(3, MAX_TOKENS, dtype=torch.bool)
    tok_valid[0, 16:18] = True
    # Row 1 has valid token slots but not real Joker kind.
    tok_valid[1, 16:18] = True
    tok_kind = torch.zeros(3, MAX_TOKENS, dtype=torch.long)
    tok_kind[0, 16:18] = 2
    tok_kind[1, 16:18] = 1
    ent[0, 18] = float("nan")

    with torch.no_grad():
        model.play_card_joker_graph_score[-1].weight.fill_(0.01)
        model.play_card_joker_graph_score[-1].bias.fill_(0.002)
        residual = model._play_card_joker_graph_residual(
            play_h, ent, tok_valid, tok_kind, valid
        )
    assert torch.isfinite(residual).all()
    assert torch.count_nonzero(residual[~valid]) == 0
    # No real Joker in row 1 and no legal action in row 2 => exact zero.
    assert torch.count_nonzero(residual[1]) == 0
    assert torch.count_nonzero(residual[2]) == 0


def test_card_joker_graph_sensitivity_privacy_and_gradients() -> None:
    torch.manual_seed(8104)
    model = BalatroEntityNet(
        ModelConfig(**SMALL, play_card_joker_graph_dim=16)
    ).train()
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith("play_card_joker_graph_"))

    d = model.cfg.d_model
    play_h = torch.randn(2, 12, 16)
    valid = torch.zeros(2, 12, dtype=torch.bool)
    valid[0, :8] = True
    valid[1, 2:9] = True
    ent = torch.randn(2, MAX_TOKENS, d)
    tok_valid = torch.zeros(2, MAX_TOKENS, dtype=torch.bool)
    tok_valid[:, 16:19] = True
    tok_kind = torch.zeros(2, MAX_TOKENS, dtype=torch.long)
    tok_kind[:, 16:19] = 2

    zero = model._play_card_joker_graph_residual(
        play_h, ent, tok_valid, tok_kind, valid
    )
    assert torch.count_nonzero(zero) == 0
    zero.sum().backward()
    assert model.play_card_joker_graph_score[-1].weight.grad is not None
    assert torch.count_nonzero(
        model.play_card_joker_graph_score[-1].weight.grad
    ) > 0

    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        model.play_card_joker_graph_score[-1].weight.fill_(0.01)
        model.play_card_joker_graph_score[-1].bias.fill_(0.002)
    residual = model._play_card_joker_graph_residual(
        play_h, ent, tok_valid, tok_kind, valid
    )
    assert torch.isfinite(residual).all()
    assert torch.count_nonzero(residual[~valid]) == 0

    changed_joker = ent.clone()
    changed_joker[:, 16] += 3.0
    residual_changed = model._play_card_joker_graph_residual(
        play_h, changed_joker, tok_valid, tok_kind, valid
    )
    assert not torch.equal(residual, residual_changed)

    # Tokens outside the fixed Joker zone cannot influence this branch.
    changed_non_joker = ent.clone()
    changed_non_joker[:, 0] += 5.0
    changed_non_joker[:, 28] += 5.0
    residual_non_joker = model._play_card_joker_graph_residual(
        play_h, changed_non_joker, tok_valid, tok_kind, valid
    )
    assert torch.equal(residual, residual_non_joker)

    residual.square().mean().backward()
    core_prefixes = (
        "play_card_joker_graph_query.",
        "play_card_joker_graph_key.",
        "play_card_joker_graph_value.",
        "play_card_joker_graph_merge.",
        "play_card_joker_graph_score.",
    )
    for name, parameter in model.named_parameters():
        if not name.startswith("play_card_joker_graph_"):
            continue
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        if name.startswith(core_prefixes):
            assert torch.count_nonzero(parameter.grad) > 0, name

    source = inspect.getsource(
        BalatroEntityNet._play_card_joker_graph_residual
    )
    forbidden = ("priv_feats", "cls_priv", "v_tac", "v_mac", "aux_head")
    assert all(token not in source for token in forbidden)
