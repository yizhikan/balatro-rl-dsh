from __future__ import annotations

import torch


def test_swiglu_residual_default_off_budget_and_adam_only() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig
    from prnt.ppo import build_muon_adamw_optimizers
    from prnt.train import _zero_init_resume_upgrades

    common = dict(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        d_subset=16,
        num_value_bins=8,
    )
    disabled = BalatroEntityNet(ModelConfig(**common))
    assert not any("swiglu_residual_" in key for key in disabled.state_dict())

    torch.manual_seed(710)
    model = BalatroEntityNet(ModelConfig(**common, swiglu_residual_dim=8))
    names = [
        name
        for name, _ in model.named_parameters()
        if name.startswith("swiglu_residual_")
    ]
    assert set(names) == {
        "swiglu_residual_gate.weight",
        "swiglu_residual_norm.weight",
        "swiglu_residual_norm.bias",
        "swiglu_residual_out.weight",
        "swiglu_residual_out.bias",
        "swiglu_residual_value.weight",
    }
    # norm(64) + gate(32*8) + value(32*8) + out(8*32+32) = 864.
    assert sum(model.get_parameter(name).numel() for name in names) == 864
    assert torch.count_nonzero(model.swiglu_residual_out.weight) == 0
    assert torch.count_nonzero(model.swiglu_residual_out.bias) == 0

    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith("swiglu_residual_"))
    muon, adam = build_muon_adamw_optimizers(model)
    assert not any(
        parameter.requires_grad
        for group in muon.param_groups
        for parameter in group["params"]
    )
    assert len(adam.param_groups[0]["params"]) == 6

    current = ModelConfig(**common, swiglu_residual_dim=8)
    mismatch = {"swiglu_residual_dim": (0, 8)}
    upgraded = _zero_init_resume_upgrades(
        {"swiglu_residual_dim": 0}, current, mismatch
    )
    assert upgraded == {"swiglu_residual_dim": (0, 8)}
    assert mismatch == {}


def test_swiglu_residual_zero_init_preserves_all_parent_outputs() -> None:
    from prnt.env import (
        ACTION_DIM,
        D_GLOBAL,
        D_PREVIEW,
        D_TOKEN,
        MAX_TOKENS,
        NUM_SUBSETS,
    )
    from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat

    torch.manual_seed(711)
    common = dict(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        d_subset=16,
        num_value_bins=8,
        value_min=-0.5,
        value_max=9.0,
    )
    base = BalatroEntityNet(ModelConfig(**common)).eval()
    adapted = BalatroEntityNet(
        ModelConfig(**common, swiglu_residual_dim=8)
    ).eval()
    patched = load_state_dict_compat(adapted, base.state_dict())
    assert len(patched) == 6
    assert all(name.startswith("swiglu_residual_") for name in patched)

    b = 2
    g = torch.zeros(b, D_GLOBAL)
    g[:, 1] = 1.0
    valid = torch.zeros(b, MAX_TOKENS, dtype=torch.bool)
    valid[:, :10] = True
    valid[1, 7:10] = False
    kind = torch.zeros(b, MAX_TOKENS, dtype=torch.long)
    center = torch.zeros(b, MAX_TOKENS, dtype=torch.long)
    slot = torch.zeros(b, MAX_TOKENS, dtype=torch.long)
    feats = torch.randn(b, MAX_TOKENS, D_TOKEN) * 0.1
    previews = torch.randn(b, NUM_SUBSETS, D_PREVIEW) * 0.1
    mask = torch.ones(b, ACTION_DIM, dtype=torch.bool)
    mask[0, 50] = False
    with torch.inference_mode():
        expected = base(g, valid, kind, center, slot, feats, previews, mask, None)
        actual = adapted(g, valid, kind, center, slot, feats, previews, mask, None)
    assert len(actual) == len(expected) == 7
    assert all(torch.equal(a, e) for a, e in zip(actual, expected, strict=True))


def test_swiglu_residual_masks_nan_and_empty_batches() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig

    torch.manual_seed(712)
    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            swiglu_residual_dim=8,
        )
    ).eval()
    x = torch.randn(2, 5, 32)
    valid = torch.tensor(
        [[True, True, True, False, False], [True, True, False, False, False]]
    )
    with torch.no_grad():
        zero = model._swiglu_residual_delta(x, valid)
    assert torch.equal(zero, torch.zeros_like(zero))

    with torch.no_grad():
        model.swiglu_residual_out.weight.fill_(0.03)
        model.swiglu_residual_out.bias.fill_(0.02)
    poisoned = x.clone()
    poisoned[~valid] = float("nan")
    clean_delta = model._swiglu_residual_delta(x, valid)
    poisoned_delta = model._swiglu_residual_delta(poisoned, valid)
    assert torch.isfinite(poisoned_delta).all()
    assert torch.equal(clean_delta, poisoned_delta)
    assert torch.count_nonzero(poisoned_delta[~valid]) == 0
    assert torch.count_nonzero(clean_delta[valid]) > 0

    empty = model._swiglu_residual_delta(poisoned, torch.zeros_like(valid))
    assert torch.isfinite(empty).all()
    assert torch.equal(empty, torch.zeros_like(empty))


def test_swiglu_residual_gradients_open_after_zero_output() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig

    torch.manual_seed(713)
    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            swiglu_residual_dim=8,
        )
    )
    x = torch.randn(3, 6, 32)
    valid = torch.tensor(
        [
            [True, True, True, True, False, False],
            [True, True, False, False, False, False],
            [True, True, True, True, True, True],
        ]
    )
    first = model._swiglu_residual_delta(x, valid)
    first[valid].sum().backward()
    assert torch.count_nonzero(model.swiglu_residual_out.weight.grad) > 0
    assert torch.count_nonzero(model.swiglu_residual_out.bias.grad) > 0
    assert torch.count_nonzero(model.swiglu_residual_gate.weight.grad) == 0
    assert torch.count_nonzero(model.swiglu_residual_value.weight.grad) == 0
    assert torch.count_nonzero(model.swiglu_residual_norm.weight.grad) == 0
    assert torch.count_nonzero(model.swiglu_residual_norm.bias.grad) == 0

    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        model.swiglu_residual_out.weight.fill_(0.03)
        model.swiglu_residual_out.bias.fill_(0.02)
    second = model._swiglu_residual_delta(x, valid)
    assert torch.isfinite(second).all()
    second[valid].sum().backward()
    for name, parameter in model.named_parameters():
        if name.startswith("swiglu_residual_"):
            assert parameter.grad is not None, name
            assert torch.isfinite(parameter.grad).all(), name
            assert torch.count_nonzero(parameter.grad) > 0, name


def test_swiglu_residual_changes_trunk_outputs_finitely() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig

    torch.manual_seed(714)
    model = BalatroEntityNet(
        ModelConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            d_subset=16,
            num_value_bins=8,
            swiglu_residual_dim=8,
        )
    ).eval()
    x = torch.randn(2, 5, 32)
    valid = torch.ones(2, 5, dtype=torch.bool)
    with torch.no_grad():
        model.swiglu_residual_out.weight.fill_(0.03)
        model.swiglu_residual_out.bias.fill_(0.02)
        delta = model._swiglu_residual_delta(x, valid)
    assert torch.isfinite(delta).all()
    assert torch.count_nonzero(delta) > 0
    assert not torch.equal(delta[0], delta[1])
