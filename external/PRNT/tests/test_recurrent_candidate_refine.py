from __future__ import annotations

import pytest
import torch

from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat
from prnt.ppo import build_muon_adamw_optimizers
from prnt.train import _zero_init_resume_upgrades


COMMON = dict(
    d_model=32,
    n_layers=1,
    n_heads=4,
    d_ff=64,
    d_subset=16,
    num_value_bins=8,
)


def _model_inputs():
    from prnt.env import (
        ACTION_DIM,
        D_GLOBAL,
        D_PREVIEW,
        D_TOKEN,
        MAX_TOKENS,
        NUM_SUBSETS,
    )

    g = torch.zeros(1, D_GLOBAL)
    g[0, 1] = 1.0
    valid = torch.zeros(1, MAX_TOKENS, dtype=torch.bool)
    valid[:, :10] = True
    kind = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    center = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    slot = torch.zeros(1, MAX_TOKENS, dtype=torch.long)
    feats = torch.randn(1, MAX_TOKENS, D_TOKEN) * 0.1
    previews = torch.randn(1, NUM_SUBSETS, D_PREVIEW)
    mask = torch.ones(1, ACTION_DIM, dtype=torch.bool)
    return g, valid, kind, center, slot, feats, previews, mask, None


def test_recurrent_refine_default_off_budget_and_adam_only() -> None:
    torch.manual_seed(20261301)
    base = BalatroEntityNet(ModelConfig(**COMMON))
    assert not any(
        name.startswith("play_recurrent_refine_")
        for name, _ in base.named_parameters()
    )

    adapted = BalatroEntityNet(
        ModelConfig(**COMMON, play_recurrent_refine_dim=8)
    )
    added = {
        name: parameter
        for name, parameter in adapted.named_parameters()
        if name.startswith("play_recurrent_refine_")
    }
    assert set(added) == {
        "play_recurrent_refine_input_proj.weight",
        "play_recurrent_refine_input_proj.bias",
        "play_recurrent_refine_cls_proj.weight",
        "play_recurrent_refine_cls_proj.bias",
        "play_recurrent_refine_fuse.weight",
        "play_recurrent_refine_fuse.bias",
        "play_recurrent_refine_gru.weight_ih",
        "play_recurrent_refine_gru.weight_hh",
        "play_recurrent_refine_gru.bias_ih",
        "play_recurrent_refine_gru.bias_hh",
        "play_recurrent_refine_out.0.weight",
        "play_recurrent_refine_out.0.bias",
        "play_recurrent_refine_out.2.weight",
        "play_recurrent_refine_out.2.bias",
    }
    assert sum(p.numel() for p in added.values()) == 1113
    assert torch.count_nonzero(adapted.play_recurrent_refine_out[-1].weight) == 0
    assert torch.count_nonzero(adapted.play_recurrent_refine_out[-1].bias) == 0

    muon, adamw = build_muon_adamw_optimizers(adapted)
    prefix_ids = {id(p) for p in added.values()}
    adam_ids = {
        id(p) for group in adamw.param_groups for p in group["params"]
    }
    muon_ids = {
        id(p) for group in muon.param_groups for p in group["params"]
    }
    assert prefix_ids <= adam_ids
    assert prefix_ids.isdisjoint(muon_ids)

    with pytest.raises(ValueError, match="non-negative"):
        BalatroEntityNet(
            ModelConfig(**COMMON, play_recurrent_refine_dim=-1)
        )
    current = ModelConfig(**COMMON, play_recurrent_refine_dim=8)
    mismatch = {"play_recurrent_refine_dim": (0, 8)}
    upgraded = _zero_init_resume_upgrades(
        {"play_recurrent_refine_dim": 0}, current, mismatch
    )
    assert upgraded == {"play_recurrent_refine_dim": (0, 8)}
    assert mismatch == {}


def test_recurrent_refine_preserves_all_parent_outputs() -> None:
    torch.manual_seed(20261302)
    base = BalatroEntityNet(ModelConfig(**COMMON)).eval()
    adapted = BalatroEntityNet(
        ModelConfig(**COMMON, play_recurrent_refine_dim=8)
    ).eval()
    load_state_dict_compat(adapted, base.state_dict())
    args = _model_inputs()
    with torch.inference_mode():
        expected = base(*args)
        actual = adapted(*args)
    assert len(actual) == 7
    for left, right in zip(expected, actual):
        assert torch.equal(left, right)


def test_recurrent_refine_masks_nan_and_empty_candidates() -> None:
    torch.manual_seed(20261303)
    model = BalatroEntityNet(
        ModelConfig(**COMMON, play_recurrent_refine_dim=8)
    ).eval()
    play_h = torch.randn(2, 12, 16)
    valid = torch.zeros(2, 12, dtype=torch.bool)
    valid[0, :5] = True
    play_h[1] = float("nan")
    play_h[0, 5:] = float("nan")
    cls_context = torch.randn(2, 16)
    cls_context[0, 0] = float("nan")
    with torch.no_grad():
        model.play_recurrent_refine_out[-1].weight.fill_(0.01)
        model.play_recurrent_refine_out[-1].bias.fill_(0.002)
        residual = model._play_recurrent_refine_residual(
            play_h, cls_context, valid
        )
    assert torch.isfinite(residual).all()
    assert torch.count_nonzero(residual[~valid]) == 0
    assert torch.count_nonzero(residual[1]) == 0

    clean = torch.randn(1, 12, 16)
    context = torch.randn(1, 16)
    mask = torch.zeros(1, 12, dtype=torch.bool)
    mask[:, :9] = True
    changed = clean.clone()
    changed[:, 9:] = float("nan")
    with torch.no_grad():
        r_a = model._play_recurrent_refine_residual(clean, context, mask)
        r_b = model._play_recurrent_refine_residual(changed, context, mask)
    assert torch.equal(r_a, r_b)
    assert torch.isfinite(r_a).all()


def test_recurrent_refine_three_weight_tied_steps_and_gradients() -> None:
    torch.manual_seed(20261304)
    model = BalatroEntityNet(
        ModelConfig(**COMMON, play_recurrent_refine_dim=8)
    ).train()
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith("play_recurrent_refine_"))

    play_h = torch.randn(2, 12, 16)
    context = torch.randn(2, 16)
    valid = torch.zeros(2, 12, dtype=torch.bool)
    valid[0, :8] = True
    valid[1, 2:11] = True

    zero = model._play_recurrent_refine_residual(play_h, context, valid)
    assert torch.count_nonzero(zero) == 0
    zero.sum().backward()
    assert model.play_recurrent_refine_out[-1].weight.grad is not None
    assert torch.count_nonzero(
        model.play_recurrent_refine_out[-1].weight.grad
    ) > 0

    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        model.play_recurrent_refine_out[-1].weight.fill_(0.01)
        model.play_recurrent_refine_out[-1].bias.fill_(0.002)
    actual = model._play_recurrent_refine_residual(play_h, context, valid)

    # Reproduce exactly three applications of the same fuse/GRU parameters.
    with torch.no_grad():
        valid_f = valid.float()
        denom = valid_f.sum(dim=1, keepdim=True).clamp_min(1.0)
        clean = torch.where(
            valid[..., None], play_h, torch.zeros_like(play_h)
        )
        z0 = torch.nn.functional.gelu(
            model.play_recurrent_refine_input_proj(clean)
        )
        z0 = torch.where(valid[..., None], z0, torch.zeros_like(z0))
        context_h = torch.nn.functional.gelu(
            model.play_recurrent_refine_cls_proj(context)
        )
        z = z0
        for _ in range(3):
            zn = model.play_recurrent_refine_state_norm(z)
            zn = torch.where(valid[..., None], zn, torch.zeros_like(zn))
            mean = (
                (zn * valid_f[..., None]).sum(dim=1, keepdim=True)
                / denom[..., None]
            ).squeeze(1)
            ctx = model.play_recurrent_refine_context_norm(
                torch.cat((mean, context_h), dim=-1)
            )
            fused = torch.nn.functional.gelu(
                model.play_recurrent_refine_fuse(
                    torch.cat(
                        (zn, ctx[:, None, :].expand(-1, 12, -1)), dim=-1
                    )
                )
            )
            updated = model.play_recurrent_refine_gru(
                fused.reshape(24, 8), z.reshape(24, 8)
            ).reshape(2, 12, 8)
            z = torch.where(valid[..., None], updated, torch.zeros_like(updated))
        expected = model.play_recurrent_refine_out(
            torch.cat((z, z0, z - z0), dim=-1)
        ).squeeze(-1) * valid_f
    assert torch.allclose(actual, expected, rtol=1e-6, atol=1e-6)

    actual.square().mean().backward()
    recurrent_parameters = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if name.startswith("play_recurrent_refine_")
    ]
    assert len(recurrent_parameters) == 14
    for name, parameter in recurrent_parameters:
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert torch.count_nonzero(parameter.grad) > 0, name
