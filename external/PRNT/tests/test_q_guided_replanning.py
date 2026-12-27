from __future__ import annotations

import inspect

import pytest
import torch


COMMON = dict(
    d_model=32,
    n_layers=1,
    n_heads=4,
    d_ff=64,
    d_subset=16,
    num_value_bins=8,
)


def _model_inputs(batch: int = 1):
    from prnt.env import (
        ACTION_DIM,
        D_GLOBAL,
        D_PREVIEW,
        D_TOKEN,
        MAX_TOKENS,
        NUM_SUBSETS,
    )

    g = torch.zeros(batch, D_GLOBAL)
    g[:, 1] = 1.0
    g[:, 8] = 2.0
    g[:, 16] = 0.4
    g[:, 18] = 4.0
    valid = torch.zeros(batch, MAX_TOKENS, dtype=torch.bool)
    valid[:, :10] = True
    kind = torch.zeros(batch, MAX_TOKENS, dtype=torch.long)
    center = torch.zeros(batch, MAX_TOKENS, dtype=torch.long)
    slot = torch.zeros(batch, MAX_TOKENS, dtype=torch.long)
    feats = torch.randn(batch, MAX_TOKENS, D_TOKEN) * 0.1
    previews = torch.randn(batch, NUM_SUBSETS, D_PREVIEW)
    mask = torch.ones(batch, ACTION_DIM, dtype=torch.bool)
    return g, valid, kind, center, slot, feats, previews, mask


def _small_parent(seed: int = 901):
    from prnt.model import BalatroEntityNet, ModelConfig

    torch.manual_seed(seed)
    return BalatroEntityNet(
        ModelConfig(**COMMON, public_world_model_dim=12)
    ).eval()


def _small_planner(seed: int = 902):
    from prnt.model import BalatroEntityNet, ModelConfig

    torch.manual_seed(seed)
    return BalatroEntityNet(
        ModelConfig(
            **COMMON,
            public_world_model_dim=12,
            q_guided_replanning_dim=32,
        )
    ).eval()


def test_replanning_disabled_layout_adam_only_and_dependency() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat
    from prnt.ppo import build_muon_adamw_optimizers

    parent = _small_parent(1)
    assert not any(
        name.startswith("q_guided_replanning_")
        for name in parent.state_dict()
    )
    planner = _small_planner(2)
    load_state_dict_compat(planner, parent.state_dict())
    new_keys = {
        name
        for name in planner.state_dict()
        if name.startswith("q_guided_replanning_")
    }
    assert new_keys == {
        "q_guided_replanning_gate",
        "q_guided_replanning_horizon_embedding",
        "q_guided_replanning_score.0.bias",
        "q_guided_replanning_score.0.weight",
        "q_guided_replanning_score.2.bias",
        "q_guided_replanning_score.2.weight",
    }
    assert torch.count_nonzero(planner.q_guided_replanning_gate) == 0
    added = sum(
        parameter.numel()
        for name, parameter in planner.named_parameters()
        if name.startswith("q_guided_replanning_")
    )
    assert added == 1938  # ds=16: input=57, 3x16 horizon, scalar gate

    production = BalatroEntityNet(
        ModelConfig(
            d_model=256,
            n_layers=1,
            n_heads=8,
            d_ff=1024,
            d_subset=64,
            num_value_bins=81,
            public_world_model_dim=12,
            q_guided_replanning_dim=32,
        )
    )
    assert sum(
        parameter.numel()
        for name, parameter in production.named_parameters()
        if name.startswith("q_guided_replanning_")
    ) == 3474

    muon, adamw = build_muon_adamw_optimizers(planner)
    prefix_ids = {
        id(parameter)
        for name, parameter in planner.named_parameters()
        if name.startswith("q_guided_replanning_")
    }
    assert prefix_ids <= {
        id(p) for group in adamw.param_groups for p in group["params"]
    }
    assert prefix_ids.isdisjoint(
        {id(p) for group in muon.param_groups for p in group["params"]}
    )

    with pytest.raises(ValueError, match="public_world_model_dim=12"):
        BalatroEntityNet(
            ModelConfig(**COMMON, q_guided_replanning_dim=32)
        )
    with pytest.raises(ValueError, match="fixed K=16"):
        BalatroEntityNet(
            ModelConfig(
                **COMMON,
                public_world_model_dim=12,
                q_guided_replanning_dim=32,
                q_guided_replanning_top_k=8,
            )
        )
    with pytest.raises(ValueError, match="horizon"):
        BalatroEntityNet(
            ModelConfig(
                **COMMON,
                public_world_model_dim=12,
                q_guided_replanning_dim=32,
                q_guided_replanning_horizon=0,
            )
        )
    with pytest.raises(ValueError, match="temperature"):
        BalatroEntityNet(
            ModelConfig(
                **COMMON,
                public_world_model_dim=12,
                q_guided_replanning_dim=32,
                q_guided_replanning_temperature=0.0,
            )
        )
    with pytest.raises(ValueError, match="gamma"):
        BalatroEntityNet(
            ModelConfig(
                **COMMON,
                public_world_model_dim=12,
                q_guided_replanning_dim=32,
                q_guided_replanning_gamma=1.1,
            )
        )


def test_replanning_exact_parent_identity_and_top16_only() -> None:
    from prnt.env import NUM_SUBSETS
    from prnt.model import load_state_dict_compat

    parent = _small_parent(11)
    with torch.no_grad():
        parent.public_world_model_utility.copy_(
            torch.linspace(-0.1, 0.2, 12)
        )
        parent.public_world_model_bias.fill_(0.07)
    planner = _small_planner(12)
    load_state_dict_compat(planner, parent.state_dict())
    args = _model_inputs(2)
    with torch.inference_mode():
        expected = parent(*args)
        actual = planner(*args)
    assert len(actual) == len(expected) == 7
    assert all(torch.equal(a, b) for a, b in zip(actual, expected))

    with torch.no_grad():
        planner.q_guided_replanning_gate.fill_(0.4)
        opened = planner(*args)
    assert not torch.equal(opened[0][:, :NUM_SUBSETS], expected[0][:, :NUM_SUBSETS])
    assert torch.equal(opened[0][:, NUM_SUBSETS:128], expected[0][:, NUM_SUBSETS:128])
    assert torch.equal(opened[0][:, 1274:], expected[0][:, 1274:])
    for index in (1, 2, 3, 4, 5, 6):
        assert torch.equal(opened[index], expected[index])


def test_replanning_selects_only_base_top16_and_masks_empty_rows() -> None:
    from prnt.env import D_GLOBAL, NUM_SUBSETS

    planner = _small_planner(21).eval()
    batch = 2
    h = torch.randn(batch, NUM_SUBSETS, 16)
    base = torch.randn(batch, NUM_SUBSETS)
    world = torch.randn(batch, NUM_SUBSETS, 12)
    cls = torch.randn(batch, 32)
    global_feats = torch.randn(batch, D_GLOBAL)
    valid = torch.zeros(batch, NUM_SUBSETS, dtype=torch.bool)
    valid[0, ::3] = True
    # Batch 1 deliberately has no legal candidate.
    with torch.no_grad():
        planner.q_guided_replanning_gate.fill_(0.5)
        residual, cumulative, weights, state = planner._q_guided_replanning_plan(
            h, base, world, cls, global_feats, valid
        )
    expected_top = (
        base.masked_fill(~valid, -1e9).topk(16, dim=-1).indices
    )
    expected_mask = torch.zeros_like(valid)
    expected_mask.scatter_(1, expected_top, True)
    assert torch.equal(residual.ne(0), expected_mask & valid)
    assert torch.count_nonzero(residual[1]) == 0
    assert torch.equal(cumulative[1], torch.zeros_like(cumulative[1]))
    assert torch.equal(weights[1], torch.zeros_like(weights[1]))
    assert torch.isfinite(state[1]).all()
    assert torch.isfinite(residual).all()
    assert torch.isfinite(cumulative).all()
    assert torch.isfinite(weights).all()

    # Face-down/NaN-style bad invalid slots must not poison the legal rows.
    poisoned_h = h.clone()
    poisoned_base = base.clone()
    poisoned_world = world.clone()
    poisoned_h[~valid] = float("nan")
    poisoned_base[~valid] = float("nan")
    poisoned_world[~valid] = float("nan")
    with torch.no_grad():
        safe = planner._q_guided_replanning_residual(
            poisoned_h,
            poisoned_base,
            poisoned_world,
            cls,
            global_feats,
            valid,
        )
    assert torch.isfinite(safe).all()
    assert torch.count_nonzero(safe[~valid]) == 0


def test_replanning_detaches_parent_and_opens_gate_then_score_network() -> None:
    from prnt.env import D_GLOBAL, NUM_SUBSETS

    planner = _small_planner(31)
    batch = 2
    play_h = torch.randn(
        batch, NUM_SUBSETS, 16, dtype=torch.float32, requires_grad=True
    )
    base = torch.randn(batch, NUM_SUBSETS)
    world = torch.randn(
        batch, NUM_SUBSETS, 12, dtype=torch.float32, requires_grad=True
    )
    cls = torch.randn(batch, 32)
    global_feats = torch.randn(batch, D_GLOBAL)
    valid = torch.ones(batch, NUM_SUBSETS, dtype=torch.bool)
    direction = torch.randn(batch, NUM_SUBSETS)

    planner.zero_grad(set_to_none=True)
    residual, _, _, _ = planner._q_guided_replanning_plan(
        play_h, base, world, cls, global_feats, valid
    )
    (residual * direction).sum().backward()
    assert planner.q_guided_replanning_gate.grad is not None
    assert planner.q_guided_replanning_gate.grad.abs().item() > 0.0
    assert play_h.grad is None
    assert world.grad is None
    assert all(
        p.grad is None or torch.count_nonzero(p.grad) == 0
        for p in planner.v_mac_head.parameters()
    )
    assert all(
        p.grad is None or torch.count_nonzero(p.grad) == 0
        for p in planner.public_world_model_transition_head.parameters()
    )

    planner.zero_grad(set_to_none=True)
    with torch.no_grad():
        planner.q_guided_replanning_gate.fill_(0.35)
    residual, cumulative, weights, state = planner._q_guided_replanning_plan(
        play_h, base, world, cls, global_feats, valid
    )
    ((residual * direction).sum() + 0.01 * cumulative.square().mean()).backward()
    score_params = list(planner.q_guided_replanning_score.parameters())
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() and torch.count_nonzero(p.grad) > 0
        for p in score_params
    )
    assert planner.q_guided_replanning_horizon_embedding.grad is not None
    assert torch.isfinite(weights).all()
    assert torch.isfinite(state).all()
    assert play_h.grad is None
    assert world.grad is None


def test_replanning_reacts_to_public_state_and_public_cls_value() -> None:
    from prnt.env import D_GLOBAL, NUM_SUBSETS

    planner = _small_planner(41).eval()
    batch = 1
    play_h = torch.randn(batch, NUM_SUBSETS, 16)
    base = torch.randn(batch, NUM_SUBSETS)
    world = torch.randn(batch, NUM_SUBSETS, 12)
    cls_a = torch.randn(batch, 32)
    cls_b = cls_a + 1.0
    global_a = torch.randn(batch, D_GLOBAL)
    global_b = global_a.clone()
    global_b[:, 8] += 2.0
    global_b[:, 18] -= 1.0
    valid = torch.ones(batch, NUM_SUBSETS, dtype=torch.bool)
    with torch.no_grad():
        planner.q_guided_replanning_gate.fill_(0.5)
        r_a = planner._q_guided_replanning_residual(
            play_h, base, world, cls_a, global_a, valid
        )
        r_cls = planner._q_guided_replanning_residual(
            play_h, base, world, cls_b, global_a, valid
        )
        r_state = planner._q_guided_replanning_residual(
            play_h, base, world, cls_a, global_b, valid
        )
    assert not torch.equal(r_a, r_cls)
    assert not torch.equal(r_a, r_state)


def test_replanning_source_has_no_private_input_path() -> None:
    from prnt.model import BalatroEntityNet

    source = inspect.getsource(BalatroEntityNet._q_guided_replanning_plan)
    for forbidden in ("priv_feats", "cls_priv", "aux_head", "v_tac"):
        assert forbidden not in source
    # The frozen critic head may receive only the public CLS in no-grad mode.
    assert "public_cls = torch.nan_to_num" in source
    assert "with torch.no_grad():" in source
    assert "self.v_mac_head(public_cls)" in source
