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
    return g, valid, kind, center, slot, feats, previews, mask


def test_hindsight_goal_disabled_parameter_budget_and_adam_only() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat
    from prnt.ppo import build_muon_adamw_optimizers

    torch.manual_seed(711)
    base = BalatroEntityNet(ModelConfig(**COMMON))
    adapted = BalatroEntityNet(ModelConfig(**COMMON, hindsight_goal_dim=32))
    assert not any(key.startswith("hindsight_goal_") for key in base.state_dict())
    load_state_dict_compat(adapted, base.state_dict())
    keys = {
        key for key in adapted.state_dict() if key.startswith("hindsight_goal_")
    }
    assert len(keys) == 10
    assert torch.count_nonzero(adapted.hindsight_goal_gate) == 0
    # ds=16,H=32: embed 48 + V(32->32->1=1089) + Q(48->32->1=1601) + gates3.
    assert sum(
        p.numel()
        for name, p in adapted.named_parameters()
        if name.startswith("hindsight_goal_")
    ) == 2741

    muon, adamw = build_muon_adamw_optimizers(adapted)
    prefix_ids = {
        id(p)
        for name, p in adapted.named_parameters()
        if name.startswith("hindsight_goal_")
    }
    muon_ids = {id(p) for group in muon.param_groups for p in group["params"]}
    adamw_ids = {id(p) for group in adamw.param_groups for p in group["params"]}
    assert prefix_ids <= adamw_ids
    assert prefix_ids.isdisjoint(muon_ids)

    with pytest.raises(ValueError, match="hindsight_goal_dim"):
        BalatroEntityNet(ModelConfig(**COMMON, hindsight_goal_dim=-1))


def test_hindsight_goal_preserves_parent_and_returns_public_qv() -> None:
    from prnt.env import NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat

    torch.manual_seed(712)
    base = BalatroEntityNet(ModelConfig(**COMMON)).eval()
    adapted = BalatroEntityNet(
        ModelConfig(**COMMON, hindsight_goal_dim=32)
    ).eval()
    load_state_dict_compat(adapted, base.state_dict())
    args = _model_inputs()
    with torch.inference_mode():
        expected = base(*args)
        historical = adapted(*args)
        expanded = adapted(*args, return_hindsight_goal=True)
    for left, right in zip(historical, expected):
        assert torch.equal(left, right)
    for left, right in zip(expanded[:7], expected):
        assert torch.equal(left, right)
    assert len(expanded) == 9
    q, v = expanded[7], expanded[8]
    assert q.shape == (1, NUM_SUBSETS, 3)
    assert v.shape == (1, 3)
    assert torch.isfinite(q).all() and torch.isfinite(v).all()


def test_hindsight_goal_centers_advantage_masks_and_gradients() -> None:
    from prnt.env import NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig

    torch.manual_seed(713)
    model = BalatroEntityNet(
        ModelConfig(**COMMON, hindsight_goal_dim=32)
    ).train()
    play_h = torch.randn(2, NUM_SUBSETS, 16, requires_grad=True)
    cls = torch.randn(2, 32)
    valid = torch.zeros(2, NUM_SUBSETS, dtype=torch.bool)
    valid[0, :17] = True
    valid[1, 3:9] = True

    q, v, residual = model._hindsight_goal_outputs(play_h, cls, valid)
    assert torch.equal(residual, torch.zeros_like(residual))

    poisoned = play_h.detach().clone()
    poisoned[~valid] = float("nan")
    with torch.no_grad():
        model.hindsight_goal_gate.fill_(0.5)
        q_clean, v_clean, residual_clean = model._hindsight_goal_outputs(
            poisoned, cls, valid
        )
    assert torch.isfinite(q_clean).all() and torch.isfinite(v_clean).all()
    assert torch.isfinite(residual_clean).all()
    assert torch.count_nonzero(residual_clean[~valid]) == 0
    gate = torch.tanh(model.hindsight_goal_gate[0]).detach()
    for row in range(2):
        assert residual_clean[row, valid[row]].sum().item() == pytest.approx(
            0.0, abs=1e-6
        )
    assert torch.count_nonzero(residual_clean) > 0
    assert gate.item() != 0.0

    model.zero_grad(set_to_none=True)
    q, v, residual = model._hindsight_goal_outputs(play_h, cls, valid)
    ((q[valid] ** 2).mean() + (v ** 2).mean() + residual[valid].sum()).backward()
    assert play_h.grad is not None
    assert torch.isfinite(play_h.grad).all()
    assert torch.count_nonzero(play_h.grad[valid]) > 0
    assert torch.count_nonzero(play_h.grad[~valid]) == 0
    for name, parameter in model.named_parameters():
        if name.startswith("hindsight_goal_"):
            assert parameter.grad is not None, name
            assert torch.isfinite(parameter.grad).all(), name
            assert torch.count_nonzero(parameter.grad) > 0, name


def test_hindsight_goal_targets_and_masks() -> None:
    from prnt.train import HINDSIGHT_GOAL_VALUES, build_hindsight_goal_targets

    ante = torch.tensor([7.0, 8.0, 9.0, 10.0, float("nan"), float("inf")])
    valid = torch.tensor([True, True, True, True, True, True])
    labels, mask = build_hindsight_goal_targets(ante, valid)
    assert HINDSIGHT_GOAL_VALUES == (8.0, 9.0, 10.0)
    assert labels.shape == (6, 3)
    assert mask.tolist() == [True, True, True, True, False, False]
    assert labels[:4].tolist() == [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [1.0, 1.0, 1.0],
    ]
    assert torch.count_nonzero(labels[~mask]) == 0
    bad_valid = torch.tensor([True, False, True, True, True, True])
    labels2, mask2 = build_hindsight_goal_targets(ante, bad_valid)
    assert not bool(mask2[1])
    assert torch.count_nonzero(labels2[1]) == 0


def test_hindsight_goal_frozen_loss_report_and_whitelist() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig
    from prnt.train import (
        TrainConfig,
        _zero_init_resume_upgrades,
        frozen_loss_report,
    )

    model = BalatroEntityNet(ModelConfig(**COMMON, hindsight_goal_dim=32))
    cfg = TrainConfig(
        hindsight_goal_dim=32,
        hindsight_goal_coef=0.05,
        future_coef=0.0,
        successor_future_coef=0.0,
        public_world_model_coef=0.0,
        quantile_risk_coef=0.0,
        temporal_cpc_coef=0.0,
        option_critic_coef=0.0,
        aux_coef=0.0,
        money_coef=0.0,
        ante_aux_coef=0.0,
        endless_aux_coef=0.0,
        sil_coef=0.0,
        cf_bc_coef=0.0,
    )
    inert = frozen_loss_report(cfg, model, ("hindsight_goal_",))
    assert not any(name.startswith("hindsight_goal_coef") for name in inert)
    mismatch = {"hindsight_goal_dim": (0, 32)}
    upgraded = _zero_init_resume_upgrades(
        {"hindsight_goal_dim": 0},
        ModelConfig(**COMMON, hindsight_goal_dim=32),
        mismatch,
    )
    assert upgraded == {"hindsight_goal_dim": (0, 32)}
    assert mismatch == {}


def test_hindsight_goal_privacy_boundary() -> None:
    from prnt.model import BalatroEntityNet
    from prnt.train import build_hindsight_goal_targets

    model_src = inspect.getsource(BalatroEntityNet._hindsight_goal_outputs)
    target_src = inspect.getsource(build_hindsight_goal_targets)
    forbidden = ("priv_feats", "cls_priv", "v_tac", "v_mac", "aux_head")
    assert all(token not in model_src for token in forbidden)
    assert all(token not in target_src for token in forbidden)


def test_hindsight_goal_ppo_update_metrics_and_gradients() -> None:
    from prnt.env import (
        ACTION_DIM,
        D_PREVIEW,
        D_TOKEN,
        MAX_TOKENS,
        NUM_SUBSETS,
    )
    from prnt.model import BalatroEntityNet, ModelConfig
    from prnt.ppo import build_muon_adamw_optimizers
    from prnt.train import ModelEMA, RolloutBuffer, TrainConfig, ppo_update

    torch.manual_seed(715)
    model = BalatroEntityNet(
        ModelConfig(**COMMON, hindsight_goal_dim=32)
    )
    t_steps, n_envs = 2, 4
    buf = RolloutBuffer(t_steps, n_envs, temporal_memory_dim=0)
    buf.global_feats[:, :, 1] = 1.0
    buf.tok_valid[:, :, :10] = True
    buf.action_mask[:, :, :8] = True
    buf.actions.zero_()
    buf.hindsight_final_ante[:, 0] = 7.0
    buf.hindsight_final_ante[:, 1] = 8.0
    buf.hindsight_final_ante[:, 2] = 9.0
    buf.hindsight_final_ante[:, 3] = 10.0
    buf.hindsight_mask.fill_(True)
    inputs = (
        buf.global_feats.view(-1, buf.global_feats.shape[-1]),
        buf.tok_valid.view(-1, MAX_TOKENS),
        buf.tok_kind.view(-1, MAX_TOKENS),
        buf.tok_center.view(-1, MAX_TOKENS),
        buf.tok_slot.view(-1, MAX_TOKENS),
        buf.tok_feats.view(-1, MAX_TOKENS, D_TOKEN),
        buf.play_previews.view(-1, NUM_SUBSETS, D_PREVIEW),
        buf.action_mask.view(-1, ACTION_DIM),
        buf.priv_feats.view(-1, buf.priv_feats.shape[-1]),
    )
    with torch.no_grad():
        logits = model(*inputs)[0]
        buf.log_probs.copy_(
            torch.log_softmax(logits, dim=-1)[:, 0].view(t_steps, n_envs)
        )
    cfg = TrainConfig(
        num_envs=n_envs,
        rollout_steps=t_steps,
        minibatch_size=t_steps * n_envs,
        microbatch_size=t_steps * n_envs,
        ppo_epochs=1,
        hindsight_goal_dim=32,
        hindsight_goal_coef=0.05,
        future_coef=0.0,
        successor_future_coef=0.0,
        public_world_model_coef=0.0,
        quantile_risk_coef=0.0,
        temporal_cpc_coef=0.0,
        option_critic_coef=0.0,
        aux_coef=0.0,
        money_coef=0.0,
        sil_coef=0.0,
        cf_bc_coef=0.0,
        target_kl=0.0,
    )
    opt_muon, opt_adam = build_muon_adamw_optimizers(model)
    ema = ModelEMA(model)
    advance = torch.tensor([[1.0, -1.0, 1.0, -1.0], [-1.0, 1.0, -1.0, 1.0]])
    stats = ppo_update(
        model,
        opt_muon,
        opt_adam,
        ema,
        buf,
        advance,
        torch.zeros(t_steps, n_envs),
        cfg,
        torch.device("cpu"),
    )
    assert stats["hindsight_loss"] > 0.0
    assert stats["hindsight_q_loss"] > 0.0
    assert stats["hindsight_v_loss"] > 0.0
    assert stats["hindsight_pos_rate_goal_8"] == pytest.approx(0.75)
    assert stats["hindsight_pos_rate_goal_9"] == pytest.approx(0.5)
    assert stats["hindsight_pos_rate_goal_10"] == pytest.approx(0.25)
    assert all(
        f"hindsight_brier_goal_{g}" in stats for g in (8, 9, 10)
    )
    assert all(
        f"hindsight_adv_std_goal_{g}" in stats for g in (8, 9, 10)
    )
    assert "hindsight_goal_gate_l2" in stats
