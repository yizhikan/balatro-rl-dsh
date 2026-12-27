from __future__ import annotations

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
    from prnt.env import ACTION_DIM, D_GLOBAL, D_PREVIEW, D_TOKEN, MAX_TOKENS, NUM_SUBSETS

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


def test_successor_future_disabled_by_default_and_adam_only() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat
    from prnt.ppo import build_muon_adamw_optimizers

    torch.manual_seed(601)
    base = BalatroEntityNet(ModelConfig(**COMMON))
    adapted = BalatroEntityNet(
        ModelConfig(**COMMON, successor_future_dim=8)
    )
    assert not any(
        key.startswith("successor_future_") for key in base.state_dict()
    )
    load_state_dict_compat(adapted, base.state_dict())
    keys = [key for key in adapted.state_dict() if key.startswith("successor_future_")]
    assert set(keys) == {
        "successor_future_play_head.0.weight",
        "successor_future_play_head.0.bias",
        "successor_future_play_head.2.weight",
        "successor_future_play_head.2.bias",
        "successor_future_play_utility",
        "successor_future_play_bias",
    }
    assert torch.count_nonzero(adapted.successor_future_play_utility) == 0
    assert torch.count_nonzero(adapted.successor_future_play_bias) == 0
    assert sum(
        p.numel()
        for name, p in adapted.named_parameters()
        if name.startswith("successor_future_")
    ) == 417  # ds=16: 272 + 136 + 8 + 1

    muon, adamw = build_muon_adamw_optimizers(adapted)
    prefix_ids = {
        id(p)
        for name, p in adapted.named_parameters()
        if name.startswith("successor_future_")
    }
    muon_ids = {id(p) for group in muon.param_groups for p in group["params"]}
    adamw_ids = {id(p) for group in adamw.param_groups for p in group["params"]}
    assert prefix_ids <= adamw_ids
    assert prefix_ids.isdisjoint(muon_ids)

    with pytest.raises(ValueError, match="fixed K=8"):
        BalatroEntityNet(ModelConfig(**COMMON, successor_future_dim=7))


def test_successor_future_preserves_parent_and_only_opens_in_play() -> None:
    from prnt.env import NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat

    torch.manual_seed(602)
    base = BalatroEntityNet(ModelConfig(**COMMON)).eval()
    adapted = BalatroEntityNet(
        ModelConfig(**COMMON, successor_future_dim=8)
    ).eval()
    load_state_dict_compat(adapted, base.state_dict())
    args = _model_inputs()
    with torch.inference_mode():
        expected = base(*args)
        historical = adapted(*args)
        expanded = adapted(*args, return_successor=True)
    assert len(historical) == 7
    assert len(expanded) == 8
    assert all(torch.equal(a, b) for a, b in zip(historical, expected))
    assert all(torch.equal(a, b) for a, b in zip(expanded[:7], expected))
    assert expanded[7].shape == (1, NUM_SUBSETS, 8)
    assert torch.isfinite(expanded[7]).all()

    with torch.no_grad():
        adapted.successor_future_play_utility.fill_(0.1)
        adapted.successor_future_play_bias.fill_(0.07)
        opened = adapted(*args)
    assert torch.count_nonzero(
        opened[0][:, :NUM_SUBSETS] - expected[0][:, :NUM_SUBSETS]
    ) > 0
    assert torch.equal(opened[0][:, NUM_SUBSETS:], expected[0][:, NUM_SUBSETS:])
    assert torch.count_nonzero(
        opened[6][:, :NUM_SUBSETS] - expected[6][:, :NUM_SUBSETS]
    ) > 0
    assert torch.equal(opened[6][:, NUM_SUBSETS:], expected[6][:, NUM_SUBSETS:])


def test_successor_and_temporal_extra_outputs_coexist_in_stable_order() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat

    torch.manual_seed(604)
    base = BalatroEntityNet(ModelConfig(**COMMON)).eval()
    adapted = BalatroEntityNet(
        ModelConfig(
            **COMMON,
            temporal_memory_dim=16,
            successor_future_dim=8,
        )
    ).eval()
    load_state_dict_compat(adapted, base.state_dict())
    args = _model_inputs()
    memory = torch.zeros(1, 16)
    with torch.inference_mode():
        expected = base(*args)
        both = adapted(
            *args,
            temporal_memory=memory,
            return_temporal_memory=True,
            return_successor=True,
        )
    assert len(both) == 9
    assert all(torch.equal(a, b) for a, b in zip(both[:7], expected))
    assert both[7].shape == (1, 16)
    assert both[8].shape == (1, 637, 8)


def test_successor_future_masks_nan_and_gets_finite_gradients() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig

    torch.manual_seed(603)
    model = BalatroEntityNet(
        ModelConfig(**COMMON, successor_future_dim=8)
    )
    play_h = torch.randn(2, 637, 16, requires_grad=True)
    valid = torch.zeros(2, 637, dtype=torch.bool)
    valid[0, :17] = True
    valid[1, 3:9] = True

    features, delta = model._successor_future_play_residual(play_h, valid)
    assert features.shape == (2, 637, 8)
    assert torch.equal(delta, torch.zeros_like(delta))
    assert torch.count_nonzero(features[~valid]) == 0

    poisoned = play_h.detach().clone()
    poisoned[~valid] = float("nan")
    with torch.no_grad():
        model.successor_future_play_utility.fill_(0.1)
        model.successor_future_play_bias.fill_(0.1)
        features, delta = model._successor_future_play_residual(poisoned, valid)
    assert torch.isfinite(features).all()
    assert torch.isfinite(delta).all()
    assert torch.count_nonzero(features[~valid]) == 0
    assert torch.count_nonzero(delta[~valid]) == 0

    play_h.grad = None
    features, delta = model._successor_future_play_residual(play_h, valid)
    ((features[valid] ** 2).mean() + delta[valid].sum()).backward()
    assert play_h.grad is not None
    assert torch.isfinite(play_h.grad).all()
    assert torch.count_nonzero(play_h.grad[valid]) > 0
    assert torch.count_nonzero(play_h.grad[~valid]) == 0
    for name, parameter in model.named_parameters():
        if name.startswith("successor_future_"):
            assert parameter.grad is not None, name
            assert torch.isfinite(parameter.grad).all(), name
            assert torch.count_nonzero(parameter.grad) > 0, name


def test_build_successor_targets_alignment_mask_and_public_fields() -> None:
    from prnt.env import D_GLOBAL
    from prnt.train import SUCCESSOR_FEATURE_NAMES, build_successor_targets

    t_steps, n_envs, horizon = 20, 2, 12
    returns = torch.arange(t_steps * n_envs, dtype=torch.float32).reshape(
        t_steps, n_envs
    )
    rewards = torch.full((t_steps, n_envs), 0.5)
    rewards[:, 1] = 1.0
    gf = torch.zeros(t_steps, n_envs, D_GLOBAL)
    for t in range(t_steps):
        gf[t, 0, 28] = 0.01 * t
        gf[t, 0, 8] = 0.02 * t
        gf[t, 0, 16] = 0.03 * t
        gf[t, 0, 17] = 0.04 * t
        gf[t, 0, 18] = 0.05 * t
        gf[t, 0, 19] = 0.06 * t
    dones = torch.zeros(t_steps, n_envs, dtype=torch.bool)
    dones[15, 1] = True
    target, mask = build_successor_targets(
        returns, rewards, gf, dones, horizon
    )
    assert len(SUCCESSOR_FEATURE_NAMES) == 8
    assert target.shape == (t_steps, n_envs, 8)
    assert torch.all(mask[:8, 0])
    assert not bool(mask[8:, 0].any())
    assert mask[:4, 1].all()
    assert not bool(mask[4:, 1].any())
    assert target[0, 0, 0].item() == pytest.approx(returns[12, 0].item() / 10.0)
    assert target[0, 0, 1].item() == pytest.approx(12 * 0.5 / 5.0)
    assert target[0, 0, 2].item() == pytest.approx(gf[12, 0, 28].item())
    assert target[0, 0, 3].item() == pytest.approx(gf[12, 0, 8].item())
    assert target[0, 0, 4].item() == pytest.approx(gf[12, 0, 16].item())
    assert target[0, 0, 5].item() == pytest.approx(gf[12, 0, 17].item())
    assert target[0, 0, 6].item() == pytest.approx(gf[12, 0, 18].item())
    assert target[0, 0, 7].item() == pytest.approx(gf[12, 0, 19].item())
    assert torch.count_nonzero(target[~mask]) == 0

    nan_returns = returns.clone()
    nan_returns[12, 1] = float("nan")
    nan_gf = gf.clone()
    nan_gf[12, 1, 17] = float("nan")
    clean_target, _ = build_successor_targets(
        nan_returns, rewards, nan_gf, dones, horizon
    )
    assert torch.isfinite(clean_target).all()


def test_successor_loss_is_reported_live_for_frozen_prefix() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig
    from prnt.train import TrainConfig, frozen_loss_report

    model = BalatroEntityNet(ModelConfig(**COMMON, successor_future_dim=8))
    cfg = TrainConfig(
        successor_future_dim=8,
        successor_future_coef=0.05,
        future_coef=0.05,
        aux_coef=0.0,
        money_coef=0.0,
        ante_aux_coef=0.0,
        endless_aux_coef=0.0,
    )
    inert = frozen_loss_report(cfg, model, ("successor_future_",))
    assert not any(name.startswith("successor_future_coef") for name in inert)
    assert not any(name.startswith("future_coef") for name in inert)


def test_successor_ppo_update_reports_metrics_and_backprops_loss() -> None:
    from prnt.env import ACTION_DIM, D_PREVIEW, D_TOKEN, MAX_TOKENS, NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig
    from prnt.ppo import build_muon_adamw_optimizers
    from prnt.train import (
        ModelEMA,
        RolloutBuffer,
        TrainConfig,
        ppo_update,
    )

    torch.manual_seed(605)
    model = BalatroEntityNet(
        ModelConfig(**COMMON, successor_future_dim=8)
    )
    t_steps, n_envs = 3, 2
    buf = RolloutBuffer(t_steps, n_envs, temporal_memory_dim=0)
    buf.global_feats[:, :, 1] = 1.0
    buf.tok_valid[:, :, :10] = True
    buf.action_mask[:, :, :8] = True
    buf.actions.zero_()
    buf.fut_target.fill_(1.0)
    buf.fut_mask.fill_(True)
    buf.successor_target[:] = torch.arange(
        8, dtype=torch.float32
    ).view(1, 1, 8) * 0.01
    buf.successor_mask.fill_(True)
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
        successor_future_dim=8,
        successor_future_coef=0.05,
        future_coef=0.05,
        aux_coef=0.0,
        money_coef=0.0,
        sil_coef=0.0,
        cf_bc_coef=0.0,
        target_kl=0.0,
    )
    opt_muon, opt_adam = build_muon_adamw_optimizers(model)
    ema = ModelEMA(model)
    stats = ppo_update(
        model,
        opt_muon,
        opt_adam,
        ema,
        buf,
        torch.zeros(t_steps, n_envs),
        torch.zeros(t_steps, n_envs),
        cfg,
        torch.device("cpu"),
    )
    assert stats["successor_loss"] > 0.0
    assert all(
        stats[f"successor_feature_loss_{name}"] > 0.0
        for name in (
            "future_return_div10",
            "window_reward_sum_div5",
            "future_dollars_div25",
            "future_ante_div8",
            "future_blind_progress",
            "future_remaining_chips_log",
            "future_hands_left",
            "future_discards_left",
        )
    )
    assert stats["successor_utility_l2"] > 0.0
