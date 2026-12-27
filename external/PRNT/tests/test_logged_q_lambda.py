from __future__ import annotations

import math

import torch


COMMON = dict(
    d_model=32,
    n_layers=1,
    n_heads=4,
    d_ff=64,
    d_subset=16,
    num_value_bins=8,
)


def _inputs(batch: int = 1):
    from prnt.env import ACTION_DIM, D_GLOBAL, D_PREVIEW, D_TOKEN, MAX_TOKENS, NUM_SUBSETS

    g = torch.zeros(batch, D_GLOBAL)
    g[:, 1] = 1.0
    valid = torch.zeros(batch, MAX_TOKENS, dtype=torch.bool)
    valid[:, :10] = True
    kind = torch.zeros(batch, MAX_TOKENS, dtype=torch.long)
    center = torch.zeros(batch, MAX_TOKENS, dtype=torch.long)
    slot = torch.zeros(batch, MAX_TOKENS, dtype=torch.long)
    feats = torch.randn(batch, MAX_TOKENS, D_TOKEN) * 0.1
    previews = torch.randn(batch, NUM_SUBSETS, D_PREVIEW)
    mask = torch.ones(batch, ACTION_DIM, dtype=torch.bool)
    return g, valid, kind, center, slot, feats, previews, mask


def test_logged_q_lambda_disabled_params_adam_and_resume_upgrade() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat
    from prnt.ppo import build_muon_adamw_optimizers
    from prnt.train import _zero_init_resume_upgrades

    torch.manual_seed(901)
    base = BalatroEntityNet(ModelConfig(**COMMON))
    adapted = BalatroEntityNet(
        ModelConfig(**COMMON, logged_q_lambda_dim=64)
    )
    assert not any(
        key.startswith("logged_q_lambda_") for key in base.state_dict()
    )
    load_state_dict_compat(adapted, base.state_dict())
    state_keys = {
        key for key in adapted.state_dict() if key.startswith("logged_q_lambda_")
    }
    assert len(state_keys) == 13
    assert torch.count_nonzero(adapted.logged_q_lambda_gate) == 0
    assert torch.count_nonzero(adapted.logged_q_lambda_q_head[-1].weight) == 0
    assert torch.count_nonzero(adapted.logged_q_lambda_q_head[-1].bias) == 0
    assert torch.count_nonzero(adapted.logged_q_lambda_v_head.weight) == 0
    assert sum(
        p.numel()
        for name, p in adapted.named_parameters()
        if name.startswith("logged_q_lambda_")
    ) == 2211  # (32*64+64)+(64+1)+(32+1)+gate

    muon, adamw = build_muon_adamw_optimizers(adapted)
    ids = {
        id(p)
        for name, p in adapted.named_parameters()
        if name.startswith("logged_q_lambda_")
    }
    assert ids <= {id(p) for group in adamw.param_groups for p in group["params"]}
    assert ids.isdisjoint({id(p) for group in muon.param_groups for p in group["params"]})

    mismatch = {"logged_q_lambda_dim": (0, 64)}
    upgraded = _zero_init_resume_upgrades(
        {"logged_q_lambda_dim": 0},
        ModelConfig(**COMMON, logged_q_lambda_dim=64),
        mismatch,
    )
    assert upgraded == {"logged_q_lambda_dim": (0, 64)}
    assert mismatch == {}


def test_logged_q_lambda_parent_identity_extra_order_and_policy_mask() -> None:
    from prnt.env import NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat

    torch.manual_seed(902)
    base = BalatroEntityNet(ModelConfig(**COMMON)).eval()
    model = BalatroEntityNet(
        ModelConfig(
            **COMMON,
            temporal_memory_dim=8,
            successor_future_dim=8,
            temporal_cpc_dim=8,
            logged_q_lambda_dim=64,
        )
    ).eval()
    load_state_dict_compat(model, base.state_dict())
    args = _inputs(2)
    kwargs = dict(
        temporal_memory=torch.zeros(2, 8),
        return_temporal_memory=True,
        return_successor=True,
        return_temporal_cpc_latent=True,
        return_logged_q_lambda=True,
    )
    with torch.inference_mode():
        expected = base(*args)
        historical = model(*args)
        expanded = model(*args, **kwargs)
    assert len(historical) == 7 and len(expanded) == 14
    assert all(torch.equal(a, b) for a, b in zip(historical, expected))
    assert all(torch.equal(a, b) for a, b in zip(expanded[:7], expected))
    assert expanded[7].shape == (2, 8)
    assert expanded[8].shape == (2, NUM_SUBSETS, 8)
    assert expanded[9].shape == (2, COMMON["d_model"])
    assert expanded[10].shape == (2, NUM_SUBSETS)
    assert expanded[11].shape == (2,)
    assert expanded[12].shape == (2, NUM_SUBSETS)
    assert expanded[13].shape == (2,)
    for value in expanded[10:]:
        assert torch.isfinite(value).all()
        assert torch.count_nonzero(value) == 0

    with torch.no_grad():
        model.logged_q_lambda_gate.fill_(0.5)
        model.logged_q_lambda_q_head[-1].weight.fill_(0.05)
        model.logged_q_lambda_q_head[-1].bias.fill_(0.1)
        model.logged_q_lambda_v_head.weight.fill_(0.02)
        model.logged_q_lambda_v_head.bias.fill_(0.03)
        opened = model(*args)
    assert torch.isfinite(opened[0]).all()
    assert torch.count_nonzero(
        opened[0][:, :NUM_SUBSETS] - expected[0][:, :NUM_SUBSETS]
    ) > 0
    assert torch.equal(opened[0][:, NUM_SUBSETS:], expected[0][:, NUM_SUBSETS:])
    assert torch.equal(opened[6], expected[6])


def test_logged_q_lambda_masks_nan_empty_and_all_gated_gradients() -> None:
    from prnt.env import NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig

    torch.manual_seed(903)
    model = BalatroEntityNet(
        ModelConfig(**COMMON, logged_q_lambda_dim=64)
    )
    play_h = torch.randn(2, NUM_SUBSETS, COMMON["d_subset"])
    valid = torch.zeros(2, NUM_SUBSETS, dtype=torch.bool)
    valid[0, :17] = True
    valid[1, 3:11] = True
    public_cls = torch.randn(2, COMMON["d_model"])
    poisoned = play_h.detach().clone()
    poisoned[~valid] = float("nan")
    with torch.no_grad():
        model.logged_q_lambda_q_head[-1].weight.fill_(0.03)
        model.logged_q_lambda_q_head[-1].bias.fill_(0.1)
        model.logged_q_lambda_v_head.weight.fill_(0.02)
        model.logged_q_lambda_gate.fill_(0.2)
        online_q, public_v, target_q, target_v, delta = (
            model._logged_q_lambda_outputs(poisoned, public_cls, valid)
        )
    assert online_q.shape == (2, NUM_SUBSETS)
    assert public_v.shape == (2,) and target_v.shape == (2,)
    assert torch.isfinite(online_q).all() and torch.isfinite(public_v).all()
    assert torch.isfinite(target_q).all() and torch.isfinite(target_v).all()
    assert torch.isfinite(delta).all()
    assert torch.count_nonzero(online_q[~valid]) == 0
    assert torch.count_nonzero(target_q[~valid]) == 0
    assert torch.count_nonzero(delta[~valid]) == 0

    empty = torch.zeros_like(valid)
    with torch.no_grad():
        _, _, _, _, delta_empty = model._logged_q_lambda_outputs(
            poisoned, public_cls, empty
        )
    assert torch.isfinite(delta_empty).all()
    assert torch.count_nonzero(delta_empty) == 0

    play_grad = play_h.clone().requires_grad_(True)
    cls_grad = public_cls.clone().requires_grad_(True)
    model.zero_grad(set_to_none=True)
    online_q, public_v, _, _, delta = model._logged_q_lambda_outputs(
        play_grad, cls_grad, valid
    )
    loss = (
        delta[valid].sum()
        + online_q[valid].sum()
        + public_v.sum()
    )
    loss.backward()
    assert play_grad.grad is not None and torch.isfinite(play_grad.grad).all()
    assert torch.count_nonzero(play_grad.grad[valid]) > 0
    assert torch.count_nonzero(play_grad.grad[~valid]) == 0
    assert cls_grad.grad is not None and torch.count_nonzero(cls_grad.grad) > 0
    for name, parameter in model.named_parameters():
        if name.startswith("logged_q_lambda_"):
            assert parameter.grad is not None, name
            assert torch.isfinite(parameter.grad).all(), name
            assert torch.count_nonzero(parameter.grad) > 0, name


def test_logged_q_lambda_target_builder_recurrence_clip_and_ratio() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig
    from prnt.train import RolloutBuffer, TrainConfig, build_logged_q_lambda_targets

    t_steps, n_envs = 3, 2
    buf = RolloutBuffer(t_steps, n_envs, logged_q_lambda_dim=64)
    buf.rewards.copy_(torch.tensor([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]))
    buf.dones.zero_()
    buf.dones[1, 1] = True
    buf.actions.zero_()
    buf.action_mask[:, :, :8] = True
    buf.log_probs.fill_(-0.25)
    buf.logged_q_lambda_target_value.copy_(
        torch.tensor([[0.1, 0.1], [0.2, 0.2], [0.3, 0.3]])
    )
    buf.logged_q_lambda_target_v.copy_(
        torch.tensor([[0.05, 0.05], [0.06, 0.06], [0.07, 0.07]])
    )
    cfg = TrainConfig(
        gamma=0.9,
        logged_q_lambda_dim=64,
        logged_q_lambda_trace=0.5,
        logged_q_lambda_ratio_clip=1.0,
        logged_q_lambda_target_clip=10.0,
    )
    targets, mask, info = build_logged_q_lambda_targets(buf, cfg)
    # Env 0: t=2 is a non-terminal rollout boundary and stays masked; the
    # backwards trace therefore stops after t=1.  Env 1 terminates at t=1.
    expected_t1_env0 = 2.0 + 0.9 * 0.07
    residual_t1_env0 = expected_t1_env0 - 0.2
    residual_t0_env0 = 1.0 + 0.9 * 0.06 - 0.1
    expected_t0_env0 = 0.1 + residual_t0_env0 + 0.9 * 0.5 * residual_t1_env0
    expected_t1_env1 = 2.0
    residual_t1_env1 = expected_t1_env1 - 0.2
    residual_t0_env1 = residual_t0_env0
    expected_t0_env1 = 0.1 + residual_t0_env1 + 0.9 * 0.5 * residual_t1_env1
    assert mask.tolist() == [[True, True], [True, True], [False, False]]
    assert math.isclose(targets[1, 0].item(), expected_t1_env0, rel_tol=1e-6)
    assert math.isclose(targets[0, 0].item(), expected_t0_env0, rel_tol=1e-6)
    assert math.isclose(targets[1, 1].item(), expected_t1_env1, rel_tol=1e-6)
    assert math.isclose(targets[0, 1].item(), expected_t0_env1, rel_tol=1e-6)
    assert torch.count_nonzero(targets[~mask]) == 0
    assert info["ratio_mean"] == 1.0
    assert info["ratio_clipped_fraction"] == 0.0

    cfg2 = TrainConfig(
        gamma=0.9,
        logged_q_lambda_dim=64,
        logged_q_lambda_trace=0.5,
        logged_q_lambda_ratio_clip=2.0,
        logged_q_lambda_target_clip=1.0,
    )
    current = buf.log_probs + math.log(3.0)
    clamped_targets, clamped_mask, clamped_info = build_logged_q_lambda_targets(
        buf, cfg2, current_log_probs=current
    )
    assert torch.all(clamped_targets[clamped_mask].abs() <= 1.0 + 1e-6)
    assert clamped_info["ratio_mean"] > 2.9
    assert clamped_info["ratio_clipped_fraction"] == 1.0
    assert clamped_info["target_clip_fraction"] > 0.0


def test_logged_q_lambda_target_ema_sync() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig

    torch.manual_seed(905)
    model = BalatroEntityNet(
        ModelConfig(**COMMON, logged_q_lambda_dim=64)
    )
    old_first = model.logged_q_lambda_target_q0_weight.detach().clone()
    with torch.no_grad():
        model.logged_q_lambda_q_head[0].weight.add_(0.25)
        model.logged_q_lambda_q_head[2].weight.fill_(0.5)
        model.logged_q_lambda_v_head.weight.fill_(-0.1)
    model.sync_logged_q_lambda_target(0.9)
    assert torch.allclose(
        model.logged_q_lambda_target_q0_weight,
        0.9 * old_first + 0.1 * model.logged_q_lambda_q_head[0].weight,
    )
    assert torch.allclose(
        model.logged_q_lambda_target_q2_weight,
        torch.full_like(model.logged_q_lambda_target_q2_weight, 0.05),
    )
    assert torch.allclose(
        model.logged_q_lambda_target_v_weight,
        torch.full_like(model.logged_q_lambda_target_v_weight, -0.01),
    )


def test_logged_q_lambda_ppo_update_reports_and_trains_targets() -> None:
    from prnt.env import ACTION_DIM, D_PREVIEW, D_TOKEN, MAX_TOKENS, NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig
    from prnt.ppo import build_muon_adamw_optimizers
    from prnt.train import ModelEMA, RolloutBuffer, TrainConfig, frozen_loss_report, ppo_update

    torch.manual_seed(906)
    model = BalatroEntityNet(
        ModelConfig(**COMMON, logged_q_lambda_dim=64)
    )
    t_steps, n_envs = 3, 2
    buf = RolloutBuffer(
        t_steps, n_envs, temporal_memory_dim=0, logged_q_lambda_dim=64
    )
    buf.global_feats[:, :, 1] = 1.0
    buf.tok_valid[:, :, :10] = True
    buf.action_mask[:, :, :8] = True
    buf.actions.zero_()
    buf.rewards.copy_(torch.tensor([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]))
    buf.logged_q_lambda_target_value.copy_(
        torch.tensor([[0.2, 0.3], [0.4, 0.6], [0.7, 0.8]])
    )
    buf.logged_q_lambda_target_v.copy_(
        torch.tensor([[0.1, 0.1], [0.2, 0.2], [0.3, 0.3]])
    )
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
        logged_q_lambda_dim=64,
        logged_q_lambda_coef=0.05,
        logged_q_lambda_trace=0.5,
        logged_q_lambda_ratio_clip=1.0,
        logged_q_lambda_target_clip=10.0,
        logged_q_lambda_target_ema=0.9,
        future_coef=0.0,
        aux_coef=0.0,
        money_coef=0.0,
        sil_coef=0.0,
        cf_bc_coef=0.0,
        target_kl=0.0,
    )
    before_q2 = model.logged_q_lambda_q_head[-1].weight.detach().clone()
    before_target = model.logged_q_lambda_target_q2_weight.detach().clone()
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
    assert stats["logged_q_lambda_loss"] > 0.0
    assert stats["logged_q_lambda_baseline_loss"] > 0.0
    assert stats["logged_q_lambda_target_std"] > 0.0
    assert stats["logged_q_lambda_target_valid_fraction"] > 0.0
    assert stats["logged_q_lambda_ratio_mean"] == 1.0
    assert stats["logged_q_lambda_ratio_clipped_fraction"] == 0.0
    assert stats["logged_q_lambda_advantage_std"] >= 0.0
    assert not torch.equal(before_q2, model.logged_q_lambda_q_head[-1].weight)
    assert not torch.equal(
        before_target, model.logged_q_lambda_target_q2_weight
    )
    inert = frozen_loss_report(cfg, model, ("logged_q_lambda_",))
    assert not any(item.startswith("logged_q_lambda_coef") for item in inert)


def test_logged_q_lambda_validation_rejects_async() -> None:
    from prnt.train import TrainConfig, train

    cfg = TrainConfig(
        logged_q_lambda_dim=64,
        logged_q_lambda_coef=0.05,
        async_rollout=True,
        num_envs=1,
        rollout_steps=1,
        total_steps=1,
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        d_subset=16,
    )
    try:
        train(cfg)
    except ValueError as exc:
        assert "logged Q(lambda)" in str(exc)
    else:
        raise AssertionError("async rollout must fail closed")
