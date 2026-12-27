"""Regression tests for the RUDDER rollout-segment credit adapter."""
from __future__ import annotations

import inspect

import torch


COMMON = dict(
    d_model=32,
    n_layers=1,
    n_heads=4,
    d_ff=64,
    d_subset=16,
    num_value_bins=8,
    value_min=-0.5,
    value_max=9.0,
)


def _model_inputs():
    from prnt.env import (
        ACTION_DIM,
        D_GLOBAL,
        D_PREVIEW,
        D_PRIV,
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
    priv = torch.zeros(1, D_PRIV)
    return g, valid, kind, center, slot, feats, previews, mask, priv


def _segment_inputs(t_steps: int = 4, n_envs: int = 2):
    global_feats = torch.randn(t_steps, n_envs, 479)
    actions = torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7]], dtype=torch.long)
    target = torch.zeros(t_steps, n_envs)
    mask = torch.zeros(t_steps, n_envs, dtype=torch.bool)
    starts = torch.zeros(t_steps, n_envs, dtype=torch.bool)
    seg_id = torch.zeros(t_steps, n_envs, dtype=torch.long)
    target[:2, 0] = 1.0
    mask[:2, 0] = True
    starts[0, 0] = True
    seg_id[:2, 0] = 0
    target[:, 1] = 2.0
    mask[:, 1] = True
    starts[0, 1] = True
    seg_id[:, 1] = 1
    return global_feats, actions, target, mask, starts, seg_id


def test_rudder_disabled_exact_keys_and_enabled_adam_only() -> None:
    from prnt.env import ACTION_DIM, D_GLOBAL
    from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat
    from prnt.ppo import build_muon_adamw_optimizers

    torch.manual_seed(1001)
    base = BalatroEntityNet(ModelConfig(**COMMON)).eval()
    assert not any(k.startswith("rudder_credit_") for k in base.state_dict())
    adapted = BalatroEntityNet(
        ModelConfig(**COMMON, rudder_credit_dim=32)
    ).eval()
    new_keys = {
        k for k in adapted.state_dict() if k.startswith("rudder_credit_")
    }
    assert new_keys == {
        "rudder_credit_alpha",
        "rudder_credit_feature_proj.weight",
        "rudder_credit_feature_proj.bias",
        "rudder_credit_action_embed.weight",
        "rudder_credit_return_gru.weight_ih",
        "rudder_credit_return_gru.weight_hh",
        "rudder_credit_return_gru.bias_ih",
        "rudder_credit_return_gru.bias_hh",
        "rudder_credit_return_head.weight",
        "rudder_credit_return_head.bias",
    }
    load_state_dict_compat(adapted, base.state_dict())
    assert torch.count_nonzero(adapted.rudder_credit_alpha) == 0
    expected = (
        D_GLOBAL * 32 + 32
        + ACTION_DIM * 16
        + 3 * (32 * 48 + 32 * 32 + 32 + 32)
        + 32 + 1
        + 1
    )
    assert sum(
        p.numel()
        for n, p in adapted.named_parameters()
        if n.startswith("rudder_credit_")
    ) == expected

    muon, adamw = build_muon_adamw_optimizers(adapted)
    prefix_ids = {
        id(p)
        for n, p in adapted.named_parameters()
        if n.startswith("rudder_credit_")
    }
    muon_ids = {id(p) for g in muon.param_groups for p in g["params"]}
    adam_ids = {id(p) for g in adamw.param_groups for p in g["params"]}
    assert prefix_ids <= adam_ids
    assert prefix_ids.isdisjoint(muon_ids)

    args = _model_inputs()
    with torch.inference_mode():
        expected_out = base(*args)
        actual_out = adapted(*args)
    for left, right in zip(actual_out, expected_out):
        assert torch.equal(left, right)


def test_build_rudder_targets_completed_segments_and_boundaries() -> None:
    from prnt.train import build_rudder_credit_targets

    rewards = torch.tensor(
        [
            [1.0, 1.0],
            [2.0, 1.0],
            [100.0, 2.0],
            [4.0, 3.0],
            [5.0, 4.0],
            [6.0, 5.0],
        ]
    )
    dones = torch.zeros(6, 2, dtype=torch.bool)
    dones[1, 0] = True
    dones[4, 0] = True
    dones[2, 1] = True
    valid = torch.tensor(
        [
            [True, True],
            [False, True],
            [False, False],
            [True, True],
            [False, True],
            [True, True],
        ]
    )
    target, mask, starts, seg_id = build_rudder_credit_targets(
        rewards, dones, valid, target_clip=20.0
    )
    assert mask[:, 0].tolist() == [True, True, False, True, True, False]
    assert target[:2, 0].tolist() == [3.0, 3.0]
    assert target[3:5, 0].tolist() == [9.0, 9.0]
    assert torch.count_nonzero(target[~mask]) == 0
    assert mask[:, 1].tolist() == [True, True, True, False, False, False]
    assert target[:3, 1].tolist() == [4.0, 4.0, 4.0]
    assert starts[0].tolist() == [True, True]
    assert starts[2, 0] and starts[3, 0] and starts[3, 1]
    assert seg_id[0, 0] != seg_id[0, 1]
    assert seg_id[0, 0] == seg_id[1, 0]


def test_rudder_sequence_centers_each_segment_and_is_finite() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig

    torch.manual_seed(1002)
    model = BalatroEntityNet(ModelConfig(**COMMON, rudder_credit_dim=32))
    global_feats, actions, target, mask, starts, seg_id = _segment_inputs()
    global_feats[0, 0, 0] = float("nan")
    pred, centered, loss = model.rudder_credit_sequence(
        global_feats, actions, target, mask, starts, seg_id
    )
    assert pred.shape == centered.shape == (4, 2)
    assert torch.isfinite(pred).all() and torch.isfinite(centered).all()
    assert torch.isfinite(loss)
    assert torch.count_nonzero(centered[~mask]) == 0
    assert abs(float(centered[:2, 0].sum().item())) < 1e-5
    assert abs(float(centered[:, 1].sum().item())) < 1e-5

    # Global segment IDs must index directly into T*N without a per-env
    # offset; otherwise large parallel batches walk past the flat table.
    wide_g = torch.randn(2, 4, 479)
    wide_actions = torch.zeros(2, 4, dtype=torch.long)
    wide_target = torch.ones(2, 4)
    wide_mask = torch.ones(2, 4, dtype=torch.bool)
    wide_starts = torch.zeros(2, 4, dtype=torch.bool)
    wide_starts[0] = True
    wide_ids = torch.arange(4, dtype=torch.long).view(1, 4).expand(2, 4)
    wide_pred, wide_centered, wide_loss = model.rudder_credit_sequence(
        wide_g,
        wide_actions,
        wide_target,
        wide_mask,
        wide_starts,
        wide_ids,
    )
    assert torch.isfinite(wide_pred).all()
    assert torch.isfinite(wide_centered).all()
    assert torch.isfinite(wide_loss)

    loss.backward()
    for name, p in model.named_parameters():
        if name.startswith("rudder_credit_") and name != "rudder_credit_alpha":
            assert p.grad is not None
            assert torch.isfinite(p.grad).all()
            assert torch.count_nonzero(p.grad) > 0


def test_prepare_rudder_rewards_zero_alpha_exact_and_sum_preserved() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig
    from prnt.train import RolloutBuffer, TrainConfig, prepare_rudder_credit_rewards

    torch.manual_seed(1003)
    model = BalatroEntityNet(ModelConfig(**COMMON, rudder_credit_dim=32))
    buf = RolloutBuffer(6, 2)
    buf.rewards.copy_(
        torch.tensor(
            [
                [1.0, 1.0],
                [2.0, 1.0],
                [100.0, 2.0],
                [4.0, 3.0],
                [5.0, 4.0],
                [6.0, 5.0],
            ]
        )
    )
    buf.dones.zero_()
    buf.dones[1, 0] = buf.dones[4, 0] = buf.dones[2, 1] = True
    buf.world_model_valid.copy_(
        torch.tensor(
            [
                [True, True],
                [False, True],
                [False, False],
                [True, True],
                [False, True],
                [True, True],
            ]
        )
    )
    buf.global_feats.normal_()
    buf.actions.zero_()
    cfg = TrainConfig(rudder_credit_dim=32, rudder_credit_coef=0.05)
    raw = buf.rewards.clone()
    rw0, info0 = prepare_rudder_credit_rewards(model, buf, cfg, torch.device("cpu"))
    assert torch.equal(rw0, raw)
    assert info0["segment_count"] == 3.0
    assert info0["alpha"] == 0.0
    assert not torch.equal(buf.rudder_centered_contribution, torch.zeros(6, 2))

    with torch.no_grad():
        model.rudder_credit_alpha.fill_(0.5)
    rw1, info1 = prepare_rudder_credit_rewards(model, buf, cfg, torch.device("cpu"))
    assert info1["alpha"] > 0.4
    for n, positions in ((0, [0, 1]), (0, [3, 4]), (1, [0, 1, 2])):
        assert abs(
            float(rw1[positions, n].sum().item() - raw[positions, n].sum().item())
        ) < 1e-5
    assert torch.equal(rw1[~buf.rudder_return_mask], raw[~buf.rudder_return_mask])


def test_rudder_ppo_update_trains_head_and_alpha() -> None:
    from prnt.env import ACTION_DIM, D_PREVIEW, D_TOKEN, MAX_TOKENS, NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig
    from prnt.ppo import build_muon_adamw_optimizers
    from prnt.train import (
        ModelEMA,
        RolloutBuffer,
        TrainConfig,
        frozen_loss_report,
        prepare_rudder_credit_rewards,
        ppo_update,
    )

    torch.manual_seed(1004)
    model = BalatroEntityNet(ModelConfig(**COMMON, rudder_credit_dim=32))
    t_steps, n_envs = 3, 2
    buf = RolloutBuffer(t_steps, n_envs)
    buf.global_feats.normal_(std=0.1)
    buf.tok_valid[:, :, :10] = True
    buf.action_mask[:, :, :8] = True
    buf.actions.zero_()
    buf.rewards.copy_(torch.tensor([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]))
    buf.world_model_valid.copy_(
        torch.tensor([[True, True], [True, True], [False, False]])
    )
    buf.dones[:, :] = False
    buf.dones[-1, :] = True
    cfg = TrainConfig(
        num_envs=n_envs,
        rollout_steps=t_steps,
        minibatch_size=t_steps * n_envs,
        microbatch_size=t_steps * n_envs,
        ppo_epochs=1,
        rudder_credit_dim=32,
        rudder_credit_coef=0.05,
        future_coef=0.0,
        aux_coef=0.0,
        money_coef=0.0,
        sil_coef=0.0,
        cf_bc_coef=0.0,
        target_kl=0.0,
    )
    _, _ = prepare_rudder_credit_rewards(model, buf, cfg, torch.device("cpu"))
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
    adv = buf.rudder_centered_contribution.clone()
    before_head = model.rudder_credit_return_head.weight.detach().clone()
    before_alpha = model.rudder_credit_alpha.detach().clone()
    opt_muon, opt_adam = build_muon_adamw_optimizers(model)
    ema = ModelEMA(model)
    stats = ppo_update(
        model,
        opt_muon,
        opt_adam,
        ema,
        buf,
        adv,
        torch.zeros(t_steps, n_envs),
        cfg,
        torch.device("cpu"),
    )
    assert stats["rudder_credit_return_loss"] >= 0.0
    assert stats["rudder_credit_alpha"] != 0.0
    assert stats["rudder_credit_segment_count"] == 2.0
    assert not torch.equal(before_head, model.rudder_credit_return_head.weight)
    assert not torch.equal(before_alpha, model.rudder_credit_alpha)
    inert = frozen_loss_report(cfg, model, ("rudder_credit_",))
    assert not any(item.startswith("rudder_credit_coef") for item in inert)


def test_rudder_privacy_audit_and_resume_whitelist() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig
    from prnt.train import _ZERO_INIT_NUMERIC_UPGRADES

    assert "rudder_credit_dim" in _ZERO_INIT_NUMERIC_UPGRADES
    source = inspect.getsource(BalatroEntityNet.rudder_credit_sequence)
    forbidden = (
        "priv_feats",
        "cls_priv",
        "v_tac",
        "v_mac",
        "aux_head",
    )
    assert all(token not in source for token in forbidden)
    for bad in (-1, 16, 64):
        try:
            BalatroEntityNet(ModelConfig(**COMMON, rudder_credit_dim=bad))
        except ValueError as exc:
            assert "rudder_credit_dim" in str(exc)
        else:
            raise AssertionError(f"invalid RUDDER width accepted: {bad}")
