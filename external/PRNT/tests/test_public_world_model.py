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


def test_public_world_model_disabled_and_adam_only() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat
    from prnt.ppo import build_muon_adamw_optimizers

    torch.manual_seed(701)
    base = BalatroEntityNet(ModelConfig(**COMMON))
    adapted = BalatroEntityNet(
        ModelConfig(**COMMON, public_world_model_dim=12)
    )
    assert not any(
        key.startswith("public_world_model_") for key in base.state_dict()
    )
    load_state_dict_compat(adapted, base.state_dict())
    new_keys = {
        key
        for key in adapted.state_dict()
        if key.startswith("public_world_model_")
    }
    assert new_keys == {
        "public_world_model_transition_head.0.weight",
        "public_world_model_transition_head.0.bias",
        "public_world_model_transition_head.2.weight",
        "public_world_model_transition_head.2.bias",
        "public_world_model_utility",
        "public_world_model_bias",
    }
    assert torch.count_nonzero(adapted.public_world_model_utility) == 0
    assert torch.count_nonzero(adapted.public_world_model_bias) == 0
    assert sum(
        p.numel()
        for name, p in adapted.named_parameters()
        if name.startswith("public_world_model_")
    ) == 953  # ds=16: (512+32) + (384+12) + 12 + 1

    muon, adamw = build_muon_adamw_optimizers(adapted)
    prefix_ids = {
        id(p)
        for name, p in adapted.named_parameters()
        if name.startswith("public_world_model_")
    }
    muon_ids = {id(p) for group in muon.param_groups for p in group["params"]}
    adamw_ids = {id(p) for group in adamw.param_groups for p in group["params"]}
    assert prefix_ids <= adamw_ids
    assert prefix_ids.isdisjoint(muon_ids)

    with pytest.raises(ValueError, match="fixed K=12"):
        BalatroEntityNet(ModelConfig(**COMMON, public_world_model_dim=11))


def test_public_world_model_preserves_parent_and_coexists_with_extras() -> None:
    from prnt.env import NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat

    torch.manual_seed(702)
    base = BalatroEntityNet(ModelConfig(**COMMON)).eval()
    adapted = BalatroEntityNet(
        ModelConfig(
            **COMMON,
            temporal_memory_dim=16,
            successor_future_dim=8,
            public_world_model_dim=12,
        )
    ).eval()
    load_state_dict_compat(adapted, base.state_dict())
    args = _model_inputs()
    memory = torch.zeros(1, 16)
    with torch.inference_mode():
        expected = base(*args)
        historical = adapted(*args)
        expanded = adapted(
            *args,
            temporal_memory=memory,
            return_temporal_memory=True,
            return_successor=True,
            return_world_model=True,
        )
    assert len(historical) == 7
    assert len(expanded) == 10
    assert all(torch.equal(a, b) for a, b in zip(historical, expected))
    assert all(torch.equal(a, b) for a, b in zip(expanded[:7], expected))
    assert expanded[7].shape == (1, 16)
    assert expanded[8].shape == (1, NUM_SUBSETS, 8)
    assert expanded[9].shape == (1, NUM_SUBSETS, 12)
    assert torch.isfinite(expanded[9]).all()

    with torch.no_grad():
        adapted.public_world_model_utility.fill_(0.1)
        adapted.public_world_model_bias.fill_(0.07)
        opened = adapted(*args)
    assert torch.count_nonzero(
        opened[0][:, :NUM_SUBSETS] - expected[0][:, :NUM_SUBSETS]
    ) > 0
    assert torch.equal(opened[0][:, NUM_SUBSETS:], expected[0][:, NUM_SUBSETS:])
    assert torch.count_nonzero(
        opened[6][:, :NUM_SUBSETS] - expected[6][:, :NUM_SUBSETS]
    ) > 0
    assert torch.equal(opened[6][:, NUM_SUBSETS:], expected[6][:, NUM_SUBSETS:])


def test_public_world_model_mask_nan_and_all_new_gradients() -> None:
    from prnt.env import NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig

    torch.manual_seed(703)
    model = BalatroEntityNet(
        ModelConfig(**COMMON, public_world_model_dim=12)
    )
    play_h = torch.randn(2, NUM_SUBSETS, 16, requires_grad=True)
    valid = torch.zeros(2, NUM_SUBSETS, dtype=torch.bool)
    valid[0, :17] = True
    valid[1, 3:9] = True

    prediction, score = model._public_world_model_play_predictions(
        play_h, valid
    )
    assert prediction.shape == (2, NUM_SUBSETS, 12)
    assert torch.equal(score, torch.zeros_like(score))
    assert torch.count_nonzero(prediction[~valid]) == 0

    poisoned = play_h.detach().clone()
    poisoned[~valid] = float("nan")
    with torch.no_grad():
        model.public_world_model_utility.fill_(0.1)
        model.public_world_model_bias.fill_(0.07)
        prediction, score = model._public_world_model_play_predictions(
            poisoned, valid
        )
    assert torch.isfinite(prediction).all()
    assert torch.isfinite(score).all()
    assert torch.count_nonzero(prediction[~valid]) == 0
    assert torch.count_nonzero(score[~valid]) == 0

    model.zero_grad(set_to_none=True)
    prediction, score = model._public_world_model_play_predictions(
        play_h, valid
    )
    ((prediction[valid] ** 2).mean() + score[valid].sum()).backward()
    assert play_h.grad is not None
    assert torch.isfinite(play_h.grad).all()
    assert torch.count_nonzero(play_h.grad[valid]) > 0
    assert torch.count_nonzero(play_h.grad[~valid]) == 0
    for name, parameter in model.named_parameters():
        if name.startswith("public_world_model_"):
            assert parameter.grad is not None, name
            assert torch.isfinite(parameter.grad).all(), name
            assert torch.count_nonzero(parameter.grad) > 0, name


def test_build_world_model_targets_alignment_mask_and_nan() -> None:
    from prnt.env import D_GLOBAL
    from prnt.train import (
        PUBLIC_WORLD_MODEL_GLOBAL_INDICES,
        build_world_model_targets,
    )

    t_steps, n_envs = 4, 2
    gf = torch.zeros(t_steps, n_envs, D_GLOBAL)
    for t in range(t_steps):
        for j, idx in enumerate(PUBLIC_WORLD_MODEL_GLOBAL_INDICES):
            gf[t, :, idx] = 0.01 * (j + 1) * t
    dones = torch.zeros(t_steps, n_envs, dtype=torch.bool)
    dones[1, 1] = True
    transition_valid = torch.ones(t_steps, n_envs, dtype=torch.bool)
    transition_valid[0, 1] = False
    target, mask = build_world_model_targets(gf, dones, transition_valid)
    assert target.shape == (t_steps, n_envs, 12)
    assert mask[:, 0].tolist() == [True, True, True, False]
    # Row 2 starts inside the new episode after the terminal row 1, so the
    # transition 2->3 is valid again while 0->1 and 1->2 stay masked.
    assert mask[:, 1].tolist() == [False, False, True, False]
    for j in range(12):
        assert target[0, 0, j].item() == pytest.approx(
            0.01 * (j + 1)
        )
    assert torch.count_nonzero(target[~mask]) == 0

    broken = gf.clone()
    broken[1, 0, PUBLIC_WORLD_MODEL_GLOBAL_INDICES[0]] = float("nan")
    dirty_target, _ = build_world_model_targets(
        broken, dones, transition_valid
    )
    assert torch.isfinite(dirty_target).all()
    assert dirty_target[0, 0, 0].clamp(-4.0, 4.0).item() == dirty_target[0, 0, 0].item()


def test_public_world_model_frozen_loss_report() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig
    from prnt.train import TrainConfig, frozen_loss_report

    model = BalatroEntityNet(
        ModelConfig(**COMMON, public_world_model_dim=12)
    )
    cfg = TrainConfig(
        public_world_model_dim=12,
        public_world_model_coef=0.05,
        future_coef=0.05,
        successor_future_coef=0.0,
        aux_coef=0.0,
        money_coef=0.0,
        ante_aux_coef=0.0,
        endless_aux_coef=0.0,
    )
    inert = frozen_loss_report(cfg, model, ("public_world_model_",))
    assert not any(name.startswith("public_world_model_coef") for name in inert)
    assert not any(name.startswith("future_coef") for name in inert)


def test_public_world_model_privacy_boundary() -> None:
    from prnt.model import BalatroEntityNet
    from prnt.train import build_world_model_targets

    model_src = inspect.getsource(
        BalatroEntityNet._public_world_model_play_predictions
    )
    target_src = inspect.getsource(build_world_model_targets)
    forbidden = ("priv_feats", "cls_priv", "v_tac", "v_mac", "aux_head")
    assert all(token not in model_src for token in forbidden)
    assert all(token not in target_src for token in forbidden)


def test_public_world_model_ppo_update_reports_metrics_and_backprops_loss() -> None:
    from prnt.env import (
        ACTION_DIM,
        D_PREVIEW,
        D_TOKEN,
        MAX_TOKENS,
        NUM_SUBSETS,
    )
    from prnt.model import BalatroEntityNet, ModelConfig
    from prnt.ppo import build_muon_adamw_optimizers
    from prnt.train import (
        PUBLIC_WORLD_MODEL_FEATURE_NAMES,
        ModelEMA,
        RolloutBuffer,
        TrainConfig,
        ppo_update,
    )

    torch.manual_seed(705)
    model = BalatroEntityNet(
        ModelConfig(**COMMON, public_world_model_dim=12)
    )
    t_steps, n_envs = 3, 2
    buf = RolloutBuffer(t_steps, n_envs, temporal_memory_dim=0)
    buf.global_feats[:, :, 1] = 1.0
    buf.tok_valid[:, :, :10] = True
    buf.action_mask[:, :, :8] = True
    buf.actions.zero_()
    buf.world_model_target[:] = (
        torch.arange(12, dtype=torch.float32).view(1, 1, 12) * 0.01
    )
    buf.world_model_mask.fill_(True)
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
        public_world_model_dim=12,
        public_world_model_coef=0.05,
        future_coef=0.0,
        successor_future_coef=0.0,
        aux_coef=0.0,
        money_coef=0.0,
        sil_coef=0.0,
        cf_bc_coef=0.0,
        target_kl=0.0,
    )
    opt_muon, opt_adam = build_muon_adamw_optimizers(model)
    ema = ModelEMA(model)
    adv = torch.tensor([[1.0, -1.0], [-1.0, 1.0], [1.0, -1.0]])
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
    assert stats["world_model_loss"] > 0.0
    for name in PUBLIC_WORLD_MODEL_FEATURE_NAMES:
        assert stats[f"world_model_feature_loss_{name}"] > 0.0
    assert "world_model_utility_l2" in stats
    assert "world_model_bias_abs" in stats
    assert any(
        p.grad is not None and torch.count_nonzero(p.grad) > 0
        for name, p in model.named_parameters()
        if name.startswith("public_world_model_transition_head.")
    )
