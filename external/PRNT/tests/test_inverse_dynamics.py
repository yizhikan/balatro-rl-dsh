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


def test_inverse_dynamics_disabled_adam_and_resume_upgrade() -> None:
    from dataclasses import asdict

    from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat
    from prnt.ppo import build_muon_adamw_optimizers
    from prnt.train import _zero_init_resume_upgrades

    torch.manual_seed(801)
    base = BalatroEntityNet(ModelConfig(**COMMON))
    adapted = BalatroEntityNet(
        ModelConfig(**COMMON, inverse_dynamics_dim=8)
    )
    assert not any(
        key.startswith("inverse_dynamics_") for key in base.state_dict()
    )
    load_state_dict_compat(adapted, base.state_dict())
    keys = {
        key for key in adapted.state_dict() if key.startswith("inverse_dynamics_")
    }
    assert keys == {
        "inverse_dynamics_current_proj.weight",
        "inverse_dynamics_next_proj.weight",
        "inverse_dynamics_inv_proj.0.weight",
        "inverse_dynamics_inv_proj.0.bias",
        "inverse_dynamics_action_proj.weight",
        "inverse_dynamics_gate",
    }
    assert torch.count_nonzero(adapted.inverse_dynamics_gate) == 0
    # H=8, d=32, ds=16: 256 + 256 + (24*8+8) + 128 + 1
    assert sum(
        p.numel()
        for name, p in adapted.named_parameters()
        if name.startswith("inverse_dynamics_")
    ) == 841

    muon, adamw = build_muon_adamw_optimizers(adapted)
    ids = {
        id(p)
        for name, p in adapted.named_parameters()
        if name.startswith("inverse_dynamics_")
    }
    assert ids <= {id(p) for g in adamw.param_groups for p in g["params"]}
    assert ids.isdisjoint({id(p) for g in muon.param_groups for p in g["params"]})

    saved = {"inverse_dynamics_dim": 0}
    mismatch = {"inverse_dynamics_dim": (0, 8)}
    upgraded = _zero_init_resume_upgrades(
        saved,
        ModelConfig(**COMMON, inverse_dynamics_dim=8),
        mismatch,
    )
    assert upgraded == {"inverse_dynamics_dim": (0, 8)}
    assert mismatch == {}
    assert asdict(ModelConfig(**COMMON))["inverse_dynamics_dim"] == 0


def test_inverse_dynamics_preserves_parent_and_extra_order() -> None:
    from prnt.env import NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat

    torch.manual_seed(802)
    base = BalatroEntityNet(ModelConfig(**COMMON)).eval()
    adapted = BalatroEntityNet(
        ModelConfig(
            **COMMON,
            temporal_memory_dim=16,
            successor_future_dim=8,
            temporal_cpc_dim=8,
            inverse_dynamics_dim=8,
        )
    ).eval()
    load_state_dict_compat(adapted, base.state_dict())
    args = _model_inputs()
    with torch.inference_mode():
        expected = base(*args)
        historical = adapted(*args)
        expanded = adapted(
            *args,
            temporal_memory=torch.zeros(1, 16),
            return_temporal_memory=True,
            return_successor=True,
            return_temporal_cpc_latent=True,
            return_inverse_dynamics_action_embed=True,
        )
    assert len(historical) == 7 and len(expanded) == 11
    assert all(torch.equal(a, b) for a, b in zip(historical, expected))
    assert all(torch.equal(a, b) for a, b in zip(expanded[:7], expected))
    assert expanded[7].shape == (1, 16)
    assert expanded[8].shape == (1, NUM_SUBSETS, 8)
    assert expanded[9].shape == (1, COMMON["d_model"])
    assert expanded[10].shape == (1, NUM_SUBSETS, 8)
    assert torch.isfinite(expanded[9]).all()
    assert torch.isfinite(expanded[10]).all()

    # Inverse dynamics alone must still be able to expose its public latent,
    # even when temporal CPC itself is disabled.
    inverse_only = BalatroEntityNet(
        ModelConfig(**COMMON, inverse_dynamics_dim=8)
    ).eval()
    load_state_dict_compat(inverse_only, base.state_dict())
    with torch.inference_mode():
        latent_out = inverse_only(
            *args,
            return_temporal_cpc_latent=True,
            return_inverse_dynamics_action_embed=True,
        )
    assert len(latent_out) == 9
    assert latent_out[7].shape == (1, COMMON["d_model"])
    assert latent_out[8].shape == (1, NUM_SUBSETS, 8)
    assert all(torch.equal(a, b) for a, b in zip(latent_out[:7], expected))

    with torch.no_grad():
        adapted.inverse_dynamics_gate.fill_(0.05)
        opened = adapted(*args)
    assert torch.isfinite(opened[0]).all()
    assert torch.count_nonzero(
        opened[0][:, :NUM_SUBSETS] - expected[0][:, :NUM_SUBSETS]
    ) > 0
    assert torch.equal(opened[0][:, NUM_SUBSETS:], expected[0][:, NUM_SUBSETS:])
    assert torch.equal(opened[6], expected[6])


def test_inverse_dynamics_mask_nan_and_all_new_gradients() -> None:
    from prnt.env import NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig

    torch.manual_seed(803)
    model = BalatroEntityNet(
        ModelConfig(**COMMON, inverse_dynamics_dim=8)
    )
    public_cls = torch.randn(2, COMMON["d_model"], requires_grad=True)
    play_h = torch.randn(2, NUM_SUBSETS, COMMON["d_subset"], requires_grad=True)
    valid = torch.zeros(2, NUM_SUBSETS, dtype=torch.bool)
    valid[0, :17] = True
    valid[1, 3:11] = True

    poisoned_h = play_h.detach().clone()
    poisoned_h[~valid] = float("nan")
    with torch.no_grad():
        model.inverse_dynamics_gate.fill_(0.05)
        u_cur0, emb0, delta0 = model._inverse_dynamics_policy_outputs(
            public_cls.detach(), poisoned_h, valid
        )
    assert u_cur0.shape == (2, 8)
    assert emb0.shape == (2, NUM_SUBSETS, 8)
    assert delta0.shape == (2, NUM_SUBSETS)
    assert torch.isfinite(u_cur0).all()
    assert torch.isfinite(emb0).all() and torch.isfinite(delta0).all()
    assert torch.count_nonzero(emb0[~valid]) == 0
    assert torch.count_nonzero(delta0[~valid]) == 0

    next_cls = torch.randn(2, COMMON["d_model"])
    model.zero_grad(set_to_none=True)
    u_cur, action_embed, policy_delta = model._inverse_dynamics_policy_outputs(
        public_cls, play_h, valid
    )
    _, _, inv_features = model.inverse_dynamics_project_transition(
        public_cls.detach(), next_cls
    )
    invite_scores = torch.einsum("bd,bnd->bn", inv_features, action_embed)
    loss = (
        policy_delta[valid].sum()
        + invite_scores[0, 0]
        + invite_scores[1, 3]
        + 0.01 * u_cur.square().mean()
    )
    loss.backward()
    assert public_cls.grad is not None and torch.isfinite(public_cls.grad).all()
    assert torch.count_nonzero(public_cls.grad) > 0
    assert play_h.grad is not None and torch.isfinite(play_h.grad).all()
    assert torch.count_nonzero(play_h.grad[valid]) > 0
    assert torch.count_nonzero(play_h.grad[~valid]) == 0
    for name, parameter in model.named_parameters():
        if name.startswith("inverse_dynamics_"):
            assert parameter.grad is not None, name
            assert torch.isfinite(parameter.grad).all(), name
            assert torch.count_nonzero(parameter.grad) > 0, name


def test_build_inverse_dynamics_transition_inputs_alignment_and_mask() -> None:
    from prnt.train import build_inverse_dynamics_transition_inputs

    latents = torch.arange(4 * 2 * 3, dtype=torch.float32).reshape(4, 2, 3)
    dones = torch.zeros(4, 2, dtype=torch.bool)
    dones[1, 1] = True
    transition_valid = torch.ones(4, 2, dtype=torch.bool)
    transition_valid[0, 1] = False
    successor, mask = build_inverse_dynamics_transition_inputs(
        latents, dones, transition_valid
    )
    assert successor.shape == latents.shape and mask.shape == (4, 2)
    assert mask[:, 0].tolist() == [True, True, True, False]
    assert mask[:, 1].tolist() == [False, False, True, False]
    assert torch.equal(successor[0, 0], latents[1, 0])
    assert torch.equal(successor[2, 1], latents[3, 1])
    assert torch.count_nonzero(successor[~mask]) == 0

    poisoned = latents.clone()
    poisoned[1, 0] = float("nan")
    clean, _ = build_inverse_dynamics_transition_inputs(
        poisoned, dones, transition_valid
    )
    assert torch.isfinite(clean).all()


def test_inverse_dynamics_frozen_loss_report() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig
    from prnt.train import TrainConfig, frozen_loss_report

    model = BalatroEntityNet(
        ModelConfig(**COMMON, inverse_dynamics_dim=8)
    )
    cfg = TrainConfig(
        inverse_dynamics_dim=8,
        inverse_dynamics_coef=0.05,
        future_coef=0.0,
        successor_future_coef=0.0,
        public_world_model_coef=0.0,
        temporal_cpc_coef=0.0,
        quantile_risk_coef=0.0,
        aux_coef=0.0,
        money_coef=0.0,
        ante_aux_coef=0.0,
        endless_aux_coef=0.0,
    )
    inert = frozen_loss_report(cfg, model, ("inverse_dynamics_",))
    assert not any(name.startswith("inverse_dynamics_coef") for name in inert)


def test_inverse_dynamics_privacy_boundary() -> None:
    from prnt.model import BalatroEntityNet
    from prnt.train import build_inverse_dynamics_transition_inputs

    sources = "\n".join(
        inspect.getsource(method)
        for method in (
            BalatroEntityNet.inverse_dynamics_project_transition,
            BalatroEntityNet._inverse_dynamics_action_embeddings,
            BalatroEntityNet._inverse_dynamics_policy_outputs,
            build_inverse_dynamics_transition_inputs,
        )
    )
    forbidden = ("priv_feats", "cls_priv", "v_tac", "v_mac", "aux_head")
    assert all(token not in sources for token in forbidden)


def test_inverse_dynamics_ppo_update_reports_metrics_and_trains_adapter() -> None:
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

    torch.manual_seed(804)
    model = BalatroEntityNet(
        ModelConfig(**COMMON, inverse_dynamics_dim=8)
    )
    t_steps, n_envs = 4, 2
    buf = RolloutBuffer(
        t_steps,
        n_envs,
        temporal_memory_dim=0,
        temporal_cpc_latent_dim=COMMON["d_model"],
    )
    buf.global_feats[:, :, 1] = 1.0
    buf.tok_valid[:, :, :10] = True
    buf.action_mask[:, :, :8] = True
    buf.actions[:, 0] = torch.arange(t_steps) % 3
    buf.actions[:, 1] = (torch.arange(t_steps) + 1) % 3
    buf.temporal_cpc_latent[:] = torch.randn(
        t_steps, n_envs, COMMON["d_model"]
    )
    buf.world_model_valid.fill_(True)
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
    before = {
        name: p.detach().clone()
        for name, p in model.named_parameters()
        if name.startswith("inverse_dynamics_")
    }
    cfg = TrainConfig(
        num_envs=n_envs,
        rollout_steps=t_steps,
        minibatch_size=t_steps * n_envs,
        microbatch_size=t_steps * n_envs,
        ppo_epochs=1,
        inverse_dynamics_dim=8,
        inverse_dynamics_coef=0.05,
        future_coef=0.0,
        successor_future_coef=0.0,
        public_world_model_coef=0.0,
        quantile_risk_coef=0.0,
        temporal_cpc_coef=0.0,
        aux_coef=0.0,
        money_coef=0.0,
        sil_coef=0.0,
        cf_bc_coef=0.0,
        target_kl=0.0,
    )
    opt_muon, opt_adam = build_muon_adamw_optimizers(model)
    ema = ModelEMA(model)
    adv = torch.tensor(
        [[1.0, -1.0], [-1.0, 1.0], [1.0, -0.5], [-0.5, 1.0]]
    )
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
    assert stats["inverse_dynamics_loss"] > 0.0
    assert 0.0 <= stats["inverse_dynamics_acc"] <= 1.0
    assert 0.0 <= stats["inverse_dynamics_top5"] <= 1.0
    assert stats["inverse_dynamics_top5"] >= stats["inverse_dynamics_acc"]
    assert stats["inverse_dynamics_confidence"] > 0.0
    assert stats["inverse_dynamics_entropy"] > 0.0
    assert "inverse_dynamics_gate" in stats
    assert any(
        not torch.equal(before[name], p.detach())
        for name, p in model.named_parameters()
        if name.startswith("inverse_dynamics_")
    )
