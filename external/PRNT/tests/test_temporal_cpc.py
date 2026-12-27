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


def test_temporal_cpc_disabled_by_default_and_adam_only() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat
    from prnt.ppo import build_muon_adamw_optimizers

    torch.manual_seed(701)
    base = BalatroEntityNet(ModelConfig(**COMMON))
    adapted = BalatroEntityNet(ModelConfig(**COMMON, temporal_cpc_dim=8))
    assert not any(key.startswith("temporal_cpc_") for key in base.state_dict())
    load_state_dict_compat(adapted, base.state_dict())
    keys = [key for key in adapted.state_dict() if key.startswith("temporal_cpc_")]
    assert set(keys) == {
        "temporal_cpc_context.weight",
        "temporal_cpc_predictor.0.weight",
        "temporal_cpc_predictor.0.bias",
        "temporal_cpc_predictor.2.weight",
        "temporal_cpc_predictor.2.bias",
        "temporal_cpc_out.weight",
        "temporal_cpc_out.bias",
    }
    assert torch.count_nonzero(adapted.temporal_cpc_out.weight) == 0
    assert torch.count_nonzero(adapted.temporal_cpc_out.bias) == 0
    assert sum(
        p.numel()
        for name, p in adapted.named_parameters()
        if name.startswith("temporal_cpc_")
    ) == 688
    muon, adamw = build_muon_adamw_optimizers(adapted)
    ids = {
        id(p)
        for name, p in adapted.named_parameters()
        if name.startswith("temporal_cpc_")
    }
    assert ids <= {id(p) for g in adamw.param_groups for p in g["params"]}
    assert ids.isdisjoint({id(p) for g in muon.param_groups for p in g["params"]})


def test_temporal_cpc_preserves_parent_and_returns_public_latent() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat

    torch.manual_seed(702)
    base = BalatroEntityNet(ModelConfig(**COMMON)).eval()
    adapted = BalatroEntityNet(ModelConfig(**COMMON, temporal_cpc_dim=8)).eval()
    load_state_dict_compat(adapted, base.state_dict())
    args = _model_inputs()
    with torch.inference_mode():
        expected = base(*args)
        historical = adapted(*args)
        expanded = adapted(*args, return_temporal_cpc_latent=True)
    assert len(historical) == 7 and len(expanded) == 8
    assert all(torch.equal(a, b) for a, b in zip(historical, expected))
    assert all(torch.equal(a, b) for a, b in zip(expanded[:7], expected))
    assert expanded[7].shape == (1, COMMON["d_model"])
    assert torch.isfinite(expanded[7]).all()

    with torch.no_grad():
        adapted.temporal_cpc_out.weight.fill_(0.01)
        adapted.temporal_cpc_out.bias.fill_(0.005)
        opened = adapted(*args)
    assert torch.isfinite(opened[0]).all()
    assert torch.count_nonzero(opened[0] - expected[0]) > 0


def test_temporal_cpc_extra_outputs_stable_order() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat

    torch.manual_seed(703)
    base = BalatroEntityNet(ModelConfig(**COMMON)).eval()
    adapted = BalatroEntityNet(
        ModelConfig(
            **COMMON,
            temporal_memory_dim=16,
            successor_future_dim=8,
            temporal_cpc_dim=8,
        )
    ).eval()
    load_state_dict_compat(adapted, base.state_dict())
    args = _model_inputs()
    with torch.inference_mode():
        expected = base(*args)
        outputs = adapted(
            *args,
            temporal_memory=torch.zeros(1, 16),
            return_temporal_memory=True,
            return_successor=True,
            return_temporal_cpc_latent=True,
        )
    assert len(outputs) == 10
    assert all(torch.equal(a, b) for a, b in zip(outputs[:7], expected))
    assert outputs[7].shape == (1, 16)
    assert outputs[8].shape == (1, 637, 8)
    assert outputs[9].shape == (1, COMMON["d_model"])


def test_build_temporal_cpc_targets_alignment_mask_and_nan() -> None:
    from prnt.train import build_temporal_cpc_targets

    latents = torch.arange(20 * 2 * 3, dtype=torch.float32).reshape(20, 2, 3)
    dones = torch.zeros(20, 2, dtype=torch.bool)
    dones[15, 1] = True
    target, mask = build_temporal_cpc_targets(latents, dones, 4)
    assert target.shape == latents.shape and mask.shape == (20, 2)
    assert mask[:16, 0].all() and not mask[16:, 0].any()
    assert mask[:12, 1].all() and not mask[12:, 1].any()
    assert torch.equal(target[0, 0], latents[4, 0])
    assert torch.count_nonzero(target[~mask]) == 0
    poisoned = latents.clone()
    poisoned[4, 0] = float("nan")
    clean, _ = build_temporal_cpc_targets(poisoned, dones, 4)
    assert torch.isfinite(clean).all()
    with pytest.raises(ValueError, match="positive"):
        build_temporal_cpc_targets(latents, dones, 0)


def test_temporal_cpc_model_mask_and_gradients_are_finite() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig

    torch.manual_seed(704)
    model = BalatroEntityNet(ModelConfig(**COMMON, temporal_cpc_dim=8))
    latent = torch.randn(4, COMMON["d_model"])
    poisoned = latent.clone()
    poisoned[1] = float("nan")
    context, prediction = model._temporal_cpc_from_latent(poisoned)
    assert context.shape == prediction.shape == (4, 8)
    assert torch.isfinite(context).all() and torch.isfinite(prediction).all()
    ((prediction ** 2).mean()).backward()
    for name, parameter in model.named_parameters():
        if name.startswith("temporal_cpc_context") or name.startswith(
            "temporal_cpc_predictor"
        ):
            assert parameter.grad is not None, name
            assert torch.isfinite(parameter.grad).all(), name
            assert torch.count_nonzero(parameter.grad) > 0, name


def test_temporal_cpc_ppo_update_reports_metrics_and_train_encoder() -> None:
    from prnt.env import ACTION_DIM, D_PREVIEW, D_TOKEN, MAX_TOKENS, NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig
    from prnt.ppo import build_muon_adamw_optimizers
    from prnt.train import ModelEMA, RolloutBuffer, TrainConfig, ppo_update

    torch.manual_seed(705)
    model = BalatroEntityNet(ModelConfig(**COMMON, temporal_cpc_dim=8))
    t_steps, n_envs = 16, 2
    buf = RolloutBuffer(
        t_steps,
        n_envs,
        temporal_cpc_latent_dim=COMMON["d_model"],
    )
    buf.global_feats[:, :, 1] = 1.0
    buf.tok_valid[:, :, :10] = True
    buf.action_mask[:, :, :8] = True
    buf.actions.zero_()
    buf.temporal_cpc_latent[:] = torch.randn(t_steps, n_envs, COMMON["d_model"])
    buf.dones.zero_()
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
    before = model.temporal_cpc_predictor[0].weight.detach().clone()
    cfg = TrainConfig(
        num_envs=n_envs,
        rollout_steps=t_steps,
        minibatch_size=t_steps * n_envs,
        microbatch_size=t_steps * n_envs,
        ppo_epochs=1,
        temporal_cpc_dim=8,
        temporal_cpc_horizon=4,
        temporal_cpc_coef=0.05,
        temporal_cpc_temperature=0.07,
        future_coef=0.0,
        successor_future_coef=0.0,
        aux_coef=0.0,
        money_coef=0.0,
        sil_coef=0.0,
        cf_bc_coef=0.0,
        target_kl=0.0,
    )
    muon, adamw = build_muon_adamw_optimizers(model)
    stats = ppo_update(
        model,
        muon,
        adamw,
        ModelEMA(model),
        buf,
        torch.zeros(t_steps, n_envs),
        torch.zeros(t_steps, n_envs),
        cfg,
        torch.device("cpu"),
    )
    assert stats["temporal_cpc_loss"] > 0.0
    assert 0.0 <= stats["temporal_cpc_acc"] <= 1.0
    assert -1.0 <= stats["temporal_cpc_pos_cos"] <= 1.0
    assert stats["temporal_cpc_out_l2"] >= 0.0
    assert not torch.equal(before, model.temporal_cpc_predictor[0].weight.detach())


def test_temporal_cpc_frozen_report_and_async_guard(tmp_path) -> None:
    from prnt.model import BalatroEntityNet, ModelConfig
    from prnt.train import TrainConfig, frozen_loss_report, train

    model = BalatroEntityNet(ModelConfig(**COMMON, temporal_cpc_dim=8))
    cfg = TrainConfig(
        temporal_cpc_dim=8,
        temporal_cpc_coef=0.05,
        future_coef=0.05,
        aux_coef=0.0,
        money_coef=0.0,
        ante_aux_coef=0.0,
        endless_aux_coef=0.0,
    )
    inert = frozen_loss_report(cfg, model, ("temporal_cpc_",))
    assert not any(name.startswith("temporal_cpc_coef") for name in inert)
    assert not any(name.startswith("future_coef") for name in inert)
    assert not any(name.startswith("v_loss") for name in inert)
    with pytest.raises(ValueError, match="synchronous rollout"):
        train(
            TrainConfig(
                temporal_cpc_dim=8,
                async_rollout=True,
                run_dir=str(tmp_path / "cpc_async"),
            )
        )
