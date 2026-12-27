from __future__ import annotations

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


def test_quantile_risk_disabled_default_params_and_adam_only() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat
    from prnt.ppo import build_muon_adamw_optimizers

    torch.manual_seed(701)
    base = BalatroEntityNet(ModelConfig(**COMMON))
    adapted = BalatroEntityNet(ModelConfig(**COMMON, quantile_risk_dim=16))
    assert not any(key.startswith("quantile_risk_") for key in base.state_dict())
    load_state_dict_compat(adapted, base.state_dict())
    keys = [key for key in adapted.state_dict() if key.startswith("quantile_risk_")]
    assert len(keys) == 7
    assert torch.count_nonzero(adapted.quantile_risk_gate) == 0
    assert sum(
        p.numel()
        for name, p in adapted.named_parameters()
        if name.startswith("quantile_risk_")
    ) == 442  # ds=16,H=16: 272 + 136 + baseline 33 + gate 1

    muon, adamw = build_muon_adamw_optimizers(adapted)
    ids = {
        id(p)
        for name, p in adapted.named_parameters()
        if name.startswith("quantile_risk_")
    }
    muon_ids = {id(p) for group in muon.param_groups for p in group["params"]}
    adam_ids = {id(p) for group in adamw.param_groups for p in group["params"]}
    assert ids <= adam_ids
    assert ids.isdisjoint(muon_ids)


def test_quantile_risk_zero_gate_is_exact_parent_identity() -> None:
    from prnt.env import NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat

    torch.manual_seed(702)
    base = BalatroEntityNet(ModelConfig(**COMMON)).eval()
    adapted = BalatroEntityNet(ModelConfig(**COMMON, quantile_risk_dim=16)).eval()
    load_state_dict_compat(adapted, base.state_dict())
    args = _inputs()
    with torch.inference_mode():
        expected = base(*args)
        historical = adapted(*args)
        expanded = adapted(*args, return_quantile_risk=True)
    assert len(historical) == 7
    assert len(expanded) == 9
    assert all(torch.equal(a, b) for a, b in zip(historical, expected))
    assert all(torch.equal(a, b) for a, b in zip(expanded[:7], expected))
    q, baseline = expanded[7], expanded[8]
    assert q.shape == (1, NUM_SUBSETS, 8)
    assert baseline.shape == (1,)
    assert torch.isfinite(q).all() and torch.isfinite(baseline).all()
    assert (q[..., 1:] >= q[..., :-1]).all()

    with torch.no_grad():
        adapted.quantile_risk_gate.fill_(0.2)
        opened = adapted(*args)
    assert torch.count_nonzero(opened[0][:, :NUM_SUBSETS] - expected[0][:, :NUM_SUBSETS]) > 0
    assert torch.equal(opened[0][:, NUM_SUBSETS:], expected[0][:, NUM_SUBSETS:])
    assert torch.equal(opened[6], expected[6])


def test_quantile_risk_masks_nan_and_all_invalid_sets() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig

    torch.manual_seed(703)
    model = BalatroEntityNet(ModelConfig(**COMMON, quantile_risk_dim=16))
    play_h = torch.randn(2, 637, COMMON["d_subset"])
    valid = torch.zeros(2, 637, dtype=torch.bool)
    valid[0, :5] = True
    valid[1, :3] = True
    play_h[0, 5:] = float("nan")
    play_h[1, 3:] = float("inf")
    cls = torch.randn(2, COMMON["d_model"])
    cls[0, 0] = float("nan")
    with torch.no_grad():
        quantiles, baseline, delta = model._quantile_risk_outputs(
            play_h, cls, valid
        )
    assert torch.isfinite(quantiles).all()
    assert torch.isfinite(baseline).all()
    assert torch.isfinite(delta).all()
    assert torch.count_nonzero(quantiles[~valid]) == 0
    assert torch.count_nonzero(delta[~valid]) == 0
    assert torch.count_nonzero(delta) == 0  # gate starts exactly zero
    assert (quantiles[..., 1:] >= quantiles[..., :-1]).all()

    empty = torch.zeros(2, 637, dtype=torch.bool)
    with torch.no_grad():
        model.quantile_risk_gate.fill_(0.5)
        q_empty, b_empty, d_empty = model._quantile_risk_outputs(
            play_h, cls, empty
        )
    assert torch.isfinite(q_empty).all()
    assert torch.isfinite(b_empty).all()
    assert torch.count_nonzero(q_empty) == 0
    assert torch.count_nonzero(d_empty) == 0


def test_quantile_risk_extra_order_and_all_new_gradients() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat

    torch.manual_seed(704)
    base = BalatroEntityNet(ModelConfig(**COMMON)).eval()
    model = BalatroEntityNet(
        ModelConfig(
            **COMMON,
            temporal_memory_dim=8,
            successor_future_dim=8,
            temporal_cpc_dim=8,
            quantile_risk_dim=16,
        )
    ).eval()
    load_state_dict_compat(model, base.state_dict())
    args = _inputs(2)
    kwargs = dict(
        temporal_memory=torch.zeros(2, 8),
        return_temporal_memory=True,
        return_successor=True,
        return_temporal_cpc_latent=True,
        return_quantile_risk=True,
    )
    outputs = model(*args, **kwargs)
    assert len(outputs) == 12
    assert outputs[7].shape == (2, 8)
    assert outputs[8].shape == (2, 637, 8)
    assert outputs[9].shape == (2, COMMON["d_model"])
    assert outputs[10].shape == (2, 637, 8)
    assert outputs[11].shape == (2,)

    model.train()
    normal = model(*args, temporal_memory=torch.zeros(2, 8))
    expanded = model(*args, return_quantile_risk=True)
    loss = (
        torch.log_softmax(normal[0].float(), dim=-1)[:, :637].sum()
        + expanded[7].sum()
        + expanded[8].sum()
    )
    loss.backward()
    for name, p in model.named_parameters():
        if name.startswith("quantile_risk_"):
            assert p.grad is not None, name
            assert torch.isfinite(p.grad).all(), name
            assert float(p.grad.abs().max().item()) > 0.0, name


def test_quantile_risk_ppo_update_reports_metrics_and_trains_head() -> None:
    from prnt.env import ACTION_DIM, D_PREVIEW, D_TOKEN, MAX_TOKENS, NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig
    from prnt.ppo import build_muon_adamw_optimizers
    from prnt.train import ModelEMA, RolloutBuffer, TrainConfig, ppo_update

    torch.manual_seed(705)
    model = BalatroEntityNet(ModelConfig(**COMMON, quantile_risk_dim=16))
    t_steps, n_envs = 3, 2
    buf = RolloutBuffer(t_steps, n_envs, temporal_memory_dim=0)
    buf.global_feats[:, :, 1] = 1.0
    buf.tok_valid[:, :, :10] = True
    buf.action_mask[:, :, :8] = True
    buf.actions.copy_(torch.arange(t_steps * n_envs).view(t_steps, n_envs))
    buf.fut_mask.zero_()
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
        quantile_risk_dim=16,
        quantile_risk_coef=0.05,
        future_coef=0.0,
        aux_coef=0.0,
        money_coef=0.0,
        sil_coef=0.0,
        cf_bc_coef=0.0,
        target_kl=0.0,
    )
    before = model.quantile_risk_play_head[-1].weight.detach().clone()
    opt_muon, opt_adam = build_muon_adamw_optimizers(model)
    ema = ModelEMA(model)
    ret = torch.tensor(
        [[0.1, 0.5, 1.0], [1.5, 2.0, 3.0]], dtype=torch.float32
    )
    stats = ppo_update(
        model,
        opt_muon,
        opt_adam,
        ema,
        buf,
        torch.tensor(
            [[-0.5, 0.2, 1.0], [0.7, -0.3, 0.4]], dtype=torch.float32
        ),
        ret,
        cfg,
        torch.device("cpu"),
    )
    assert stats["quantile_risk_loss"] > 0.0
    assert stats["quantile_risk_baseline_loss"] > 0.0
    assert stats["quantile_risk_tail_width"] > 0.0
    assert 0.0 <= stats["quantile_risk_cal_error"] <= 1.0
    assert abs(stats["quantile_risk_gate"]) > 0.0
    assert not torch.equal(before, model.quantile_risk_play_head[-1].weight)


def test_quantile_risk_frozen_report_is_live() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig
    from prnt.train import TrainConfig, frozen_loss_report

    model = BalatroEntityNet(ModelConfig(**COMMON, quantile_risk_dim=16))
    cfg = TrainConfig(
        quantile_risk_dim=16,
        quantile_risk_coef=0.05,
        aux_coef=0.0,
        money_coef=0.0,
    )
    inert = frozen_loss_report(cfg, model, ("quantile_risk_",))
    assert not any(name.startswith("quantile_risk_coef") for name in inert)
