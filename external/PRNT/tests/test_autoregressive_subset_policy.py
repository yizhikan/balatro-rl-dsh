from __future__ import annotations

import inspect

import pytest
import torch
import torch.nn.functional as F

from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat


COMMON = dict(
    d_model=32,
    n_layers=1,
    n_heads=4,
    d_ff=64,
    d_subset=16,
    num_value_bins=8,
)


def _model_inputs(batch: int = 2):
    from prnt.env import (
        ACTION_DIM,
        D_GLOBAL,
        D_PREVIEW,
        D_TOKEN,
        MAX_TOKENS,
        NUM_SUBSETS,
    )

    torch.manual_seed(20261251)
    global_feats = torch.zeros(batch, D_GLOBAL)
    global_feats[:, 1] = 1.0
    valid = torch.zeros(batch, MAX_TOKENS, dtype=torch.bool)
    valid[:, :10] = True
    kind = torch.zeros(batch, MAX_TOKENS, dtype=torch.long)
    kind[:, :10] = torch.arange(10) % 8
    center = torch.zeros(batch, MAX_TOKENS, dtype=torch.long)
    slot = torch.zeros(batch, MAX_TOKENS, dtype=torch.long)
    feats = torch.randn(batch, MAX_TOKENS, D_TOKEN) * 0.1
    previews = torch.randn(batch, NUM_SUBSETS, D_PREVIEW)
    mask = torch.zeros(batch, ACTION_DIM, dtype=torch.bool)
    mask[:, :NUM_SUBSETS] = True
    return global_feats, valid, kind, center, slot, feats, previews, mask


def test_autoregressive_subset_params_resume_and_privacy() -> None:
    from prnt.ppo import build_muon_adamw_optimizers
    from prnt.train import (
        TrainConfig,
        _zero_init_resume_upgrades,
        frozen_loss_report,
    )

    base = BalatroEntityNet(ModelConfig(**COMMON))
    assert not any(
        name.startswith("autoregressive_subset_")
        for name in base.state_dict()
    )
    adapted = BalatroEntityNet(
        ModelConfig(**COMMON, autoregressive_subset_dim=32)
    )
    ar_params = [
        (name, parameter)
        for name, parameter in adapted.named_parameters()
        if name.startswith("autoregressive_subset_")
    ]
    assert len(ar_params) == 12
    assert sum(parameter.numel() for _, parameter in ar_params) == 8_390
    assert torch.count_nonzero(adapted.autoregressive_subset_gate) == 0
    assert all(
        name not in adapted.state_dict()
        for name in (
            "autoregressive_subset_cards",
            "autoregressive_subset_prefix_mask",
            "autoregressive_subset_cardinality_index",
            "autoregressive_subset_size_membership",
        )
    )

    patched = load_state_dict_compat(adapted, base.state_dict())
    assert set(patched) == {name for name, _ in ar_params}
    for name, parameter in adapted.named_parameters():
        parameter.requires_grad_(name.startswith("autoregressive_subset_"))
    muon, adam = build_muon_adamw_optimizers(adapted)
    ar_ids = {id(parameter) for _, parameter in ar_params}
    assert ar_ids.isdisjoint(
        {id(p) for group in muon.param_groups for p in group["params"]}
    )
    assert ar_ids <= {
        id(p) for group in adam.param_groups for p in group["params"]
    }

    cfg = TrainConfig(autoregressive_subset_dim=32, autoregressive_subset_coef=0.05)
    assert not any(
        row.startswith("autoregressive_subset_coef")
        for row in frozen_loss_report(
            cfg, adapted, ("autoregressive_subset_",)
        )
    )
    saved = {"autoregressive_subset_dim": 0}
    mismatch = {"autoregressive_subset_dim": (0, 32)}
    upgraded = _zero_init_resume_upgrades(
        saved,
        ModelConfig(**COMMON, autoregressive_subset_dim=32),
        mismatch,
    )
    assert upgraded == {"autoregressive_subset_dim": (0, 32)}
    assert mismatch == {}

    source = inspect.getsource(
        BalatroEntityNet._autoregressive_subset_policy_outputs
    )
    assert all(
        token not in source
        for token in ("priv_feats", "cls_priv", "v_tac", "v_mac", "aux_head")
    )


def test_autoregressive_subset_exact_normalization_and_parent_identity() -> None:
    from prnt.env import NUM_SUBSETS

    torch.manual_seed(20261252)
    base = BalatroEntityNet(ModelConfig(**COMMON)).eval()
    adapted = BalatroEntityNet(
        ModelConfig(**COMMON, autoregressive_subset_dim=32)
    ).eval()
    load_state_dict_compat(adapted, base.state_dict())
    args = _model_inputs(2)

    with torch.inference_mode():
        expected = base(*args)
        actual = adapted(*args)
        expanded = adapted(*args, return_autoregressive_subset=True)
    assert len(expected) == 7 and len(actual) == 7
    for left, right in zip(actual, expected):
        assert torch.equal(left, right)
    assert len(expanded) == 10
    for left, right in zip(expanded[:7], expected):
        assert torch.equal(left, right)

    log_q = expanded[7]
    size_probs = expanded[8]
    pointer_entropy = expanded[9]
    assert log_q.shape == (2, NUM_SUBSETS)
    assert size_probs.shape == (2, 5)
    assert pointer_entropy.shape == (2, 5)
    assert torch.isfinite(log_q).all()
    assert torch.isfinite(size_probs).all()
    assert torch.isfinite(pointer_entropy).all()
    torch.testing.assert_close(
        size_probs.sum(dim=-1), torch.ones(2), atol=1e-5, rtol=1e-5
    )
    legal = args[7][:, :NUM_SUBSETS]
    legal_prob = torch.exp(log_q) * legal.float()
    torch.testing.assert_close(
        legal_prob.sum(dim=1), torch.ones(2), atol=2e-5, rtol=2e-5
    )

    # With only five legal singleton subsets, every q(S) is the canonical
    # one-step pointer distribution over those five legal cards.
    hand = torch.randn(1, 10, 16)
    context = torch.randn(1, 16)
    valid = torch.zeros(1, 10, dtype=torch.bool)
    valid[:, :5] = True
    action_mask = torch.zeros(1, NUM_SUBSETS)
    action_mask[:, :5] = 1.0
    with torch.inference_mode():
        residual, formula_log_q, formula_sizes, _ = (
            adapted._autoregressive_subset_policy_outputs(
                hand, context, valid, action_mask
            )
        )
        size_hidden = F.gelu(adapted.autoregressive_subset_size_hidden(context))
        initial = adapted.autoregressive_subset_state_out(size_hidden).view(
            1, 5, 32
        )[:, 0]
        card_keys = adapted.autoregressive_subset_card_key(hand[:, :5])
        pointer = torch.einsum("bh,bdh->bd", initial, card_keys) / (32**0.5)
        expected_singletons = F.log_softmax(pointer, dim=-1)
    assert torch.count_nonzero(residual) == 0
    torch.testing.assert_close(
        formula_log_q[:, :5], expected_singletons, atol=2e-5, rtol=2e-5
    )
    torch.testing.assert_close(
        formula_sizes,
        torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0]]),
        atol=1e-6,
        rtol=1e-6,
    )


def test_autoregressive_subset_masks_nan_and_gradients() -> None:
    from prnt.env import NUM_SUBSETS

    torch.manual_seed(20261253)
    model = BalatroEntityNet(
        ModelConfig(**COMMON, autoregressive_subset_dim=32)
    ).train()
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith("autoregressive_subset_"))

    hand = torch.randn(2, 10, 16)
    context = torch.randn(2, 16)
    valid = torch.zeros(2, 10, dtype=torch.bool)
    valid[0, :10] = True
    valid[1, 2:8] = True
    hand[0, 9] = float("nan")
    context[1, 0] = float("nan")
    action_mask = torch.ones(2, NUM_SUBSETS)

    residual0, log_q0, size0, _ = model._autoregressive_subset_policy_outputs(
        hand, context, valid, action_mask
    )
    assert torch.count_nonzero(residual0) == 0
    assert torch.isfinite(log_q0).all() and torch.isfinite(size0).all()
    residual0.sum().backward()

    with torch.no_grad():
        model.autoregressive_subset_gate.fill_(0.1)
    model.zero_grad(set_to_none=True)
    target = torch.tensor([0, 50])
    hand_alt = hand.clone()
    hand_alt[:, 0, 0] += 3.0
    _, log_q_alt, _, _ = model._autoregressive_subset_policy_outputs(
        hand_alt, context, valid, action_mask
    )
    assert not torch.allclose(log_q0, log_q_alt)
    loss = F.nll_loss(log_q_alt, target)
    loss.backward()
    ar_params = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if name.startswith("autoregressive_subset_")
    ]
    for name, parameter in ar_params:
        if name == "autoregressive_subset_gate":
            continue
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert torch.count_nonzero(parameter.grad) > 0, name

    model.zero_grad(set_to_none=True)
    residual_gate, _, _, _ = model._autoregressive_subset_policy_outputs(
        hand_alt, context, valid, action_mask
    )
    residual_gate.sum().backward()
    assert model.autoregressive_subset_gate.grad is not None
    assert torch.isfinite(model.autoregressive_subset_gate.grad).all()
    assert torch.count_nonzero(model.autoregressive_subset_gate.grad) > 0

    empty = torch.zeros(2, NUM_SUBSETS)
    with torch.no_grad():
        residual_empty, log_q_empty, size_empty, _ = (
            model._autoregressive_subset_policy_outputs(
                hand, context, valid, empty
            )
        )
    assert torch.count_nonzero(residual_empty) == 0
    assert torch.isfinite(log_q_empty).all()
    assert torch.isfinite(size_empty).all()


def test_autoregressive_subset_ppo_update_reports_loss_and_metrics() -> None:
    from prnt.env import (
        ACTION_DIM,
        D_PREVIEW,
        D_TOKEN,
        MAX_TOKENS,
        NUM_SUBSETS,
    )
    from prnt.ppo import build_muon_adamw_optimizers
    from prnt.train import ModelEMA, RolloutBuffer, TrainConfig, ppo_update

    torch.manual_seed(20261254)
    model = BalatroEntityNet(
        ModelConfig(**COMMON, autoregressive_subset_dim=32)
    )
    t_steps, n_envs = 3, 2
    buf = RolloutBuffer(t_steps, n_envs, temporal_memory_dim=0)
    buf.global_feats[:, :, 1] = 1.0
    buf.tok_valid[:, :, :10] = True
    buf.action_mask[:, :NUM_SUBSETS] = True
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
        chosen = logits[:, :NUM_SUBSETS].argmax(dim=1)
        buf.actions.view(-1).copy_(chosen)
        log_probs = F.log_softmax(logits, dim=-1)
        buf.log_probs.copy_(
            log_probs.gather(1, chosen[:, None])
            .squeeze(1)
            .view(t_steps, n_envs)
        )
    cfg = TrainConfig(
        num_envs=n_envs,
        rollout_steps=t_steps,
        minibatch_size=t_steps * n_envs,
        microbatch_size=t_steps * n_envs,
        ppo_epochs=1,
        autoregressive_subset_dim=32,
        autoregressive_subset_coef=0.05,
        future_coef=0.0,
        aux_coef=0.0,
        money_coef=0.0,
        sil_coef=0.0,
        cf_bc_coef=0.0,
        target_kl=0.0,
    )
    opt_m, opt_a = build_muon_adamw_optimizers(model)
    before = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
        if name.startswith("autoregressive_subset_")
    }
    stats = ppo_update(
        model,
        opt_m,
        opt_a,
        ModelEMA(model),
        buf,
        torch.tensor([[1.0, -1.0], [-1.0, 1.0], [1.0, -1.0]]),
        torch.zeros(t_steps, n_envs),
        cfg,
        torch.device("cpu"),
    )
    assert stats["autoregressive_subset_loss"] > 0.0
    assert stats["autoregressive_subset_size_entropy"] >= 0.0
    assert stats["autoregressive_subset_pointer_entropy"] >= 0.0
    assert "autoregressive_subset_gate" in stats
    assert any(
        not torch.equal(parameter.detach(), before[name])
        for name, parameter in model.named_parameters()
        if name.startswith("autoregressive_subset_")
    )


def test_autoregressive_subset_config_validation() -> None:
    with pytest.raises(ValueError, match="fixed 32"):
        BalatroEntityNet(
            ModelConfig(**COMMON, autoregressive_subset_dim=16)
        )
    with pytest.raises(ValueError, match="fixed 32"):
        BalatroEntityNet(
            ModelConfig(**COMMON, autoregressive_subset_dim=64)
        )
