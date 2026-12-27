from __future__ import annotations

import inspect

import pytest
import torch
import torch.nn.functional as F


COMMON = dict(
    d_model=32,
    n_layers=1,
    n_heads=4,
    d_ff=64,
    d_subset=16,
    num_value_bins=8,
)


def _inputs():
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
    mask = torch.zeros(1, ACTION_DIM, dtype=torch.bool)
    mask[:, :NUM_SUBSETS] = True
    return g, valid, kind, center, slot, feats, previews, mask


def test_diffusion_refiner_disabled_params_adam_and_parent_identity() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat
    from prnt.ppo import build_muon_adamw_optimizers

    torch.manual_seed(9101)
    base = BalatroEntityNet(ModelConfig(**COMMON)).eval()
    adapted = BalatroEntityNet(
        ModelConfig(
            **COMMON,
            diffusion_refiner_dim=8,
            diffusion_refiner_top_k=4,
            diffusion_refiner_steps=2,
        )
    ).eval()
    assert not any(
        k.startswith("diffusion_refiner_") for k in base.state_dict()
    )
    load_state_dict_compat(adapted, base.state_dict())
    keys = {
        k for k in adapted.state_dict() if k.startswith("diffusion_refiner_")
    }
    assert len(keys) == 7
    assert torch.count_nonzero(adapted.diffusion_refiner_gate) == 0
    added = sum(
        p.numel()
        for n, p in adapted.named_parameters()
        if n.startswith("diffusion_refiner_")
    )
    # input=10 masked bits + 18 preview + 16 cls + 10 position = 54
    assert added == (54 * 8 + 8) + (8 * 8 + 8) + (8 + 1) + 1

    muon, adamw = build_muon_adamw_optimizers(adapted)
    prefix = {
        id(p)
        for n, p in adapted.named_parameters()
        if n.startswith("diffusion_refiner_")
    }
    assert prefix <= {id(p) for g in adamw.param_groups for p in g["params"]}
    assert prefix.isdisjoint(
        {id(p) for g in muon.param_groups for p in g["params"]}
    )

    args = _inputs()
    with torch.inference_mode():
        expected = base(*args)
        actual = adapted(*args)
    assert all(torch.equal(a, b) for a, b in zip(actual, expected))

    with pytest.raises(ValueError, match="at least 2"):
        BalatroEntityNet(
            ModelConfig(**COMMON, diffusion_refiner_dim=8, diffusion_refiner_top_k=1)
        )


def test_diffusion_only_changes_base_top_k_and_masks_are_finite() -> None:
    from prnt.env import NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat

    torch.manual_seed(9102)
    base = BalatroEntityNet(ModelConfig(**COMMON)).eval()
    model = BalatroEntityNet(
        ModelConfig(
            **COMMON,
            diffusion_refiner_dim=8,
            diffusion_refiner_top_k=6,
            diffusion_refiner_steps=2,
        )
    ).eval()
    load_state_dict_compat(model, base.state_dict())
    args = _inputs()
    with torch.inference_mode():
        expected = base(*args)
        top = (
            expected[0][:, :NUM_SUBSETS]
            .masked_fill(~args[7][:, :NUM_SUBSETS], -1.0e9)
            .topk(6, dim=1)
            .indices
        )
        model.diffusion_refiner_gate.fill_(1.0)
        actual = model(*args)
    delta = actual[0] - expected[0]
    allowed = torch.zeros_like(delta, dtype=torch.bool)
    allowed.scatter_(1, top, True)
    assert torch.count_nonzero(delta[~allowed]) == 0
    assert torch.isfinite(delta).all()

    bit_logits, targets, top_idx, play_delta = (
        model._discrete_diffusion_refiner_outputs(
            args[6], model.play_cls_proj(model._encode_core(*args[:6])[0]),
            args[1][:, :10], args[7][:, :NUM_SUBSETS], expected[0][:, :NUM_SUBSETS]
        )
    )
    assert bit_logits.shape == (1, 6, 2)
    assert targets.shape == bit_logits.shape
    assert top_idx.shape == (1, 6)
    assert torch.isfinite(bit_logits).all()
    assert torch.count_nonzero(play_delta[~allowed[:, :NUM_SUBSETS]]) == 0

    empty = torch.zeros_like(args[7])
    poisoned = args[6].clone()
    poisoned.fill_(float("nan"))
    with torch.no_grad():
        bl, bt, ti, pd = model._discrete_diffusion_refiner_outputs(
            poisoned,
            torch.zeros(1, model.play_cls_proj.out_features),
            args[1][:, :10],
            empty[:, :NUM_SUBSETS],
            torch.zeros(1, NUM_SUBSETS),
        )
    assert torch.count_nonzero(bl) == 0
    assert torch.count_nonzero(bt) == 0
    assert torch.count_nonzero(pd) == 0
    assert torch.isfinite(bl).all() and torch.isfinite(pd).all()


def test_diffusion_reconstruction_and_gate_have_finite_gradients() -> None:
    from prnt.env import NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig

    torch.manual_seed(9103)
    model = BalatroEntityNet(
        ModelConfig(
            **COMMON,
            diffusion_refiner_dim=8,
            diffusion_refiner_top_k=8,
            diffusion_refiner_steps=2,
        )
    )
    args = list(_inputs())
    out = model(*args, return_diffusion_refiner=True)
    bit_logits, targets, top_idx = out[7], out[8], out[9]
    loss = F.binary_cross_entropy_with_logits(bit_logits, targets)
    with torch.no_grad():
        model.diffusion_refiner_gate.fill_(0.1)
    logits = model(*args)[0]
    loss = loss + logits.sum() * 1e-3
    loss.backward()
    denoiser_grads = [
        p.grad
        for n, p in model.named_parameters()
        if n.startswith("diffusion_refiner_denoiser.")
    ]
    assert denoiser_grads and all(g is not None for g in denoiser_grads)
    assert any(torch.count_nonzero(g) > 0 for g in denoiser_grads)
    assert model.diffusion_refiner_gate.grad is not None
    assert torch.isfinite(model.diffusion_refiner_gate.grad).all()
    assert torch.count_nonzero(model.diffusion_refiner_gate.grad) > 0
    assert top_idx.shape == (1, 8)


def test_diffusion_frozen_loss_and_privacy_audit() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig
    from prnt.train import TrainConfig, frozen_loss_report

    model = BalatroEntityNet(
        ModelConfig(**COMMON, diffusion_refiner_dim=8, diffusion_refiner_top_k=8)
    )
    cfg = TrainConfig(
        diffusion_refiner_dim=8,
        diffusion_refiner_top_k=8,
        diffusion_refiner_coef=0.05,
        future_coef=0.0,
        aux_coef=0.0,
        money_coef=0.0,
        ante_aux_coef=0.0,
        endless_aux_coef=0.0,
    )
    inert = frozen_loss_report(cfg, model, ("diffusion_refiner_",))
    assert not any(x.startswith("diffusion_refiner_coef") for x in inert)
    src = inspect.getsource(
        BalatroEntityNet._discrete_diffusion_refiner_outputs
    )
    forbidden = ("priv_feats", "cls_priv", "v_tac", "v_mac", "aux_head")
    assert all(x not in src for x in forbidden)


def test_diffusion_ppo_update_reports_loss_and_updates_model() -> None:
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

    torch.manual_seed(9104)
    model = BalatroEntityNet(
        ModelConfig(
            **COMMON,
            diffusion_refiner_dim=8,
            diffusion_refiner_top_k=8,
            diffusion_refiner_steps=2,
        )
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
        lp = torch.log_softmax(logits, dim=-1)
        buf.log_probs.copy_(
            lp.gather(1, chosen[:, None]).squeeze(1).view(t_steps, n_envs)
        )
    cfg = TrainConfig(
        num_envs=n_envs,
        rollout_steps=t_steps,
        minibatch_size=t_steps * n_envs,
        microbatch_size=t_steps * n_envs,
        ppo_epochs=1,
        diffusion_refiner_dim=8,
        diffusion_refiner_top_k=8,
        diffusion_refiner_steps=2,
        diffusion_refiner_coef=0.05,
        future_coef=0.0,
        aux_coef=0.0,
        money_coef=0.0,
        sil_coef=0.0,
        cf_bc_coef=0.0,
        target_kl=0.0,
    )
    opt_m, opt_a = build_muon_adamw_optimizers(model)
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
    assert stats["diffusion_refiner_loss"] > 0.0
    assert "diffusion_refiner_gate" in stats
