from __future__ import annotations

import inspect

import pytest
import torch
import torch.nn.functional as F

from prnt.env import (
    ACTION_DIM,
    D_GLOBAL,
    D_PREVIEW,
    D_TOKEN,
    MAX_TOKENS,
    NUM_SUBSETS,
)
from prnt.model import (
    BalatroEntityNet,
    ModelConfig,
    load_state_dict_compat,
)
from prnt.ppo import build_muon_adamw_optimizers
from prnt.train import (
    ModelEMA,
    RolloutBuffer,
    TrainConfig,
    _zero_init_resume_upgrades,
    ppo_update,
)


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


def _inputs(batch: int = 2, valid_count: int = MAX_TOKENS):
    g = torch.zeros(batch, D_GLOBAL)
    g[:, 1] = 1.0
    tv = torch.zeros(batch, MAX_TOKENS, dtype=torch.bool)
    tv[:, :valid_count] = True
    tk = torch.zeros(batch, MAX_TOKENS, dtype=torch.long)
    tk[:, 16:28] = 2
    tc = torch.arange(MAX_TOKENS).remainder(12).unsqueeze(0).expand(batch, -1)
    ts = torch.arange(MAX_TOKENS).remainder(8).unsqueeze(0).expand(batch, -1)
    tf = torch.randn(batch, MAX_TOKENS, D_TOKEN) * 0.1
    pr = torch.randn(batch, NUM_SUBSETS, D_PREVIEW) * 0.1
    mk = torch.ones(batch, ACTION_DIM, dtype=torch.bool)
    return g, tv, tk, tc, ts, tf, pr, mk


def _adapted(load_parent: bool = True) -> tuple[BalatroEntityNet, BalatroEntityNet]:
    torch.manual_seed(2026122701)
    base = BalatroEntityNet(ModelConfig(**COMMON)).eval()
    adapted = BalatroEntityNet(
        ModelConfig(
            **COMMON,
            masked_entity_reconstruction_dim=16,
            masked_entity_reconstruction_heads=4,
            masked_entity_reconstruction_ratio=0.15,
        )
    ).eval()
    if load_parent:
        load_state_dict_compat(adapted, base.state_dict())
    return base, adapted


def test_mera_disabled_budget_adam_only_and_resume() -> None:
    base, adapted = _adapted()
    assert not any(
        name.startswith("masked_entity_reconstruction_")
        for name, _ in base.named_parameters()
    )
    mera_params = {
        name: parameter
        for name, parameter in adapted.named_parameters()
        if name.startswith("masked_entity_reconstruction_")
    }
    assert len(mera_params) == 25
    assert sum(p.numel() for p in mera_params.values()) == 8192
    assert torch.count_nonzero(
        adapted.masked_entity_reconstruction_policy_out.weight
    ) == 0
    assert torch.count_nonzero(
        adapted.masked_entity_reconstruction_policy_out.bias
    ) == 0
    # The fixed random target projection is deliberately non-persistent.
    assert not any(
        name == "masked_entity_reconstruction_target_proj"
        for name in adapted.state_dict()
    )

    muon, adamw = build_muon_adamw_optimizers(adapted)
    mera_ids = {id(parameter) for parameter in mera_params.values()}
    muon_ids = {id(p) for group in muon.param_groups for p in group["params"]}
    adam_ids = {id(p) for group in adamw.param_groups for p in group["params"]}
    assert mera_ids <= adam_ids
    assert mera_ids.isdisjoint(muon_ids)

    current = ModelConfig(
        **COMMON,
        masked_entity_reconstruction_dim=16,
        masked_entity_reconstruction_heads=4,
        masked_entity_reconstruction_ratio=0.15,
    )
    mismatch = {"masked_entity_reconstruction_dim": (0, 16)}
    upgraded = _zero_init_resume_upgrades(
        {"masked_entity_reconstruction_dim": 0}, current, mismatch
    )
    assert upgraded == {"masked_entity_reconstruction_dim": (0, 16)}
    assert mismatch == {}

    with pytest.raises(ValueError, match="divide"):
        BalatroEntityNet(
            ModelConfig(
                **COMMON,
                masked_entity_reconstruction_dim=15,
                masked_entity_reconstruction_heads=4,
            )
        )
    with pytest.raises(ValueError, match="ratio"):
        BalatroEntityNet(
            ModelConfig(
                **COMMON,
                masked_entity_reconstruction_dim=16,
                masked_entity_reconstruction_ratio=0.0,
            )
        )


def test_mera_deterministic_mask_is_valid_only_and_near_ratio() -> None:
    _, adapted = _adapted(load_parent=False)
    valid = torch.zeros(3, MAX_TOKENS, dtype=torch.bool)
    valid[0] = True
    valid[1, :10] = True
    first = adapted._masked_entity_reconstruction_mask(valid)
    second = adapted._masked_entity_reconstruction_mask(valid)
    assert torch.equal(first, second)
    assert not bool((first & ~valid).any())
    assert first[0].sum().item() == 8
    assert first[1].sum().item() == 2
    assert first[2].sum().item() == 0
    assert abs(first[0].float().mean().item() - 0.15) < 0.02


def test_mera_initial_identity_empty_invalid_and_privacy() -> None:
    base, adapted = _adapted()
    args = _inputs()
    with torch.inference_mode():
        expected = base(*args)
        actual = adapted(*args)
        expanded = adapted(*args, return_masked_entity_reconstruction=True)
    assert len(actual) == 7
    assert len(expanded) == 11
    for left, right in zip(actual, expected):
        assert torch.equal(left, right)
    for left, right in zip(expanded[:7], expected):
        assert torch.equal(left, right)
    pred, target, mask, vicreg = expanded[7:11]
    assert pred.shape == target.shape == vicreg.shape == (2, MAX_TOKENS, 16)
    assert mask.shape == (2, MAX_TOKENS)
    assert bool(mask.any())
    assert torch.isfinite(pred).all()
    assert torch.isfinite(target).all()
    assert torch.isfinite(vicreg).all()

    # Directly poison invalid entity inputs.  The raw branch purifies them and
    # an all-invalid row cannot inject any policy delta.
    cls = torch.randn(2, 32)
    raw = torch.full((2, MAX_TOKENS + 1, 32), float("nan"))
    raw[:, 0] = torch.randn(2, 32)
    valid = torch.zeros(2, MAX_TOKENS, dtype=torch.bool)
    cls_out, pred0, target0, mask0, vic0 = (
        adapted._masked_entity_reconstruction_step(
            cls,
            raw,
            valid,
            compute_reconstruction=True,
        )
    )
    assert torch.equal(cls_out, cls)
    assert pred0 is not None and target0 is not None
    assert mask0 is not None and vic0 is not None
    assert torch.count_nonzero(pred0) == 0
    assert torch.count_nonzero(target0) == 0
    assert torch.count_nonzero(mask0) == 0
    assert torch.count_nonzero(vic0) == 0
    assert all(
        torch.isfinite(t).all()
        for t in (cls_out, pred0, target0, vic0)
    )

    source = inspect.getsource(
        BalatroEntityNet._masked_entity_reconstruction_step
    )
    forbidden = ("priv_feats", "cls_priv", "v_tac", "v_mac", "aux_head")
    assert all(token not in source for token in forbidden)


def test_mera_context_sensitivity_and_all_gradients() -> None:
    _, adapted = _adapted()
    adapted.train()
    with torch.no_grad():
        adapted.masked_entity_reconstruction_policy_out.weight.fill_(0.01)
        adapted.masked_entity_reconstruction_policy_out.bias.fill_(0.002)
    args = list(_inputs())
    out = adapted(*args, return_masked_entity_reconstruction=True)
    pred, mask, vicreg = out[7], out[9], out[10]
    assert bool(mask.any())
    first_unmasked = int(torch.nonzero(~mask[0])[0].item())
    changed = [x.clone() if torch.is_tensor(x) else x for x in args]
    changed[5][:, first_unmasked, :] += 0.5
    changed[0][:, 8] += 0.25
    other = adapted(*changed, return_masked_entity_reconstruction=True)
    assert float((out[0] - other[0]).detach().abs().max()) > 0.0
    assert float((pred[mask] - other[7][mask]).detach().abs().mean()) > 0.0

    adapted.zero_grad(set_to_none=True)
    loss = (
        out[0].sum()
        + pred[mask].square().mean()
        + vicreg[mask].square().mean()
    )
    loss.backward()
    for name, parameter in adapted.named_parameters():
        if name.startswith("masked_entity_reconstruction_"):
            assert parameter.grad is not None, name
            assert torch.isfinite(parameter.grad).all(), name
            assert torch.count_nonzero(parameter.grad) > 0, name


def test_mera_ppo_update_reports_loss_and_updates_branch() -> None:
    torch.manual_seed(2026122702)
    model = BalatroEntityNet(
        ModelConfig(
            **COMMON,
            masked_entity_reconstruction_dim=16,
            masked_entity_reconstruction_heads=4,
            masked_entity_reconstruction_ratio=0.15,
        )
    )
    t_steps, n_envs = 3, 2
    buf = RolloutBuffer(t_steps, n_envs, temporal_memory_dim=0)
    buf.global_feats[:, :, 1] = 1.0
    buf.tok_valid.fill_(True)
    buf.action_mask.fill_(True)
    buf.actions.zero_()
    inputs = (
        buf.global_feats.view(-1, D_GLOBAL),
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
        log_probs = F.log_softmax(logits, dim=-1)
        chosen = logits.argmax(dim=1)
        buf.actions.view(-1).copy_(chosen)
        buf.log_probs.copy_(
            log_probs.gather(1, chosen[:, None]).squeeze(1).view(t_steps, n_envs)
        )

    for name, parameter in model.named_parameters():
        parameter.requires_grad_(
            name.startswith("masked_entity_reconstruction_")
        )
    cfg = TrainConfig(
        num_envs=n_envs,
        rollout_steps=t_steps,
        minibatch_size=t_steps * n_envs,
        microbatch_size=t_steps * n_envs,
        ppo_epochs=1,
        masked_entity_reconstruction_dim=16,
        masked_entity_reconstruction_heads=4,
        masked_entity_reconstruction_ratio=0.15,
        masked_entity_reconstruction_coef=0.05,
        future_coef=0.0,
        successor_future_coef=0.0,
        aux_coef=0.0,
        money_coef=0.0,
        sil_coef=0.0,
        cf_bc_coef=0.0,
        target_kl=0.0,
    )
    opt_muon, opt_adam = build_muon_adamw_optimizers(model)
    before = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
        if name.startswith("masked_entity_reconstruction_")
    }
    stats = ppo_update(
        model,
        opt_muon,
        opt_adam,
        ModelEMA(model),
        buf,
        torch.tensor([[1.0, -1.0], [-1.0, 1.0], [1.0, -1.0]]),
        torch.zeros(t_steps, n_envs),
        cfg,
        torch.device("cpu"),
    )
    assert stats["masked_entity_reconstruction_loss"] > 0.0
    assert stats["masked_entity_reconstruction_vicreg_loss"] > 0.0
    assert 0.10 < stats["masked_entity_reconstruction_mask_fraction"] < 0.20
    assert stats["masked_entity_reconstruction_hand_loss"] > 0.0
    assert stats["masked_entity_reconstruction_joker_loss"] > 0.0
    assert stats["masked_entity_reconstruction_other_loss"] > 0.0
    assert "masked_entity_reconstruction_out_l2" in stats
    assert any(
        not torch.equal(parameter.detach(), before[name])
        for name, parameter in model.named_parameters()
        if name.startswith("masked_entity_reconstruction_")
    )
