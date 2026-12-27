from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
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
from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat
from prnt.ppo import build_muon_adamw_optimizers


COMMON = dict(
    d_model=32,
    n_layers=1,
    n_heads=4,
    d_ff=64,
    d_subset=16,
    num_value_bins=8,
)


def _inputs(batch: int = 2):
    g = torch.zeros(batch, D_GLOBAL)
    g[:, 1] = 1.0
    valid = torch.ones(batch, MAX_TOKENS, dtype=torch.bool)
    kind = torch.zeros(batch, MAX_TOKENS, dtype=torch.long)
    feats = torch.randn(batch, MAX_TOKENS, D_TOKEN) * 0.1
    previews = torch.randn(batch, NUM_SUBSETS, D_PREVIEW)
    mask = torch.ones(batch, ACTION_DIM, dtype=torch.bool)
    return g, valid, kind, kind, kind, feats, previews, mask


def test_option_critic_default_off_and_checkpoint_compatible() -> None:
    torch.manual_seed(801)
    base = BalatroEntityNet(ModelConfig(**COMMON))
    adapted = BalatroEntityNet(
        ModelConfig(**COMMON, option_critic_options=4)
    )
    assert not any(k.startswith("option_critic_") for k in base.state_dict())
    patched = load_state_dict_compat(adapted, base.state_dict())
    new_keys = {
        k for k in adapted.state_dict() if k.startswith("option_critic_")
    }
    assert new_keys == {
        "option_critic_embedding",
        "option_critic_out.weight",
        "option_critic_out.bias",
        "option_critic_router.weight",
        "option_critic_router.bias",
        "option_critic_termination.weight",
        "option_critic_termination.bias",
    }
    assert new_keys <= set(patched)
    assert sum(
        p.numel()
        for name, p in adapted.named_parameters()
        if name.startswith("option_critic_")
    ) == 1_349
    for _, p in adapted.named_parameters():
        p.requires_grad_(False)
    for name, p in adapted.named_parameters():
        if name.startswith("option_critic_"):
            p.requires_grad_(True)
    muon, adam = build_muon_adamw_optimizers(adapted)
    option_ids = {
        id(p)
        for name, p in adapted.named_parameters()
        if name.startswith("option_critic_")
    }
    assert option_ids.isdisjoint(
        {id(p) for group in muon.param_groups for p in group["params"]}
    )
    assert option_ids <= {
        id(p) for group in adam.param_groups for p in group["params"]
    }


def test_option_critic_initial_identity_and_forced_option() -> None:
    torch.manual_seed(802)
    base = BalatroEntityNet(ModelConfig(**COMMON)).eval()
    adapted = BalatroEntityNet(
        ModelConfig(**COMMON, option_critic_options=4)
    ).eval()
    load_state_dict_compat(adapted, base.state_dict())
    args = _inputs()
    with torch.inference_mode():
        expected = base(*args)
        for opts in ([0, 1], [2, 3], [3, 0]):
            out = adapted(
                *args,
                option_id=torch.tensor(opts, dtype=torch.long),
                option_force_id=True,
            )
            assert all(torch.equal(a, b) for a, b in zip(out, expected))
        out = adapted(*args)
        assert all(torch.equal(a, b) for a, b in zip(out, expected))

        with torch.no_grad():
            adapted.option_critic_out.weight.fill_(0.01)
        o0 = adapted(
            *args,
            option_id=torch.tensor([0, 0]),
            option_force_id=True,
            return_option_critic=True,
        )
        o1 = adapted(
            *args,
            option_id=torch.tensor([1, 1]),
            option_force_id=True,
            return_option_critic=True,
        )
        assert not torch.equal(o0[0], o1[0])
        assert o0[9].tolist() == [0, 0]
        assert o1[9].tolist() == [1, 1]


def test_option_critic_reset_termination_and_validation() -> None:
    torch.manual_seed(803)
    model = BalatroEntityNet(
        ModelConfig(**COMMON, option_critic_options=4)
    ).eval()
    base = torch.zeros(3, 32)
    with torch.no_grad():
        # Zero router is uniform; argmax selects option 0 on reset.
        out = model._option_critic_control(
            base,
            torch.tensor([-1, 0, 2]),
            option_force_id=False,
            option_sample=False,
            manage_options=True,
        )
        _, _, _, selected, selected_mask, terminated = out
        assert selected.tolist() == [0, 0, 2]
        assert selected_mask.tolist() == [True, False, False]
        assert terminated.tolist() == [False, False, False]

        # Make option 3 win the router and make termination certain.
        model.option_critic_router.bias.copy_(torch.tensor([-2.0, -2.0, -2.0, 5.0]))
        model.option_critic_termination.bias.fill_(5.0)
        out = model._option_critic_control(
            base,
            torch.tensor([-1, 0, 2]),
            option_force_id=False,
            option_sample=False,
            manage_options=True,
        )
        _, _, _, selected, selected_mask, terminated = out
        assert selected.tolist() == [3, 3, 3]
        assert selected_mask.tolist() == [True, True, True]
        assert terminated.tolist() == [False, True, True]

    with pytest.raises(ValueError, match="valid carried option"):
        model._option_critic_control(
            base,
            torch.tensor([-1, 0, 1]),
            option_force_id=True,
            option_sample=False,
            manage_options=True,
        )
    with pytest.raises(ValueError, match="entries must be"):
        model._option_critic_control(
            base,
            torch.tensor([0, 4, 1]),
            option_force_id=True,
            option_sample=False,
            manage_options=True,
        )


def test_option_critic_all_parameters_receive_finite_gradients() -> None:
    torch.manual_seed(804)
    model = BalatroEntityNet(
        ModelConfig(**COMMON, option_critic_options=4)
    ).train()
    params = [
        (name, p)
        for name, p in model.named_parameters()
        if name.startswith("option_critic_")
    ]
    with torch.no_grad():
        model.option_critic_out.weight.fill_(0.01)
        model.option_critic_router.weight.normal_(0.0, 0.02)
        model.option_critic_termination.weight.normal_(0.0, 0.02)
    args = _inputs()
    out = model(
        *args,
        option_id=torch.tensor([0, 2]),
        option_force_id=True,
        return_option_critic=True,
    )
    loss = out[0].sum() + out[7].sum() + out[8].sum()
    loss.backward()
    for name, parameter in params:
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert torch.count_nonzero(parameter.grad) > 0, name


def test_option_critic_buffer_fields_and_ppo_update() -> None:
    from prnt.train import ModelEMA, RolloutBuffer, TrainConfig, ppo_update

    torch.manual_seed(805)
    model = BalatroEntityNet(
        ModelConfig(**COMMON, option_critic_options=4)
    ).train()
    t_steps, n_envs = 3, 2
    buf = RolloutBuffer(t_steps, n_envs, temporal_memory_dim=0)
    buf.global_feats[:, :, 1] = 1.0
    buf.global_feats[:, :, 8] = torch.arange(
        t_steps * n_envs, dtype=torch.float32
    ).view(t_steps, n_envs) / 16.0
    buf.tok_valid[:, :, :10] = True
    buf.action_mask[:, :, :8] = True
    buf.actions.zero_()
    opts = torch.tensor([[0, 1], [2, 3], [1, 0]], dtype=torch.long)
    buf.option_id.copy_(opts)
    buf.option_eligible[1:].fill_(True)
    buf.option_selected[0].fill_(True)
    buf.option_selected[1, 0] = True
    buf.option_terminated[1, 0] = True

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
        out = model(
            *inputs,
            option_id=opts.reshape(-1),
            option_force_id=True,
            return_option_critic=True,
        )
        buf.log_probs.copy_(
            F.log_softmax(out[0], dim=-1)[:, 0].view(t_steps, n_envs)
        )
        router_lp = F.log_softmax(out[7], dim=-1)
        old_router_lp = router_lp.gather(
            -1, opts.reshape(-1, 1)
        ).squeeze(-1).view(t_steps, n_envs)
        buf.option_router_log_probs.copy_(
            torch.where(buf.option_selected, old_router_lp, torch.zeros_like(old_router_lp))
        )

    cfg = TrainConfig(
        num_envs=n_envs,
        rollout_steps=t_steps,
        minibatch_size=t_steps * n_envs,
        microbatch_size=t_steps * n_envs,
        ppo_epochs=1,
        option_critic_options=4,
        option_critic_coef=0.2,
        future_coef=0.0,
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
    for key in (
        "option_router_loss",
        "option_termination_loss",
        "option_termination_prob",
        "option_switch_rate",
    ):
        assert key in stats and np.isfinite(stats[key])
    assert any(
        p.grad is not None and torch.count_nonzero(p.grad) > 0
        for name, p in model.named_parameters()
        if name.startswith("option_critic_router.")
    )
    assert any(
        p.grad is not None and torch.count_nonzero(p.grad) > 0
        for name, p in model.named_parameters()
        if name.startswith("option_critic_termination.")
    )


def test_evaluate_model_carries_and_resets_options(monkeypatch) -> None:
    import prnt.evaluate as evaluate_mod

    seen: list[torch.Tensor] = []

    class FakeModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.cfg = SimpleNamespace(
                temporal_memory_dim=0,
                selective_ssm_memory_dim=0,
                option_critic_options=4,
            )
            self.dummy = torch.nn.Parameter(torch.zeros(1))

        def forward(
            self,
            g,
            *_args,
            option_id=None,
            option_force_id=False,
            option_sample=False,
            return_option_critic=False,
        ):
            assert return_option_critic
            seen.append(option_id.detach().clone())
            selected = torch.where(
                option_id < 0,
                torch.zeros_like(option_id),
                option_id + 1,
            ).clamp(0, 3)
            logits = torch.zeros(g.shape[0], ACTION_DIM)
            logits[:, 1] = 1.0
            base = (
                logits,
                torch.zeros(g.shape[0]),
                torch.zeros(g.shape[0]),
                logits,
                logits,
                logits,
                logits,
            )
            extras = (
                torch.zeros(g.shape[0], 4),
                torch.zeros(g.shape[0]),
                selected,
                torch.ones(g.shape[0], dtype=torch.bool),
                torch.zeros(g.shape[0], dtype=torch.bool),
            )
            return base + extras

    class FakeEnv:
        def __init__(self, num_envs, **kwargs) -> None:
            self.num_envs = num_envs
            self.step_count = 0

        def _batch(self, done: bool):
            return SimpleNamespace(
                global_feats=np.zeros((self.num_envs, D_GLOBAL), dtype=np.float32),
                tok_valid=np.ones((self.num_envs, MAX_TOKENS), dtype=np.bool_),
                tok_kind=np.zeros((self.num_envs, MAX_TOKENS), dtype=np.int16),
                tok_center=np.zeros((self.num_envs, MAX_TOKENS), dtype=np.int16),
                tok_slot=np.zeros((self.num_envs, MAX_TOKENS), dtype=np.int16),
                tok_feats=np.zeros((self.num_envs, MAX_TOKENS, D_TOKEN), dtype=np.float32),
                play_previews=np.zeros((self.num_envs, NUM_SUBSETS, D_PREVIEW), dtype=np.float32),
                action_mask=np.ones((self.num_envs, ACTION_DIM), dtype=np.bool_),
                terminated=np.full(self.num_envs, done, dtype=np.bool_),
                truncated=np.zeros(self.num_envs, dtype=np.bool_),
                ep_won=np.ones(self.num_envs, dtype=np.bool_),
                ep_ante=np.ones(self.num_envs, dtype=np.float32),
                ep_rounds=np.ones(self.num_envs, dtype=np.float32),
            )

        def reset(self, seeds):
            return self._batch(False)

        def step(self, _actions):
            self.step_count += 1
            return self._batch(self.step_count == 2)

    monkeypatch.setattr(evaluate_mod, "FastBalatroVecEnv", FakeEnv)
    result = evaluate_mod.evaluate_model(
        FakeModel().eval(),
        limit=1,
        batch_envs=1,
        num_threads=1,
        device=torch.device("cpu"),
    )
    assert result.n_seeds == 1
    assert len(seen) == 2
    assert seen[0].tolist() == [-1]
    assert seen[1].tolist() == [0]


def test_endless_eval_carries_and_resets_options(monkeypatch) -> None:
    module_path = (
        Path(__file__).resolve().parents[3]
        / "scratch_v4"
        / "endless_eval.py"
    )
    spec = importlib.util.spec_from_file_location("_option_endless", module_path)
    assert spec is not None and spec.loader is not None
    endless_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(endless_mod)
    seen: list[torch.Tensor] = []

    class FakePolicy(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.cfg = SimpleNamespace(
                temporal_memory_dim=0,
                selective_ssm_memory_dim=0,
                option_critic_options=4,
            )

        def forward(
            self,
            g,
            *_args,
            option_id=None,
            option_force_id=False,
            option_sample=False,
            return_option_critic=False,
        ):
            assert return_option_critic
            seen.append(option_id.detach().clone())
            selected = torch.where(
                option_id < 0,
                torch.zeros_like(option_id),
                option_id + 1,
            ).clamp(0, 3)
            logits = torch.zeros(g.shape[0], ACTION_DIM)
            logits[:, 1] = 1.0
            base = (
                logits,
                torch.zeros(g.shape[0]),
                torch.zeros(g.shape[0]),
                logits,
                logits,
                logits,
                logits,
            )
            extras = (
                torch.zeros(g.shape[0], 4),
                torch.zeros(g.shape[0]),
                selected,
                torch.ones(g.shape[0], dtype=torch.bool),
                torch.zeros(g.shape[0], dtype=torch.bool),
            )
            return base + extras

    class FakeEnv:
        def __init__(self, num_envs, **kwargs) -> None:
            self.num_envs = num_envs
            self.step_count = 0

        def _batch(self, terminal: bool):
            g = np.zeros((self.num_envs, D_GLOBAL), dtype=np.float32)
            g[:, 0] = 1.0
            g[:, 8] = 0.125
            return SimpleNamespace(
                global_feats=g,
                tok_valid=np.ones((self.num_envs, MAX_TOKENS), dtype=np.bool_),
                tok_kind=np.zeros((self.num_envs, MAX_TOKENS), dtype=np.int16),
                tok_center=np.zeros((self.num_envs, MAX_TOKENS), dtype=np.int16),
                tok_slot=np.zeros((self.num_envs, MAX_TOKENS), dtype=np.int16),
                tok_feats=np.zeros((self.num_envs, MAX_TOKENS, D_TOKEN), dtype=np.float32),
                play_previews=np.zeros((self.num_envs, NUM_SUBSETS, D_PREVIEW), dtype=np.float32),
                action_mask=np.ones((self.num_envs, ACTION_DIM), dtype=np.bool_),
                rewards=np.zeros(self.num_envs, dtype=np.float32),
                terminated=np.full(self.num_envs, terminal, dtype=np.bool_),
                truncated=np.zeros(self.num_envs, dtype=np.bool_),
                ep_won=np.zeros(self.num_envs, dtype=np.bool_),
                ep_ante=np.ones(self.num_envs, dtype=np.float32),
                ep_rounds=np.ones(self.num_envs, dtype=np.float32),
            )

        def reset(self, seeds):
            return self._batch(False)

        def step(self, _actions):
            self.step_count += 1
            return self._batch(self.step_count == 2)

    monkeypatch.setattr(endless_mod, "FastBalatroVecEnv", FakeEnv)
    records, summary = endless_mod.evaluate_endless(
        FakePolicy().eval(),
        None,
        seeds=["A"],
        back="b_red",
        stake=8,
        stop_after_cleared_ante=10,
        batch_envs=1,
        num_threads=1,
        residual_scale=0.0,
        phases=(),
        device=torch.device("cpu"),
    )
    assert len(records) == 1 and summary["n"] == 1
    assert len(seen) == 2
    assert seen[0].tolist() == [-1]
    assert seen[1].tolist() == [0]
