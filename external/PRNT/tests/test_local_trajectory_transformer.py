from __future__ import annotations

import pytest
import torch

from prnt.env import (
    ACTION_DIM,
    D_GLOBAL,
    D_PREVIEW,
    D_TOKEN,
    MAX_TOKENS,
    NUM_SUBSETS,
)
from prnt.evaluate import (
    init_local_trajectory_history,
    local_trajectory_model_kwargs,
    push_local_trajectory_history,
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
LOCAL = dict(
    local_trajectory_dim=16,
    local_trajectory_window=4,
    local_trajectory_heads=4,
    local_trajectory_layers=2,
)


def _inputs(batch: int = 2):
    torch.manual_seed(910)
    g = torch.zeros(batch, D_GLOBAL)
    g[:, 0] = 1.0
    valid = torch.ones(batch, MAX_TOKENS, dtype=torch.bool)
    kind = torch.zeros(batch, MAX_TOKENS, dtype=torch.long)
    feats = torch.randn(batch, MAX_TOKENS, D_TOKEN) * 0.1
    previews = torch.randn(batch, NUM_SUBSETS, D_PREVIEW)
    mask = torch.ones(batch, ACTION_DIM, dtype=torch.bool)
    return g, valid, kind.clone(), kind.clone(), kind.clone(), feats, previews, mask


def _history(batch: int = 2, history_len: int = 3, d_model: int = 32):
    return {
        "local_trajectory_prev_cls": torch.randn(batch, history_len, d_model) * 0.1,
        "local_trajectory_prev_actions": torch.arange(batch * history_len).view(
            batch, history_len
        )
        % 8,
        "local_trajectory_prev_rewards": torch.randn(batch, history_len) * 0.1,
        "local_trajectory_prev_phases": torch.tensor(
            [[0, 1, 2], [1, 2, 3]], dtype=torch.long
        )[:batch],
        "local_trajectory_prev_valid": torch.ones(batch, history_len, dtype=torch.bool),
    }


def _local_param_names(model: BalatroEntityNet):
    return [
        name
        for name, _ in model.named_parameters()
        if name.startswith("local_trajectory_")
    ]


def test_local_trajectory_default_off_exact_identity_and_adam_only() -> None:
    torch.manual_seed(911)
    base = BalatroEntityNet(ModelConfig(**COMMON)).eval()
    adapted = BalatroEntityNet(ModelConfig(**COMMON, **LOCAL)).eval()
    assert not any(k.startswith("local_trajectory_") for k in base.state_dict())
    patched = load_state_dict_compat(adapted, base.state_dict())
    local_names = [k for k in adapted.state_dict() if k.startswith("local_trajectory_")]
    assert local_names
    assert set(local_names) <= set(patched)
    assert torch.count_nonzero(adapted.local_trajectory_out.weight) == 0
    assert torch.count_nonzero(adapted.local_trajectory_out.bias) == 0

    args = _inputs()
    history = _history()
    with torch.inference_mode():
        expected = base(*args)
        actual = adapted(
            *args,
            **history,
            return_local_trajectory_base=True,
        )
    assert len(actual) == 8
    assert all(torch.equal(a, b) for a, b in zip(actual[:7], expected))
    assert actual[7].shape == (2, COMMON["d_model"])
    assert torch.isfinite(actual[7]).all()

    for parameter in adapted.parameters():
        parameter.requires_grad_(False)
    for name, parameter in adapted.named_parameters():
        if name.startswith("local_trajectory_"):
            parameter.requires_grad_(True)
    muon, adam = build_muon_adamw_optimizers(adapted)
    local_ids = {
        id(p)
        for name, p in adapted.named_parameters()
        if name.startswith("local_trajectory_")
    }
    muon_ids = {id(p) for group in muon.param_groups for p in group["params"]}
    adam_ids = {id(p) for group in adam.param_groups for p in group["params"]}
    assert local_ids.isdisjoint(muon_ids)
    assert local_ids <= adam_ids


def test_local_trajectory_masks_invalid_past_and_is_sensitive_to_valid_history() -> None:
    torch.manual_seed(912)
    model = BalatroEntityNet(ModelConfig(**COMMON, **LOCAL)).eval()
    with torch.no_grad():
        model.local_trajectory_out.weight.fill_(0.02)
        model.local_trajectory_out.bias.fill_(0.001)
    b = 2
    base_cls = torch.randn(b, COMMON["d_model"])
    phase = torch.zeros(b, 7)
    phase[:, 0] = 1.0
    hist = _history(batch=b)
    hist["local_trajectory_prev_valid"][0, 0] = False
    out1 = model._local_trajectory_step(
        base_cls,
        phase,
        hist["local_trajectory_prev_cls"],
        hist["local_trajectory_prev_actions"],
        hist["local_trajectory_prev_rewards"],
        hist["local_trajectory_prev_phases"],
        hist["local_trajectory_prev_valid"],
    )
    poisoned = dict(hist)
    poisoned["local_trajectory_prev_cls"] = hist["local_trajectory_prev_cls"].clone()
    poisoned["local_trajectory_prev_cls"][0, 0] = float("nan")
    out2 = model._local_trajectory_step(
        base_cls,
        phase,
        poisoned["local_trajectory_prev_cls"],
        poisoned["local_trajectory_prev_actions"],
        poisoned["local_trajectory_prev_rewards"],
        poisoned["local_trajectory_prev_phases"],
        poisoned["local_trajectory_prev_valid"],
    )
    assert torch.isfinite(out1).all()
    assert torch.equal(out1, out2)

    changed = dict(hist)
    changed["local_trajectory_prev_cls"] = hist["local_trajectory_prev_cls"].clone()
    changed["local_trajectory_prev_cls"][1, -1] += 2.0
    out3 = model._local_trajectory_step(
        base_cls,
        phase,
        changed["local_trajectory_prev_cls"],
        changed["local_trajectory_prev_actions"],
        changed["local_trajectory_prev_rewards"],
        changed["local_trajectory_prev_phases"],
        changed["local_trajectory_prev_valid"],
    )
    assert not torch.equal(out1[1], out3[1])

    empty_valid = torch.zeros_like(hist["local_trajectory_prev_valid"])
    empty = model._local_trajectory_step(
        base_cls,
        phase,
        hist["local_trajectory_prev_cls"].fill_(float("nan")),
        hist["local_trajectory_prev_actions"],
        hist["local_trajectory_prev_rewards"].fill_(float("nan")),
        hist["local_trajectory_prev_phases"],
        empty_valid,
    )
    assert torch.isfinite(empty).all()


def test_local_trajectory_gradients_reach_all_new_tensors() -> None:
    torch.manual_seed(913)
    model = BalatroEntityNet(ModelConfig(**COMMON, **LOCAL)).train()
    with torch.no_grad():
        model.local_trajectory_out.weight.fill_(0.01)
        model.local_trajectory_out.bias.fill_(0.001)
    args = _inputs()
    history = _history()
    logits = model(*args, **history)[0]
    logits.square().mean().backward()
    for name in _local_param_names(model):
        parameter = model.get_parameter(name)
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert torch.count_nonzero(parameter.grad) > 0, name


def test_local_trajectory_window_builder_breaks_at_done_and_practice_rewrite() -> None:
    from prnt.train import RolloutBuffer, build_local_trajectory_windows

    torch.manual_seed(914)
    t_steps, n_envs, d_model = 5, 2, 4
    buf = RolloutBuffer(
        t_steps,
        n_envs,
        local_trajectory_latent_dim=d_model,
    )
    for t in range(t_steps):
        buf.local_trajectory_latent[t, :, :] = float(t + 1)
        buf.actions[t, :] = t
        buf.rewards[t, :] = 0.1 * t
        buf.global_feats[t, :, :7] = 0.0
        buf.global_feats[t, :, 1] = 1.0
    buf.global_feats[2, :, :7] = 0.0
    buf.global_feats[2, :, 2] = 1.0  # RoundEval -> route -1
    buf.world_model_valid[:] = True
    buf.world_model_valid[1, 0] = False
    indices = torch.tensor([3 * n_envs + 0, 3 * n_envs + 1], dtype=torch.long)
    win = build_local_trajectory_windows(
        buf, indices, history_len=2, device=torch.device("cpu")
    )
    # Env 0: token at t=1 crosses an invalid transition, token at t=2 is valid.
    assert win["local_trajectory_prev_valid"][0].tolist() == [False, True]
    # Env 1: neither window crosses an invalid transition.
    assert win["local_trajectory_prev_valid"][1].tolist() == [True, True]
    assert win["local_trajectory_prev_cls"][0, 1, 0].item() == 3.0
    assert win["local_trajectory_prev_actions"][0, 1].item() == 2
    assert win["local_trajectory_prev_phases"][0, 1].item() == -1
    assert abs(win["local_trajectory_prev_rewards"][1, 1].item() - 0.2) < 1e-6


def test_local_trajectory_eval_history_carries_and_resets_per_env() -> None:
    history = init_local_trajectory_history(2, 2, 4, torch.device("cpu"))
    active_t = torch.tensor([0, 1])
    base_cls = torch.arange(8, dtype=torch.float32).view(2, 4)
    phase = torch.zeros(2, 7)
    phase[:, 1] = 1.0
    push_local_trajectory_history(
        history,
        active_t,
        base_cls=base_cls,
        actions=torch.tensor([3, 4]),
        rewards=torch.tensor([0.2, 0.3]),
        phase_onehot=phase,
        reset=torch.tensor([False, True]),
    )
    assert history[4][0, -1] and not history[4][1].any()
    assert torch.equal(history[0][0, -1], base_cls[0])
    assert history[1][0, -1].item() == 3
    assert torch.count_nonzero(history[0][1]) == 0

    active0 = torch.tensor([0])
    push_local_trajectory_history(
        history,
        active0,
        base_cls=torch.full((1, 4), 9.0),
        actions=torch.tensor([5]),
        rewards=torch.tensor([0.4]),
        phase_onehot=phase[:1],
        reset=torch.tensor([False]),
    )
    assert history[4][0].tolist() == [True, True]
    assert history[1][0].tolist() == [3, 5]
    assert torch.equal(history[0][0, -1], torch.full((4,), 9.0))


def test_local_trajectory_ppo_update_trains_zero_output_and_metrics() -> None:
    from prnt.train import (
        ModelEMA,
        RolloutBuffer,
        TrainConfig,
        build_local_trajectory_windows,
        ppo_update,
    )

    torch.manual_seed(915)
    model = BalatroEntityNet(ModelConfig(**COMMON, **LOCAL))
    t_steps, n_envs = 8, 2
    buf = RolloutBuffer(
        t_steps,
        n_envs,
        local_trajectory_latent_dim=COMMON["d_model"],
    )
    buf.global_feats[:, :, 0] = 1.0
    buf.tok_valid[:, :, :10] = True
    buf.action_mask[:, :, :8] = True
    buf.actions.zero_()
    buf.local_trajectory_latent[:] = torch.randn(
        t_steps, n_envs, COMMON["d_model"]
    )
    buf.world_model_valid[:] = True
    buf.dones.zero_()
    flat_idx = torch.arange(t_steps * n_envs, dtype=torch.long)
    hist = build_local_trajectory_windows(
        buf,
        flat_idx,
        history_len=LOCAL["local_trajectory_window"] - 1,
        device=torch.device("cpu"),
    )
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
        logits = model(*inputs, **hist)[0]
        buf.log_probs.copy_(
            torch.log_softmax(logits, dim=-1)[:, 0].view(t_steps, n_envs)
        )
    before = model.local_trajectory_out.weight.detach().clone()
    cfg = TrainConfig(
        num_envs=n_envs,
        rollout_steps=t_steps,
        minibatch_size=t_steps * n_envs,
        microbatch_size=t_steps * n_envs,
        ppo_epochs=1,
        local_trajectory_dim=LOCAL["local_trajectory_dim"],
        local_trajectory_window=LOCAL["local_trajectory_window"],
        local_trajectory_heads=LOCAL["local_trajectory_heads"],
        local_trajectory_layers=LOCAL["local_trajectory_layers"],
        future_coef=0.0,
        aux_coef=0.0,
        money_coef=0.0,
        sil_coef=0.0,
        cf_bc_coef=0.0,
        target_kl=0.0,
    )
    muon, adam = build_muon_adamw_optimizers(model)
    stats = ppo_update(
        model,
        muon,
        adam,
        ModelEMA(model),
        buf,
        torch.ones(t_steps, n_envs),
        torch.zeros(t_steps, n_envs),
        cfg,
        torch.device("cpu"),
    )
    assert stats["local_trajectory_out_l2"] > 0.0
    assert not torch.equal(before, model.local_trajectory_out.weight.detach())


def test_local_trajectory_extra_order_and_search_guard() -> None:
    model = BalatroEntityNet(ModelConfig(**COMMON, **LOCAL)).eval()
    args = _inputs()
    hist = _history()
    out = model(*args, **hist, return_local_trajectory_base=True)
    assert len(out) == 8 and out[-1].shape == (2, COMMON["d_model"])
    with pytest.raises(RuntimeError, match="requires forward"):
        model.encode(*args[:6])

    from prnt.train import TrainConfig, train

    cfg = TrainConfig(local_trajectory_dim=16, async_rollout=True)
    with pytest.raises(ValueError, match="synchronous rollout"):
        train(cfg)


def test_local_trajectory_evaluate_model_carries_window(monkeypatch) -> None:
    import numpy as np
    from types import SimpleNamespace

    import prnt.evaluate as evaluate_mod

    seen_valid: list[torch.Tensor] = []
    seen_actions: list[torch.Tensor] = []

    class FakeModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.cfg = SimpleNamespace(
                temporal_memory_dim=0,
                selective_ssm_memory_dim=0,
                option_critic_options=0,
                episodic_success_memory=False,
                local_trajectory_dim=4,
                local_trajectory_window=3,
                d_model=4,
            )
            self.dummy = torch.nn.Parameter(torch.zeros(1))

        def forward(
            self,
            g,
            *_args,
            local_trajectory_prev_cls=None,
            local_trajectory_prev_actions=None,
            local_trajectory_prev_rewards=None,
            local_trajectory_prev_phases=None,
            local_trajectory_prev_valid=None,
            return_local_trajectory_base=False,
        ):
            assert local_trajectory_prev_cls is not None
            assert local_trajectory_prev_actions is not None
            assert local_trajectory_prev_rewards is not None
            assert local_trajectory_prev_phases is not None
            assert local_trajectory_prev_valid is not None
            seen_valid.append(local_trajectory_prev_valid.detach().cpu().clone())
            seen_actions.append(local_trajectory_prev_actions.detach().cpu().clone())
            logits = torch.zeros(g.shape[0], ACTION_DIM)
            logits[:, 1] = 1.0
            out = (
                logits,
                torch.zeros(g.shape[0]),
                torch.zeros(g.shape[0]),
                logits,
                logits,
                logits,
                logits,
            )
            return out + (g[:, :4],) if return_local_trajectory_base else out

    class FakeEnv:
        def __init__(self, num_envs, **kwargs) -> None:
            self.num_envs = num_envs
            self.step_count = 0

        def _batch(self, done: bool):
            g = np.zeros((self.num_envs, D_GLOBAL), dtype=np.float32)
            g[:, 0] = 1.0
            g[:, 8] = 2.0 / 8.0
            return SimpleNamespace(
                global_feats=g,
                tok_valid=np.ones((self.num_envs, MAX_TOKENS), dtype=np.bool_),
                tok_kind=np.zeros((self.num_envs, MAX_TOKENS), dtype=np.int16),
                tok_center=np.zeros((self.num_envs, MAX_TOKENS), dtype=np.int16),
                tok_slot=np.zeros((self.num_envs, MAX_TOKENS), dtype=np.int16),
                tok_feats=np.zeros(
                    (self.num_envs, MAX_TOKENS, D_TOKEN), dtype=np.float32
                ),
                play_previews=np.zeros(
                    (self.num_envs, NUM_SUBSETS, D_PREVIEW), dtype=np.float32
                ),
                action_mask=np.ones((self.num_envs, ACTION_DIM), dtype=np.bool_),
                rewards=np.full(self.num_envs, 0.25, dtype=np.float32),
                terminated=np.full(self.num_envs, done, dtype=np.bool_),
                truncated=np.zeros(self.num_envs, dtype=np.bool_),
                ep_won=np.ones(self.num_envs, dtype=np.bool_),
                ep_ante=np.full(self.num_envs, 2.0, dtype=np.float32),
                ep_rounds=np.ones(self.num_envs, dtype=np.float32),
            )

        def reset(self, seeds):
            return self._batch(False)

        def step(self, _actions):
            self.step_count += 1
            return self._batch(self.step_count == 3)

    monkeypatch.setattr(evaluate_mod, "FastBalatroVecEnv", FakeEnv)
    result = evaluate_mod.evaluate_model(
        FakeModel().eval(),
        limit=1,
        batch_envs=1,
        num_threads=1,
        device=torch.device("cpu"),
    )
    assert result.n_seeds == 1
    assert [row.tolist() for row in seen_valid] == [
        [[False, False]],
        [[False, True]],
        [[True, True]],
    ]
    assert seen_actions[1].tolist() == [[0, 1]]
    assert seen_actions[2].tolist() == [[1, 1]]


def test_local_trajectory_endless_eval_carries_window(monkeypatch) -> None:
    import importlib.util
    from pathlib import Path
    from types import SimpleNamespace

    import numpy as np

    module_path = (
        Path(__file__).resolve().parents[3]
        / "scratch_v4"
        / "endless_eval.py"
    )
    spec = importlib.util.spec_from_file_location(
        "_local_trajectory_endless", module_path
    )
    assert spec is not None and spec.loader is not None
    endless_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(endless_mod)

    seen_valid: list[torch.Tensor] = []
    seen_actions: list[torch.Tensor] = []

    class FakePolicy(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.cfg = SimpleNamespace(
                temporal_memory_dim=0,
                selective_ssm_memory_dim=0,
                option_critic_options=0,
                episodic_success_memory=False,
                local_trajectory_dim=4,
                local_trajectory_window=3,
                d_model=4,
            )

        def forward(
            self,
            g,
            *_args,
            local_trajectory_prev_cls=None,
            local_trajectory_prev_actions=None,
            local_trajectory_prev_rewards=None,
            local_trajectory_prev_phases=None,
            local_trajectory_prev_valid=None,
            return_local_trajectory_base=False,
        ):
            assert local_trajectory_prev_cls is not None
            seen_valid.append(local_trajectory_prev_valid.detach().cpu().clone())
            seen_actions.append(local_trajectory_prev_actions.detach().cpu().clone())
            logits = torch.zeros(g.shape[0], ACTION_DIM)
            logits[:, 1] = 1.0
            out = (
                logits,
                torch.zeros(g.shape[0]),
                torch.zeros(g.shape[0]),
                logits,
                logits,
                logits,
                logits,
            )
            return out + (g[:, :4],) if return_local_trajectory_base else out

    class FakeEnv:
        def __init__(self, num_envs, **kwargs) -> None:
            self.num_envs = num_envs
            self.step_count = 0

        def _batch(self, ante: int):
            g = np.zeros((self.num_envs, D_GLOBAL), dtype=np.float32)
            g[:, 0] = 1.0
            g[:, 8] = float(ante) / 8.0
            g[:, 16] = 0.5
            return SimpleNamespace(
                global_feats=g,
                tok_valid=np.ones((self.num_envs, MAX_TOKENS), dtype=np.bool_),
                tok_kind=np.zeros((self.num_envs, MAX_TOKENS), dtype=np.int16),
                tok_center=np.zeros((self.num_envs, MAX_TOKENS), dtype=np.int16),
                tok_slot=np.zeros((self.num_envs, MAX_TOKENS), dtype=np.int16),
                tok_feats=np.zeros(
                    (self.num_envs, MAX_TOKENS, D_TOKEN), dtype=np.float32
                ),
                play_previews=np.zeros(
                    (self.num_envs, NUM_SUBSETS, D_PREVIEW), dtype=np.float32
                ),
                action_mask=np.ones((self.num_envs, ACTION_DIM), dtype=np.bool_),
                rewards=np.full(self.num_envs, 0.25, dtype=np.float32),
                terminated=np.zeros(self.num_envs, dtype=np.bool_),
                truncated=np.zeros(self.num_envs, dtype=np.bool_),
                ep_won=np.zeros(self.num_envs, dtype=np.bool_),
                ep_ante=np.full(self.num_envs, float(ante), dtype=np.float32),
                ep_rounds=np.full(self.num_envs, float(ante), dtype=np.float32),
            )

        def reset(self, seeds):
            return self._batch(1)

        def step(self, _actions):
            self.step_count += 1
            return self._batch(1 if self.step_count == 1 else 2)

    monkeypatch.setattr(endless_mod, "FastBalatroVecEnv", FakeEnv)
    records, _summary = endless_mod.evaluate_endless(
        FakePolicy().eval(),
        macro_models=None,
        seeds=["test-seed"],
        back="b_red",
        stake=8,
        stop_after_cleared_ante=1,
        batch_envs=1,
        num_threads=1,
        residual_scale=1.0,
        phases=(0, 3, 4),
        device=torch.device("cpu"),
    )
    assert records[0]["stop_reason"] == "cap"
    assert [row.tolist() for row in seen_valid] == [
        [[False, False]],
        [[False, True]],
    ]
    assert seen_actions[1].tolist() == [[0, 1]]
