from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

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
from prnt.train import RolloutBuffer, _reset_temporal_memory_on_done


TINY = dict(
    d_model=32,
    n_layers=1,
    n_heads=4,
    d_ff=64,
    d_subset=16,
    num_value_bins=8,
)


def _inputs(batch: int = 2) -> tuple[torch.Tensor, ...]:
    g = torch.randn(batch, D_GLOBAL)
    g[:, :7] = 0.0
    g[:, 1] = 1.0
    valid = torch.zeros(batch, MAX_TOKENS, dtype=torch.bool)
    valid[:, :10] = True
    kind = torch.zeros(batch, MAX_TOKENS, dtype=torch.long)
    center = torch.zeros(batch, MAX_TOKENS, dtype=torch.long)
    slot = torch.zeros(batch, MAX_TOKENS, dtype=torch.long)
    feats = torch.randn(batch, MAX_TOKENS, D_TOKEN)
    previews = torch.randn(batch, NUM_SUBSETS, D_PREVIEW)
    mask = torch.ones(batch, ACTION_DIM, dtype=torch.bool)
    return g, valid, kind, center, slot, feats, previews, mask


def test_selective_ssm_default_off_params_and_adam_only() -> None:
    torch.manual_seed(301)
    base = BalatroEntityNet(ModelConfig(**TINY)).eval()
    assert not any("selective_ssm_" in name for name, _ in base.named_parameters())

    model = BalatroEntityNet(
        ModelConfig(**TINY, selective_ssm_memory_dim=8)
    ).train()
    patched = load_state_dict_compat(model, base.state_dict())
    params = [
        (name, p)
        for name, p in model.named_parameters()
        if "selective_ssm_" in name
    ]
    assert {name for name, _ in params} <= set(patched)
    assert len(params) == 11
    assert sum(p.numel() for _, p in params) == 1352
    assert torch.count_nonzero(model.selective_ssm_out.weight) == 0
    assert torch.count_nonzero(model.selective_ssm_out.bias) == 0

    for name, parameter in model.named_parameters():
        parameter.requires_grad_("selective_ssm_" in name)
    muon, adam = build_muon_adamw_optimizers(model)
    assert not any(p.requires_grad for group in muon.param_groups for p in group["params"])
    assert sum(len(group["params"]) for group in adam.param_groups) == len(params)


def test_selective_ssm_mutual_exclusion() -> None:
    try:
        BalatroEntityNet(
            ModelConfig(
                **TINY,
                temporal_memory_dim=8,
                selective_ssm_memory_dim=8,
            )
        )
    except ValueError as exc:
        assert "mutually exclusive" in str(exc)
    else:
        raise AssertionError("mutual exclusion was not enforced")


def test_selective_ssm_exact_identity_for_zero_nonzero_and_nan_state() -> None:
    torch.manual_seed(302)
    base = BalatroEntityNet(ModelConfig(**TINY)).eval()
    model = BalatroEntityNet(
        ModelConfig(**TINY, selective_ssm_memory_dim=8)
    ).eval()
    model.load_state_dict(base.state_dict(), strict=False)
    args = _inputs()
    expected = base(*args)
    for state in (
        torch.zeros(2, 8),
        torch.randn(2, 8),
        torch.full((2, 8), float("nan")),
    ):
        actual = model(
            *args,
            selective_ssm_state=state,
            return_selective_ssm_state=True,
        )
        assert len(actual) == 8
        assert actual[-1].shape == (2, 8)
        assert torch.isfinite(actual[-1]).all()
        for left, right in zip(expected, actual[:7]):
            assert torch.equal(left, right)


def test_selective_ssm_recurrence_formula_and_input_dependent_decay() -> None:
    torch.manual_seed(303)
    model = BalatroEntityNet(
        ModelConfig(**TINY, selective_ssm_memory_dim=8)
    ).train()
    with torch.no_grad():
        model.selective_ssm_out.weight.fill_(0.01)
    x = torch.randn(2, 32)
    prev = torch.randn(2, 8)
    state, delta = model._selective_ssm_memory_step(x, prev)
    clean = torch.nan_to_num(x, nan=0.0)
    u = torch.tanh(model.selective_ssm_input(clean))
    step = F.softplus(model.selective_ssm_delta(clean)) + 1e-4
    decay = torch.exp(
        -step * torch.exp(model.selective_ssm_a_log).unsqueeze(0)
    )
    expected_state = (
        decay * prev
        + torch.tanh(model.selective_ssm_b(clean)) * u
    )
    expected_delta = model.selective_ssm_out(
        torch.tanh(torch.tanh(model.selective_ssm_c(clean)) * expected_state)
    )
    assert torch.allclose(state, expected_state, atol=1e-6, rtol=1e-6)
    assert torch.allclose(delta, expected_delta, atol=1e-6, rtol=1e-6)

    state2, _ = model._selective_ssm_memory_step(x + 2.0, prev)
    assert not torch.allclose(state, state2)
    finite_state, _ = model._selective_ssm_memory_step(
        x, torch.full_like(prev, float("nan"))
    )
    assert torch.isfinite(finite_state).all()


def test_selective_ssm_reset_and_buffer_layout() -> None:
    state_next = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    reset = _reset_temporal_memory_on_done(
        state_next, torch.tensor([False, True, False])
    )
    assert torch.equal(reset[0], state_next[0])
    assert torch.count_nonzero(reset[1]) == 0
    assert torch.equal(reset[2], state_next[2])

    buf = RolloutBuffer(2, 3, selective_ssm_memory_dim=4)
    for t in range(2):
        for n in range(3):
            buf.selective_ssm_memory[t, n] = torch.arange(4) + 10 * t + n
    flat = buf.selective_ssm_memory.reshape(6, 4)
    for t in range(2):
        for n in range(3):
            expected = torch.arange(4) + 10 * t + n
            assert torch.equal(flat[t * 3 + n], expected)


def test_selective_ssm_gradients_reach_all_new_tensors() -> None:
    torch.manual_seed(304)
    model = BalatroEntityNet(
        ModelConfig(**TINY, selective_ssm_memory_dim=8)
    ).train()
    params = [
        (name, p)
        for name, p in model.named_parameters()
        if "selective_ssm_" in name
    ]
    for name, parameter in model.named_parameters():
        parameter.requires_grad_("selective_ssm_" in name)
    with torch.no_grad():
        model.selective_ssm_out.weight.fill_(0.01)
    args = _inputs()
    out = model(
        *args,
        selective_ssm_state=torch.randn(2, 8),
        return_selective_ssm_state=True,
    )
    (out[0].sum() + out[1].sum() + out[2].sum()).backward()
    for name, parameter in params:
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert torch.count_nonzero(parameter.grad) > 0, name


def test_selective_ssm_extras_compatible_with_successor_and_cpc() -> None:
    torch.manual_seed(305)
    model = BalatroEntityNet(
        ModelConfig(
            **TINY,
            selective_ssm_memory_dim=8,
            successor_future_dim=8,
            temporal_cpc_dim=4,
        )
    ).eval()
    out = model(
        *_inputs(),
        selective_ssm_state=torch.zeros(2, 8),
        return_selective_ssm_state=True,
        return_successor=True,
        return_temporal_cpc_latent=True,
    )
    assert len(out) == 10
    assert out[7].shape == (2, 8)
    assert out[8].shape == (2, NUM_SUBSETS, 8)
    assert out[9].shape == (2, 32)


def test_evaluate_model_carries_selective_ssm_state(monkeypatch) -> None:
    import numpy as np

    import prnt.evaluate as evaluate_mod

    seen: list[torch.Tensor] = []

    class FakeModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.cfg = SimpleNamespace(
                temporal_memory_dim=0, selective_ssm_memory_dim=2
            )
            self.dummy = torch.nn.Parameter(torch.zeros(1))

        def forward(
            self,
            g,
            *_args,
            selective_ssm_state=None,
            return_selective_ssm_state=False,
        ):
            assert selective_ssm_state is not None
            seen.append(selective_ssm_state.detach().clone())
            next_state = selective_ssm_state + g[:, :2]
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
            return out + (next_state,) if return_selective_ssm_state else out

    class FakeEnv:
        def __init__(self, num_envs, **kwargs) -> None:
            self.num_envs = num_envs
            self.step_count = 0

        def _batch(self, phase: float, done: bool):
            g = np.zeros((self.num_envs, D_GLOBAL), dtype=np.float32)
            g[:, 0] = phase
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
                terminated=np.full(self.num_envs, done, dtype=np.bool_),
                truncated=np.zeros(self.num_envs, dtype=np.bool_),
                ep_won=np.ones(self.num_envs, dtype=np.bool_),
                ep_ante=np.ones(self.num_envs, dtype=np.float32),
                ep_rounds=np.ones(self.num_envs, dtype=np.float32),
            )

        def reset(self, seeds):
            return self._batch(1.0, False)

        def step(self, _actions):
            self.step_count += 1
            return self._batch(float(self.step_count + 1), self.step_count == 2)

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
    assert torch.count_nonzero(seen[0]) == 0
    assert torch.equal(seen[1], torch.tensor([[1.0, 0.0]]))


def test_endless_eval_carries_selective_ssm_state(monkeypatch) -> None:
    import numpy as np

    module_path = (
        Path(__file__).resolve().parents[3]
        / "scratch_v4"
        / "endless_eval.py"
    )
    spec = importlib.util.spec_from_file_location(
        "_overlay_selective_endless_eval", module_path
    )
    assert spec is not None and spec.loader is not None
    endless_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(endless_mod)
    seen: list[torch.Tensor] = []

    class FakePolicy(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.cfg = SimpleNamespace(
                temporal_memory_dim=0, selective_ssm_memory_dim=2
            )

        def forward(
            self,
            g,
            *_args,
            selective_ssm_state=None,
            return_selective_ssm_state=False,
        ):
            seen.append(selective_ssm_state.detach().clone())
            next_state = selective_ssm_state + g[:, :2]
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
            return out + (next_state,) if return_selective_ssm_state else out

    class FakeEnv:
        def __init__(self, num_envs, **kwargs) -> None:
            self.num_envs = num_envs
            self.step_count = 0

        def _batch(self, ante: int):
            g = np.zeros((self.num_envs, D_GLOBAL), dtype=np.float32)
            g[:, 1] = 1.0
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
                terminated=np.zeros(self.num_envs, dtype=np.bool_),
                truncated=np.zeros(self.num_envs, dtype=np.bool_),
                ep_won=np.zeros(self.num_envs, dtype=np.bool_),
                ep_ante=np.full(self.num_envs, float(ante), dtype=np.float32),
                ep_rounds=np.full(self.num_envs, float(ante), dtype=np.float32),
                rewards=np.zeros(self.num_envs, dtype=np.float32),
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
    assert len(seen) == 2
    assert torch.count_nonzero(seen[0]) == 0
    assert torch.equal(seen[1], torch.tensor([[0.0, 1.0]]))
