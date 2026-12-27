from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import torch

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


def test_temporal_memory_default_off_and_checkpoint_compatible() -> None:
    torch.manual_seed(101)
    base = BalatroEntityNet(ModelConfig(**TINY)).eval()
    assert not any("temporal_memory_" in name for name, _ in base.named_parameters())

    adapted = BalatroEntityNet(
        ModelConfig(**TINY, temporal_memory_dim=8)
    ).eval()
    patched = load_state_dict_compat(adapted, base.state_dict())
    temporal_keys = {
        name for name, _ in adapted.named_parameters() if "temporal_memory_" in name
    }
    assert temporal_keys <= set(patched)
    assert len(temporal_keys) == 8
    assert torch.count_nonzero(adapted.temporal_memory_out.weight) == 0
    assert torch.count_nonzero(adapted.temporal_memory_out.bias) == 0


def test_temporal_memory_is_exact_identity_for_zero_and_nonzero_state() -> None:
    torch.manual_seed(102)
    base = BalatroEntityNet(ModelConfig(**TINY)).eval()
    adapted = BalatroEntityNet(
        ModelConfig(**TINY, temporal_memory_dim=8)
    ).eval()
    adapted.load_state_dict(base.state_dict(), strict=False)
    args = _inputs()

    expected = base(*args)
    for memory in (
        torch.zeros(2, 8),
        torch.randn(2, 8),
        torch.full((2, 8), float("nan")),
    ):
        actual = adapted(*args, temporal_memory=memory, return_temporal_memory=True)
        assert len(actual) == 8
        assert actual[-1].shape == (2, 8)
        assert torch.isfinite(actual[-1]).all()
        for left, right in zip(expected, actual[:7]):
            assert torch.equal(left, right), max(
                float((left - right).abs().max()), 0.0
            )


def test_temporal_memory_depends_on_observation_and_carries_state() -> None:
    torch.manual_seed(103)
    model = BalatroEntityNet(
        ModelConfig(**TINY, temporal_memory_dim=8)
    ).eval()
    with torch.no_grad():
        model.temporal_memory_out.weight.fill_(0.01)
    args1 = _inputs(1)
    args2 = list(args1)
    args2[0] = args1[0] + 2.0
    args2 = tuple(args2)
    zero = torch.zeros(1, 8)

    out1 = model(*args1, temporal_memory=zero, return_temporal_memory=True)
    h1 = out1[-1]
    out2_carry = model(*args2, temporal_memory=h1, return_temporal_memory=True)
    out2_reset = model(*args2, temporal_memory=zero, return_temporal_memory=True)

    assert not torch.allclose(h1, zero)
    assert not torch.allclose(out2_carry[-1], out2_reset[-1])
    assert not torch.equal(out2_carry[0], out2_reset[0])


def test_temporal_memory_reset_mask_and_buffer_layout() -> None:
    memory_next = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    reset = _reset_temporal_memory_on_done(
        memory_next, torch.tensor([False, True, False])
    )
    assert torch.equal(reset[0], memory_next[0])
    assert torch.count_nonzero(reset[1]) == 0
    assert torch.equal(reset[2], memory_next[2])

    buf = RolloutBuffer(2, 3, temporal_memory_dim=4)
    for t in range(2):
        for n in range(3):
            buf.temporal_memory[t, n] = torch.arange(4) + 10 * t + n
    flat = buf.temporal_memory.reshape(6, 4)
    for t in range(2):
        for n in range(3):
            expected = torch.arange(4) + 10 * t + n
            assert torch.equal(flat[t * 3 + n], expected)


def test_temporal_memory_parameters_are_small_adam_and_get_gradients() -> None:
    torch.manual_seed(104)
    model = BalatroEntityNet(
        ModelConfig(**TINY, temporal_memory_dim=8)
    ).train()
    temporal_params = [
        (name, p)
        for name, p in model.named_parameters()
        if "temporal_memory_" in name
    ]
    assert sum(p.numel() for _, p in temporal_params) == (
        32 * 8 + 8 + 6 * 8 * 8 + 6 * 8 + 8 * 32 + 32
    )
    for name, parameter in model.named_parameters():
        parameter.requires_grad_("temporal_memory_" in name)
    muon, adam = build_muon_adamw_optimizers(model)
    assert not any(
        p.requires_grad
        for group in muon.param_groups
        for p in group["params"]
    )
    assert sum(
        len(group["params"]) for group in adam.param_groups
    ) == len(temporal_params)

    with torch.no_grad():
        model.temporal_memory_out.weight.fill_(0.01)
    args = _inputs()
    out = model(
        *args,
        temporal_memory=torch.randn(2, 8),
        return_temporal_memory=True,
    )
    loss = out[0].sum() + out[1].sum() + out[2].sum()
    loss.backward()
    for name, parameter in temporal_params:
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert torch.count_nonzero(parameter.grad) > 0, name


def test_evaluate_model_carries_memory_between_active_steps(monkeypatch) -> None:
    import numpy as np

    import prnt.evaluate as evaluate_mod

    seen: list[torch.Tensor] = []

    class FakeModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.cfg = SimpleNamespace(temporal_memory_dim=2)
            self.dummy = torch.nn.Parameter(torch.zeros(1))

        def forward(
            self,
            g,
            *_args,
            temporal_memory=None,
            return_temporal_memory=False,
        ):
            assert temporal_memory is not None
            seen.append(temporal_memory.detach().clone())
            next_memory = temporal_memory + g[:, :2]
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
            return out + (next_memory,) if return_temporal_memory else out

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
                action_mask=np.ones(
                    (self.num_envs, ACTION_DIM), dtype=np.bool_
                ),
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
    model = FakeModel().eval()
    result = evaluate_mod.evaluate_model(
        model,
        limit=1,
        batch_envs=1,
        num_threads=1,
        device=torch.device("cpu"),
    )
    assert result.n_seeds == 1
    assert len(seen) == 2
    assert torch.count_nonzero(seen[0]) == 0
    assert torch.equal(seen[1], torch.tensor([[1.0, 0.0]]))


def test_endless_eval_carries_memory_between_active_steps(monkeypatch) -> None:
    import numpy as np

    module_path = (
        Path(__file__).resolve().parents[3]
        / "scratch_v4"
        / "endless_eval.py"
    )
    spec = importlib.util.spec_from_file_location("_overlay_endless_eval", module_path)
    assert spec is not None and spec.loader is not None
    endless_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(endless_mod)

    seen: list[torch.Tensor] = []

    class FakePolicy(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.cfg = SimpleNamespace(temporal_memory_dim=2)

        def forward(
            self,
            g,
            *_args,
            temporal_memory=None,
            return_temporal_memory=False,
        ):
            seen.append(temporal_memory.detach().clone())
            next_memory = temporal_memory + g[:, :2]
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
            return out + (next_memory,) if return_temporal_memory else out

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
                action_mask=np.ones(
                    (self.num_envs, ACTION_DIM), dtype=np.bool_
                ),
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
