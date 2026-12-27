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
from prnt.train import (
    RolloutBuffer,
    _reset_associative_memory_on_done,
)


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


def test_associative_default_off_params_and_adam_only() -> None:
    torch.manual_seed(2901)
    base = BalatroEntityNet(ModelConfig(**TINY)).eval()
    assert not any(
        name.startswith("associative_delta_")
        for name, _ in base.named_parameters()
    )

    model = BalatroEntityNet(
        ModelConfig(**TINY, associative_delta_memory_dim=4)
    ).train()
    patched = load_state_dict_compat(model, base.state_dict())
    params = [
        (name, p)
        for name, p in model.named_parameters()
        if name.startswith("associative_delta_")
    ]
    names = {name for name, _ in params}
    assert names <= set(patched)
    assert names == {
        "associative_delta_key.weight",
        "associative_delta_value.weight",
        "associative_delta_query.weight",
        "associative_delta_norm.weight",
        "associative_delta_norm.bias",
        "associative_delta_out.weight",
        "associative_delta_lambda_logit",
    }
    # d=32, H=4, K=8: 256 + 128 + 256 + 8 + 128 + 4.
    assert sum(p.numel() for _, p in params) == 780
    assert torch.count_nonzero(model.associative_delta_out.weight) == 0
    assert torch.allclose(
        torch.sigmoid(model.associative_delta_lambda_logit),
        torch.full((4,), 0.98),
        atol=1e-6,
    )

    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith("associative_delta_"))
    muon, adam = build_muon_adamw_optimizers(model)
    assert not any(
        p.requires_grad for group in muon.param_groups for p in group["params"]
    )
    assert sum(len(group["params"]) for group in adam.param_groups) == len(
        params
    )


def test_associative_mutual_exclusion_model_and_buffer() -> None:
    for extra in (
        dict(temporal_memory_dim=8),
        dict(selective_ssm_memory_dim=8),
    ):
        try:
            BalatroEntityNet(
                ModelConfig(
                    **TINY,
                    associative_delta_memory_dim=4,
                    **extra,
                )
            )
        except ValueError as exc:
            assert "mutually exclusive" in str(exc)
        else:
            raise AssertionError("model mutual exclusion was not enforced")
    for kwargs in (
        dict(temporal_memory_dim=8),
        dict(selective_ssm_memory_dim=8),
    ):
        try:
            RolloutBuffer(
                2,
                3,
                associative_delta_memory_dim=4,
                **kwargs,
            )
        except ValueError as exc:
            assert "mutually exclusive" in str(exc)
        else:
            raise AssertionError("buffer mutual exclusion was not enforced")


def test_associative_exact_identity_for_zero_nonzero_and_nan_state() -> None:
    torch.manual_seed(2902)
    base = BalatroEntityNet(ModelConfig(**TINY)).eval()
    model = BalatroEntityNet(
        ModelConfig(**TINY, associative_delta_memory_dim=4)
    ).eval()
    load_state_dict_compat(model, base.state_dict())
    args = _inputs()
    expected = base(*args)
    for memory in (
        torch.zeros(2, 4, 8),
        torch.randn(2, 4, 8),
        torch.full((2, 4, 8), float("nan")),
    ):
        actual = model(
            *args,
            associative_delta_memory=memory,
            return_associative_delta_memory=True,
        )
        assert len(actual) == 8
        assert actual[-1].shape == (2, 4, 8)
        assert torch.isfinite(actual[-1]).all()
        for left, right in zip(expected, actual[:7]):
            assert torch.equal(left, right)


def test_associative_delta_rule_formula_and_same_key_overwrite() -> None:
    torch.manual_seed(2903)
    model = BalatroEntityNet(
        ModelConfig(**TINY, associative_delta_memory_dim=4)
    ).train()
    with torch.no_grad():
        model.associative_delta_out.weight.fill_(0.01)
    x = torch.randn(2, 32)
    prev = torch.randn(2, 4, 8)
    memory, delta = model._associative_delta_memory_step(x, prev)
    clean = torch.nan_to_num(x, nan=0.0)
    key = F.normalize(
        model.associative_delta_key(clean), p=2, dim=-1, eps=1e-6
    )
    value = torch.tanh(model.associative_delta_value(clean))
    query = model.associative_delta_query(clean)
    old = torch.einsum("bhk,bk->bh", prev, key)
    rule = (value - old).unsqueeze(-1) * key.unsqueeze(1)
    decay = torch.sigmoid(model.associative_delta_lambda_logit).view(1, 4, 1)
    expected_memory = decay * prev + rule
    read = torch.einsum("bhk,bk->bh", expected_memory, query)
    expected_delta = model.associative_delta_out(
        model.associative_delta_norm(read)
    )
    assert torch.allclose(memory, expected_memory, atol=1e-6, rtol=1e-6)
    assert torch.allclose(delta, expected_delta, atol=1e-6, rtol=1e-6)

    zero_prev = torch.zeros(2, 4, 8)
    written, _ = model._associative_delta_memory_step(x, zero_prev)
    located = torch.einsum("bhk,bk->bh", written, key)
    assert torch.allclose(located, value, atol=1e-6, rtol=1e-6)

    finite, _ = model._associative_delta_memory_step(
        x, torch.full_like(prev, float("nan"))
    )
    assert torch.isfinite(finite).all()


def test_associative_reset_and_buffer_layout() -> None:
    memory_next = torch.arange(24, dtype=torch.float32).reshape(3, 2, 4)
    reset = _reset_associative_memory_on_done(
        memory_next, torch.tensor([False, True, False])
    )
    assert torch.equal(reset[0], memory_next[0])
    assert torch.count_nonzero(reset[1]) == 0
    assert torch.equal(reset[2], memory_next[2])

    buf = RolloutBuffer(2, 3, associative_delta_memory_dim=2)
    assert buf.associative_delta_memory.shape == (2, 3, 2, 4)
    for t in range(2):
        for n in range(3):
            buf.associative_delta_memory[t, n] = (
                torch.arange(8, dtype=torch.float32).reshape(2, 4) + 10 * t + n
            )
    flat = buf.associative_delta_memory.reshape(6, 2, 4)
    for t in range(2):
        for n in range(3):
            expected = (
                torch.arange(8, dtype=torch.float32).reshape(2, 4) + 10 * t + n
            )
            assert torch.equal(flat[t * 3 + n], expected)


def test_associative_gradients_reach_all_new_tensors() -> None:
    torch.manual_seed(2904)
    model = BalatroEntityNet(
        ModelConfig(**TINY, associative_delta_memory_dim=4)
    ).train()
    params = [
        (name, p)
        for name, p in model.named_parameters()
        if name.startswith("associative_delta_")
    ]
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith("associative_delta_"))
    with torch.no_grad():
        model.associative_delta_out.weight.fill_(0.01)
    memory_next, delta = model._associative_delta_memory_step(
        torch.randn(2, 32), torch.randn(2, 4, 8)
    )
    (memory_next.square().mean() + delta.square().mean()).backward()
    for name, parameter in params:
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert torch.count_nonzero(parameter.grad) > 0, name


def test_associative_extras_compatible_with_successor_and_cpc() -> None:
    torch.manual_seed(2905)
    model = BalatroEntityNet(
        ModelConfig(
            **TINY,
            associative_delta_memory_dim=4,
            successor_future_dim=8,
            temporal_cpc_dim=4,
        )
    ).eval()
    out = model(
        *_inputs(),
        associative_delta_memory=torch.zeros(2, 4, 8),
        return_associative_delta_memory=True,
        return_successor=True,
        return_temporal_cpc_latent=True,
    )
    assert len(out) == 10
    assert out[7].shape == (2, 4, 8)
    assert out[8].shape == (2, NUM_SUBSETS, 8)
    assert out[9].shape == (2, 32)


def test_associative_ppo_update_reports_metrics_and_backprops() -> None:
    from prnt.ppo import build_muon_adamw_optimizers
    from prnt.train import ModelEMA, TrainConfig, ppo_update

    torch.manual_seed(2906)
    model = BalatroEntityNet(
        ModelConfig(**TINY, associative_delta_memory_dim=2)
    )
    with torch.no_grad():
        model.associative_delta_out.weight.fill_(0.01)
    t_steps, n_envs = 2, 2
    buf = RolloutBuffer(
        t_steps, n_envs, associative_delta_memory_dim=2
    )
    buf.global_feats[:, :, 1] = 1.0
    buf.tok_valid[:, :, :10] = True
    buf.action_mask[:, :, :8] = True
    buf.actions.zero_()
    for t in range(t_steps):
        for n in range(n_envs):
            buf.associative_delta_memory[t, n] = (
                torch.arange(8, dtype=torch.float32).reshape(2, 4) * 0.01
                + 0.1 * t
                + 0.05 * n
            )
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
        logits = model(
            *inputs,
            associative_delta_memory=buf.associative_delta_memory.reshape(
                t_steps * n_envs, 2, 4
            ),
            return_associative_delta_memory=True,
        )[0]
        buf.log_probs.copy_(
            torch.log_softmax(logits, dim=-1)[:, 0].view(t_steps, n_envs)
        )
    cfg = TrainConfig(
        num_envs=n_envs,
        rollout_steps=t_steps,
        minibatch_size=t_steps * n_envs,
        microbatch_size=t_steps * n_envs,
        ppo_epochs=1,
        associative_delta_memory_dim=2,
        future_coef=0.0,
        successor_future_coef=0.0,
        aux_coef=0.0,
        money_coef=0.0,
        sil_coef=0.0,
        cf_bc_coef=0.0,
        target_kl=0.0,
    )
    opt_muon, opt_adam = build_muon_adamw_optimizers(model)
    ema = ModelEMA(model)
    stats = ppo_update(
        model,
        opt_muon,
        opt_adam,
        ema,
        buf,
        torch.tensor([[1.0, -1.0], [-1.0, 1.0]]),
        torch.zeros(t_steps, n_envs),
        cfg,
        torch.device("cpu"),
    )
    assert stats["associative_memory_norm"] > 0.0
    assert stats["associative_memory_update_norm"] > 0.0
    assert stats["associative_memory_retention_cos"] != 0.0
    assert abs(stats["associative_memory_lambda_mean"] - 0.98) < 1e-6
    assert stats["associative_memory_out_l2"] > 0.0
    assert any(
        p.grad is not None and torch.count_nonzero(p.grad) > 0
        for name, p in model.named_parameters()
        if name.startswith("associative_delta_")
    )


def test_evaluate_model_carries_associative_memory(monkeypatch) -> None:
    import numpy as np

    import prnt.evaluate as evaluate_mod

    seen: list[torch.Tensor] = []

    class FakeModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.cfg = SimpleNamespace(
                temporal_memory_dim=0,
                selective_ssm_memory_dim=0,
                associative_delta_memory_dim=2,
                option_critic_options=0,
                episodic_success_memory=False,
            )
            self.dummy = torch.nn.Parameter(torch.zeros(1))

        def forward(
            self,
            g,
            *_args,
            associative_delta_memory=None,
            return_associative_delta_memory=False,
        ):
            assert associative_delta_memory is not None
            seen.append(associative_delta_memory.detach().clone())
            next_memory = associative_delta_memory + g[:, 0].view(-1, 1, 1)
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
            return out + (next_memory,) if return_associative_delta_memory else out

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
    assert torch.equal(seen[1], torch.ones(1, 2, 4))


def test_endless_eval_carries_associative_memory(monkeypatch) -> None:
    import numpy as np

    module_path = (
        Path(__file__).resolve().parents[3]
        / "scratch_v4"
        / "endless_eval.py"
    )
    spec = importlib.util.spec_from_file_location(
        "_overlay_associative_endless_eval", module_path
    )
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
                associative_delta_memory_dim=2,
                option_critic_options=0,
                episodic_success_memory=False,
            )

        def forward(
            self,
            g,
            *_args,
            associative_delta_memory=None,
            return_associative_delta_memory=False,
        ):
            seen.append(associative_delta_memory.detach().clone())
            next_memory = associative_delta_memory + g[:, 1].view(-1, 1, 1)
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
            return out + (next_memory,) if return_associative_delta_memory else out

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
    assert torch.equal(seen[1], torch.ones(1, 2, 4))
