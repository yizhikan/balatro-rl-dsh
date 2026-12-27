from __future__ import annotations

import copy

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


def _inputs():
    from prnt.env import ACTION_DIM, D_GLOBAL, D_PREVIEW, D_TOKEN, MAX_TOKENS, NUM_SUBSETS

    g = torch.zeros(2, D_GLOBAL)
    g[:, 1] = 1.0
    valid = torch.zeros(2, MAX_TOKENS, dtype=torch.bool)
    valid[:, :10] = True
    kind = torch.zeros(2, MAX_TOKENS, dtype=torch.long)
    center = torch.zeros(2, MAX_TOKENS, dtype=torch.long)
    slot = torch.zeros(2, MAX_TOKENS, dtype=torch.long)
    feats = torch.randn(2, MAX_TOKENS, D_TOKEN) * 0.1
    previews = torch.randn(2, NUM_SUBSETS, D_PREVIEW)
    mask = torch.ones(2, ACTION_DIM, dtype=torch.bool)
    return g, valid, kind, center, slot, feats, previews, mask


def test_episodic_disabled_and_adam_only() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat
    from prnt.ppo import build_muon_adamw_optimizers

    torch.manual_seed(801)
    base = BalatroEntityNet(ModelConfig(**COMMON))
    adapted = BalatroEntityNet(ModelConfig(**COMMON, episodic_success_memory=True))
    assert not any(k.startswith("episodic_success_") for k in base.state_dict())
    load_state_dict_compat(adapted, base.state_dict())
    keys = {
        k: v
        for k, v in adapted.state_dict().items()
        if k.startswith("episodic_success_")
    }
    assert set(keys) == {
        "episodic_success_gate.0.weight",
        "episodic_success_gate.0.bias",
        "episodic_success_gate.2.weight",
        "episodic_success_gate.2.bias",
    }
    assert torch.count_nonzero(adapted.episodic_success_gate[-1].weight) == 0
    assert torch.count_nonzero(adapted.episodic_success_gate[-1].bias) == 0
    # ds=16: (19*16+16) + (16+1) = 337
    assert sum(p.numel() for p in adapted.episodic_success_gate.parameters()) == 337
    muon, adamw = build_muon_adamw_optimizers(adapted)
    prefix = {id(p) for p in adapted.episodic_success_gate.parameters()}
    muon_ids = {id(p) for group in muon.param_groups for p in group["params"]}
    adam_ids = {id(p) for group in adamw.param_groups for p in group["params"]}
    assert prefix <= adam_ids and prefix.isdisjoint(muon_ids)


def test_episodic_empty_and_nonempty_bank_are_identity_at_startup() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat

    torch.manual_seed(802)
    base = BalatroEntityNet(ModelConfig(**COMMON)).eval()
    adapted = BalatroEntityNet(
        ModelConfig(**COMMON, episodic_success_memory=True)
    ).eval()
    load_state_dict_compat(adapted, base.state_dict())
    args = _inputs()
    keys = torch.randn(3, 16)
    actions = torch.tensor([1, 2, 3], dtype=torch.int16)
    values = torch.ones(3)
    with torch.inference_mode():
        expected = base(*args)
        empty = adapted(*args)
        nonempty = adapted(
            *args,
            episodic_bank_keys=keys,
            episodic_bank_actions=actions,
            episodic_bank_values=values,
            episodic_top_k=2,
        )
    assert len(empty) == len(nonempty) == 7
    assert all(torch.equal(a, b) for a, b in zip(empty, expected))
    assert all(torch.equal(a, b) for a, b in zip(nonempty, expected))


def test_episodic_live_retrieval_matches_saved_ppo_replay() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat

    torch.manual_seed(803)
    base = BalatroEntityNet(ModelConfig(**COMMON)).eval()
    model = BalatroEntityNet(
        ModelConfig(**COMMON, episodic_success_memory=True)
    ).eval()
    load_state_dict_compat(model, base.state_dict())
    # Make the gate an exact constant 1 while still using the production zero
    # initialization path for all earlier parameters.
    with torch.no_grad():
        model.episodic_success_gate[-1].bias.fill_(1.0)
    args = _inputs()
    keys = torch.zeros(3, 16)
    keys[0, 0] = 1.0
    keys[1, 0] = 1.0
    keys[2, 1] = 1.0
    actions = torch.tensor([3, 4, 5], dtype=torch.int16)
    values = torch.tensor([1.0, 1.0, 1.0])
    with torch.inference_mode():
        no_bank = model(*args)
        live = model(
            *args,
            episodic_bank_keys=keys,
            episodic_bank_actions=actions,
            episodic_bank_values=values,
            episodic_top_k=2,
            return_episodic_retrieval=True,
        )
        saved = model(
            *args,
            episodic_action_ids=live[8],
            episodic_weights=live[9],
            episodic_values=live[10],
            episodic_max_sim=live[11],
            episodic_top_k=2,
        )
    assert len(live) == 12
    assert live[7].shape == (2, 16)
    assert live[8].shape == live[9].shape == live[10].shape == (2, 2)
    assert torch.equal(live[0], saved[0])
    assert torch.equal(live[6], saved[6])
    # Only play logits consume the retrieval mixture.
    assert torch.count_nonzero(live[0][:, 637:] - no_bank[0][:, 637:]) == 0


def test_episodic_bank_is_causal_won_play_only_and_bounded() -> None:
    from prnt.train import EpisodicSuccessBank, RolloutBuffer, append_won_episodes_to_bank

    buf = RolloutBuffer(3, 2, episodic_memory_dim=16, episodic_memory_top_k=2)
    buf.actions.fill_(999)
    bank = EpisodicSuccessBank(capacity=3, key_dim=16)
    assert append_won_episodes_to_bank(buf, bank) == 0
    assert bank.size == 0

    buf.ep_won_step.zero_()
    buf.ep_won_step[0, 0] = True
    buf.ep_won_step[1, 0] = True
    buf.ep_won_step[2, 1] = True
    buf.actions[0, 0] = 5
    buf.actions[1, 0] = 637  # discard, not play
    buf.actions[2, 1] = 7
    buf.episodic_key.zero_()
    buf.episodic_key[0, 0, 0] = 1.0
    buf.episodic_key[2, 1, 1] = 2.0
    assert append_won_episodes_to_bank(buf, bank) == 2
    assert sorted(int(x) for x in bank.actions[: bank.size].tolist()) == [5, 7]
    assert bank.write_count == 2

    # FIFO overwrite keeps the newest data and never grows past capacity.
    bank.append(
        torch.tensor([[3.0] + [0.0] * 15, [4.0] + [0.0] * 15]),
        torch.tensor([8, 9]),
        torch.tensor([1.0, 1.0]),
    )
    assert bank.size == bank.capacity == 3
    snapshot_actions = bank.snapshot(torch.device("cpu"))[1]
    assert int(snapshot_actions.max()) == 9


def test_episodic_bank_payload_and_nan_masking() -> None:
    from prnt.model import BalatroEntityNet, ModelConfig
    from prnt.train import EpisodicSuccessBank, episodic_bank_extra

    torch.manual_seed(804)
    bank = EpisodicSuccessBank(capacity=4, key_dim=16)
    bank.append(
        torch.randn(2, 16), torch.tensor([1, 2]), torch.tensor([1.0, 1.0])
    )
    payload = copy.deepcopy(episodic_bank_extra(bank)["episodic_success_bank"])
    restored = EpisodicSuccessBank(capacity=4, key_dim=16)
    restored.load_payload(payload)
    assert restored.size == bank.size and restored.cursor == bank.cursor
    assert torch.equal(restored.keys, bank.keys)
    assert torch.equal(restored.actions, bank.actions)
    assert torch.equal(restored.values, bank.values)

    model = BalatroEntityNet(
        ModelConfig(**COMMON, episodic_success_memory=True)
    )
    with torch.no_grad():
        model.episodic_success_gate[-1].bias.fill_(0.25)
    key = torch.randn(2, 16)
    ids = torch.tensor([[1, 2], [3, 4]])
    weights = torch.tensor([[0.7, 0.3], [0.5, 0.5]])
    weights[1, 0] = float("nan")
    values = torch.ones(2, 2)
    valid = torch.zeros(2, 637, dtype=torch.bool)
    valid[0, [1, 2]] = True
    valid[1, [3, 4]] = True
    delta, gate = model._episodic_success_residual(
        key, ids, weights, values, torch.ones(2), valid
    )
    assert torch.isfinite(delta).all() and torch.isfinite(gate).all()
    assert torch.count_nonzero(delta[~valid]) == 0


def test_episodic_ppo_replay_trains_gate_from_saved_retrieval() -> None:
    from prnt.env import ACTION_DIM, D_PREVIEW, D_TOKEN, MAX_TOKENS, NUM_SUBSETS
    from prnt.model import BalatroEntityNet, ModelConfig
    from prnt.ppo import build_muon_adamw_optimizers
    from prnt.train import ModelEMA, RolloutBuffer, TrainConfig, ppo_update

    torch.manual_seed(805)
    model = BalatroEntityNet(
        ModelConfig(**COMMON, episodic_success_memory=True)
    )
    t_steps, n_envs, k = 4, 2, 2
    buf = RolloutBuffer(
        t_steps,
        n_envs,
        episodic_memory_dim=16,
        episodic_memory_top_k=k,
    )
    buf.global_feats[:, :, 1] = 1.0
    buf.tok_valid[:, :, :10] = True
    buf.action_mask[:, :, :8] = True
    buf.actions.zero_()
    buf.episodic_action_ids.zero_()
    buf.episodic_weights.zero_()
    buf.episodic_weights[:, :, 0] = 1.0
    buf.episodic_values.fill_(1.0)
    buf.episodic_max_sim.fill_(1.0)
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
        # At zero gate this is the exact parent policy.
        logits = model(*inputs)[0]
        buf.log_probs.copy_(
            torch.log_softmax(logits, dim=-1)[:, 0].view(t_steps, n_envs)
        )
    before = model.episodic_success_gate[-1].bias.detach().clone()
    cfg = TrainConfig(
        num_envs=n_envs,
        rollout_steps=t_steps,
        minibatch_size=t_steps * n_envs,
        microbatch_size=t_steps * n_envs,
        ppo_epochs=1,
        episodic_success_memory=True,
        episodic_memory_top_k=k,
        episodic_memory_capacity=4,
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
        torch.ones(t_steps, n_envs),
        torch.zeros(t_steps, n_envs),
        cfg,
        torch.device("cpu"),
    )
    assert torch.isfinite(torch.tensor(stats["pg_loss"]))
    assert not torch.equal(before, model.episodic_success_gate[-1].bias.detach())
    assert torch.count_nonzero(model.episodic_success_gate[-1].weight.grad) > 0


def test_episodic_async_is_fail_closed(tmp_path) -> None:
    from prnt.train import TrainConfig, train

    with pytest.raises(ValueError, match="synchronous rollout"):
        train(
            TrainConfig(
                episodic_success_memory=True,
                async_rollout=True,
                run_dir=str(tmp_path / "episodic_async"),
            )
        )
