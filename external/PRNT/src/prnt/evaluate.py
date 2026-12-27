"""Fast batched greedy evaluator over frozen seed splits (`DEV-500`, `TEST-1000`, `FINAL-3000`)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from prnt.env import ACTION_DIM, FastBalatroVecEnv
from prnt.model import BalatroEntityNet
from prnt.seeds import SPLIT_MAP, WilsonCI, wilson_ci


@dataclass(frozen=True)
class FastEvalResult:
    split: str
    n_seeds: int
    win_ci: WilsonCI
    mean_ante: float
    max_ante: int
    mean_rounds: float
    outcomes: tuple[bool, ...]


def init_local_trajectory_history(
    num_envs: int,
    history_len: int,
    d_model: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create empty per-environment history for local trajectory memory."""
    return (
        torch.zeros((num_envs, history_len, d_model), dtype=torch.float32, device=device),
        torch.zeros((num_envs, history_len), dtype=torch.long, device=device),
        torch.zeros((num_envs, history_len), dtype=torch.float32, device=device),
        torch.full((num_envs, history_len), -1, dtype=torch.long, device=device),
        torch.zeros((num_envs, history_len), dtype=torch.bool, device=device),
    )


def local_trajectory_model_kwargs(
    history: tuple[torch.Tensor, ...], active_t: torch.Tensor
) -> dict[str, torch.Tensor]:
    cls_h, actions_h, rewards_h, phases_h, valid_h = history
    return {
        "local_trajectory_prev_cls": cls_h[active_t],
        "local_trajectory_prev_actions": actions_h[active_t],
        "local_trajectory_prev_rewards": rewards_h[active_t],
        "local_trajectory_prev_phases": phases_h[active_t],
        "local_trajectory_prev_valid": valid_h[active_t],
    }


def push_local_trajectory_history(
    history: tuple[torch.Tensor, ...],
    active_t: torch.Tensor,
    *,
    base_cls: torch.Tensor,
    actions: torch.Tensor,
    rewards: torch.Tensor,
    phase_onehot: torch.Tensor,
    reset: torch.Tensor,
) -> None:
    """Append one completed decision and clear reset rows in place."""
    cls_h, actions_h, rewards_h, phases_h, valid_h = history
    history_len = int(cls_h.shape[1])
    if history_len == 0:
        return
    route = BalatroEntityNet._phase_action_route(phase_onehot)
    clean_cls = torch.nan_to_num(
        base_cls[:, : cls_h.shape[-1]].float().to(cls_h.device),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    clean_reward = torch.nan_to_num(
        rewards.float().to(rewards_h.device), nan=0.0, posinf=20.0, neginf=-20.0
    )
    clean_reward = torch.tanh(clean_reward * 0.25)
    new_cls = torch.cat((cls_h[active_t, 1:], clean_cls.unsqueeze(1)), dim=1)
    new_actions = torch.cat(
        (
            actions_h[active_t, 1:],
            actions.long().to(actions_h.device).clamp(0, ACTION_DIM - 1).unsqueeze(1),
        ),
        dim=1,
    )
    new_rewards = torch.cat(
        (rewards_h[active_t, 1:], clean_reward.unsqueeze(1)), dim=1
    )
    new_phases = torch.cat(
        (phases_h[active_t, 1:], route.long().to(phases_h.device).unsqueeze(1)),
        dim=1,
    )
    keep = (~reset.to(valid_h.device, dtype=torch.bool)).unsqueeze(1)
    new_valid = torch.cat(
        (valid_h[active_t, 1:], torch.ones((len(active_t), 1), dtype=torch.bool, device=valid_h.device)),
        dim=1,
    )
    new_valid = torch.where(keep, new_valid, torch.zeros_like(new_valid))
    zero_mask = keep.unsqueeze(-1)
    cls_h[active_t] = torch.where(zero_mask, new_cls, torch.zeros_like(new_cls))
    actions_h[active_t] = torch.where(keep, new_actions, torch.zeros_like(new_actions))
    rewards_h[active_t] = torch.where(keep, new_rewards, torch.zeros_like(new_rewards))
    phases_h[active_t] = torch.where(
        keep, new_phases, torch.full_like(new_phases, -1)
    )
    valid_h[active_t] = new_valid


@torch.inference_mode()
def evaluate_model(
    model: BalatroEntityNet,
    *,
    split: str = "DEV-500",
    limit: int | None = None,
    back: str = "b_red",
    stake: int = 1,
    batch_envs: int = 32,
    num_threads: int = 4,
    max_free_moves: int = 6,
    zero_previews: bool = False,
    episodic_bank: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    device: torch.device | None = None,
) -> FastEvalResult:
    """Evaluate `model` greedily (argmax over legal logits) on a locked seed split."""
    was_training = model.training
    model.eval()
    raw_model = getattr(model, "_orig_mod", model)
    temporal_dim = int(getattr(raw_model.cfg, "temporal_memory_dim", 0))
    selective_ssm_dim = int(
        getattr(raw_model.cfg, "selective_ssm_memory_dim", 0)
    )
    associative_dim = int(
        getattr(raw_model.cfg, "associative_delta_memory_dim", 0)
    )
    option_k = int(getattr(raw_model.cfg, "option_critic_options", 0))
    local_trajectory_dim = int(
        getattr(raw_model.cfg, "local_trajectory_dim", 0)
    )
    local_trajectory_window = int(
        getattr(raw_model.cfg, "local_trajectory_window", 8)
    )
    if sum(int(value > 0) for value in (temporal_dim, selective_ssm_dim, associative_dim)) > 1:
        raise ValueError(
            "temporal_memory_dim, selective_ssm_memory_dim and "
            "associative_delta_memory_dim are mutually exclusive"
        )
    dev = device or next(model.parameters()).device
    episodic_enabled = bool(
        getattr(raw_model.cfg, "episodic_success_memory", False)
    )
    episodic_kwargs: dict[str, object] = {}
    if episodic_enabled:
        if episodic_bank is None:
            key_dim = int(getattr(raw_model.cfg, "d_subset", 64))
            bank_keys = torch.empty((0, key_dim), dtype=torch.float32, device=dev)
            bank_actions = torch.empty((0,), dtype=torch.int16, device=dev)
            bank_values = torch.empty((0,), dtype=torch.float32, device=dev)
        else:
            bank_keys, bank_actions, bank_values = episodic_bank
            bank_keys = bank_keys.to(dev)
            bank_actions = bank_actions.to(dev)
            bank_values = bank_values.to(dev)
        episodic_kwargs = {
            "episodic_bank_keys": bank_keys,
            "episodic_bank_actions": bank_actions,
            "episodic_bank_values": bank_values,
            "episodic_top_k": 8,
        }

    seeds = list(SPLIT_MAP[split])
    if limit is not None:
        seeds = seeds[:limit]
    total = len(seeds)

    outcomes: list[bool] = []
    antes: list[float] = []
    rounds: list[float] = []

    offset = 0
    while offset < total:
        chunk = seeds[offset : offset + batch_envs]
        k = len(chunk)
        env = FastBalatroVecEnv(
            num_envs=k,
            back_keys=[back],
            stakes=[stake],
            num_threads=min(num_threads, k),
            max_free_moves=max_free_moves,
            zero_previews=zero_previews,
            auto_reset=False,
        )
        batch = env.reset(seeds=chunk)
        temporal_memory = torch.zeros(
            (k, temporal_dim or selective_ssm_dim), dtype=torch.float32, device=dev
        )
        associative_memory = torch.zeros(
            (k, associative_dim, 2 * associative_dim),
            dtype=torch.float32,
            device=dev,
        )
        option_state = torch.full(
            (k,), -1, dtype=torch.long, device=dev
        )
        local_history = (
            init_local_trajectory_history(
                k,
                local_trajectory_window - 1,
                int(getattr(raw_model.cfg, "d_model", 256)),
                dev,
            )
            if local_trajectory_dim > 0
            else None
        )
        finished = np.zeros(k, dtype=np.bool_)
        chunk_won = np.zeros(k, dtype=np.bool_)
        chunk_ante = np.ones(k, dtype=np.float32)
        chunk_rounds = np.zeros(k, dtype=np.float32)

        while not bool(finished.all()):
            active_idx = np.flatnonzero(~finished)
            actions = np.zeros(k, dtype=np.int64)

            # Run batched forward pass only on active (unfinished) envs.
            g = torch.from_numpy(batch.global_feats[active_idx]).to(dev, non_blocking=True)
            tv = torch.from_numpy(batch.tok_valid[active_idx]).to(dev, non_blocking=True)
            tk = torch.from_numpy(batch.tok_kind[active_idx]).to(dev, non_blocking=True)
            tc = torch.from_numpy(batch.tok_center[active_idx]).to(dev, non_blocking=True)
            ts = torch.from_numpy(batch.tok_slot[active_idx]).to(dev, non_blocking=True)
            tf = torch.from_numpy(batch.tok_feats[active_idx]).to(dev, non_blocking=True)
            pr = torch.from_numpy(batch.play_previews[active_idx]).to(dev, non_blocking=True)
            mk = torch.from_numpy(batch.action_mask[active_idx]).to(dev, non_blocking=True)
            option_kwargs: dict[str, object] = {}
            local_kwargs: dict[str, object] = {}
            active_t: torch.Tensor | None = None
            if local_trajectory_dim > 0:
                assert local_history is not None
                active_t = torch.as_tensor(active_idx, device=dev, dtype=torch.long)
                local_kwargs = local_trajectory_model_kwargs(
                    local_history, active_t
                )
                local_kwargs["return_local_trajectory_base"] = True
            if option_k > 0:
                active_opt = torch.as_tensor(active_idx, device=dev, dtype=torch.long)
                option_kwargs = {
                    "option_id": option_state[active_opt],
                    "option_force_id": False,
                    "option_sample": False,
                    "return_option_critic": True,
                }

            if temporal_dim > 0:
                active_t = torch.as_tensor(active_idx, device=dev, dtype=torch.long)
                model_out = model(
                    g,
                    tv,
                    tk,
                    tc,
                    ts,
                    tf,
                    pr,
                    mk,
                    temporal_memory=temporal_memory[active_t],
                    return_temporal_memory=True,
                    **local_kwargs,
                    **option_kwargs,
                    **episodic_kwargs,
                )
                logits = model_out[0]
                memory_next = model_out[7]
                temporal_memory[active_t] = memory_next.to(temporal_memory.dtype)
            elif selective_ssm_dim > 0:
                active_t = torch.as_tensor(active_idx, device=dev, dtype=torch.long)
                model_out = model(
                    g,
                    tv,
                    tk,
                    tc,
                    ts,
                    tf,
                    pr,
                    mk,
                    selective_ssm_state=temporal_memory[active_t],
                    return_selective_ssm_state=True,
                    **local_kwargs,
                    **option_kwargs,
                    **episodic_kwargs,
                )
                logits = model_out[0]
                memory_next = model_out[7]
                temporal_memory[active_t] = memory_next.to(temporal_memory.dtype)
            elif associative_dim > 0:
                active_t = torch.as_tensor(active_idx, device=dev, dtype=torch.long)
                model_out = model(
                    g,
                    tv,
                    tk,
                    tc,
                    ts,
                    tf,
                    pr,
                    mk,
                    associative_delta_memory=associative_memory[active_t],
                    return_associative_delta_memory=True,
                    **option_kwargs,
                    **episodic_kwargs,
                )
                logits = model_out[0]
                associative_memory[active_t] = model_out[7].to(
                    associative_memory.dtype
                )
            else:
                model_out = model(
                    g,
                    tv,
                    tk,
                    tc,
                    ts,
                    tf,
                    pr,
                    mk,
                    **local_kwargs,
                    **option_kwargs,
                    **episodic_kwargs,
                )
                logits = model_out[0]
            local_base_next = model_out[-1] if local_trajectory_dim > 0 else None
            if option_k > 0:
                active_t = torch.as_tensor(active_idx, device=dev, dtype=torch.long)
                option_index = (
                    7
                    + (
                        1
                        if (
                            temporal_dim > 0
                            or selective_ssm_dim > 0
                            or associative_dim > 0
                        )
                        else 0
                    )
                )
                option_state[active_t] = model_out[option_index + 2].long()
            greedy = logits.argmax(dim=-1).cpu().numpy()
            actions[active_idx] = greedy

            batch = env.step(actions)
            newly_done = (~finished) & (batch.terminated | batch.truncated)
            if local_history is not None and local_base_next is not None:
                assert active_t is not None
                active_reset = torch.as_tensor(
                    newly_done[active_idx], device=dev, dtype=torch.bool
                )
                push_local_trajectory_history(
                    local_history,
                    active_t,
                    base_cls=local_base_next,
                    actions=torch.as_tensor(actions[active_idx], device=dev),
                    rewards=torch.as_tensor(batch.rewards[active_idx], device=dev),
                    phase_onehot=g[:, :7],
                    reset=active_reset,
                )
            if bool(newly_done.any()):
                chunk_won[newly_done] = batch.ep_won[newly_done]
                chunk_ante[newly_done] = batch.ep_ante[newly_done]
                chunk_rounds[newly_done] = batch.ep_rounds[newly_done]
                if temporal_dim > 0 or selective_ssm_dim > 0:
                    temporal_memory[torch.as_tensor(newly_done, device=dev)] = 0.0
                if associative_dim > 0:
                    associative_memory[
                        torch.as_tensor(newly_done, device=dev)
                    ] = 0.0
                if option_k > 0:
                    option_state[torch.as_tensor(newly_done, device=dev)] = -1
                finished |= newly_done

        outcomes.extend(bool(x) for x in chunk_won)
        antes.extend(float(x) for x in chunk_ante)
        rounds.extend(float(x) for x in chunk_rounds)
        offset += k

    if was_training:
        model.train()

    wins = sum(outcomes)
    return FastEvalResult(
        split=split,
        n_seeds=total,
        win_ci=wilson_ci(wins, total),
        mean_ante=float(np.mean(antes)),
        max_ante=int(max(antes)),
        mean_rounds=float(np.mean(rounds)),
        outcomes=tuple(outcomes),
    )
