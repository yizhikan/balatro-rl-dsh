"""Tests for the two ablations: saved-state boss practice and test-time boss search.

Also covers plateau LR halving, which lives alongside boss practice in `train.py`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from prnt.boss_practice import BossPracticeBuffer, value_to_win_prob
from prnt.env import FastBalatroVecEnv
from prnt.model import BalatroEntityNet, ModelConfig
from prnt.search import BossSearchAgent, SearchConfig, evaluate_with_search
from prnt.train import TrainConfig, train


def test_boss_practice_priority_and_retirement() -> None:
    buf = BossPracticeBuffer(capacity=4, min_ante=5, max_replays=3, seed=7)
    s_easy = buf.add("{}", ante=5, is_boss=False, is_shop=False, p_init=0.95)
    s_mid = buf.add("{}", ante=7, is_boss=True, is_shop=False, p_init=0.50)
    s_hard = buf.add("{}", ante=8, is_boss=False, is_shop=False, p_init=0.05)

    # Frontier 50/50 state should vastly dominate sampling over 0.95 / 0.05 states.
    counts = {s_easy: 0, s_mid: 0, s_hard: 0}
    for _ in range(300):
        e = buf.sample()
        assert e is not None
        counts[e.state_id] += 1
    assert counts[s_mid] > 240

    # Recording max_replays outcomes retires the state cleanly.
    buf.record_outcome(s_mid, True)
    buf.record_outcome(s_mid, False)
    assert len(buf) == 3
    buf.record_outcome(s_mid, True)
    assert len(buf) == 2

    # Capacity eviction works cleanly.
    buf.add("{}", ante=6, is_boss=False, is_shop=True, p_init=0.5)
    buf.add("{}", ante=6, is_boss=False, is_shop=True, p_init=0.5)
    buf.add("{}", ante=6, is_boss=False, is_shop=True, p_init=0.5)
    assert len(buf) == 4
    assert 0.05 <= value_to_win_prob(2.5) <= 0.95


def test_failure_driven_priority_follows_death_profile() -> None:
    """Phase 4a: practice mass follows where complete runs die."""
    buf = BossPracticeBuffer(capacity=8, min_ante=4, max_replays=99, seed=3, failure_driven=True)
    s_a5 = buf.add("{}", ante=5, is_boss=False, is_shop=False, p_init=0.5)
    s_a7 = buf.add("{}", ante=7, is_boss=False, is_shop=False, p_init=0.5)
    # Identical win-probability → without failures both are sampled equally.
    counts = {s_a5: 0, s_a7: 0}
    for _ in range(200):
        e = buf.sample()
        assert e is not None
        counts[e.state_id] += 1
    assert 60 < counts[s_a5] < 140

    # 90% of deaths at ante 7 → ante-7 practice must dominate.
    for _ in range(90):
        buf.note_failure(7)
    for _ in range(10):
        buf.note_failure(5)
    assert buf.failure_mode() == 7
    assert buf.failure_prior(7) > 3.0 * buf.failure_prior(5)
    counts = {s_a5: 0, s_a7: 0}
    for _ in range(200):
        e = buf.sample()
        assert e is not None
        counts[e.state_id] += 1
    assert counts[s_a7] > 3 * counts[s_a5]
    assert buf.failure_floor() == 5
    assert buf.stats()["bp_fail_mode_ante"] == 7.0


def test_restore_and_encode_updates_buffers() -> None:
    env = FastBalatroVecEnv(num_envs=2, back_keys=["b_red"], stakes=[8], seed=11, num_threads=2)
    batch = env.reset()
    # Advance env 0 from BlindSelect into SelectingHand.
    act_select = int(np.flatnonzero(batch.action_mask[0])[0])
    batch = env.step(np.array([act_select, act_select], dtype=np.int64))
    snap = env.snapshot_env(0)
    assert float(batch.global_feats[0, 1]) > 0.5  # SelectingHand

    # Reset env 1 to BlindSelect, then restore env 1 from env 0's SelectingHand snapshot.
    env.reset()
    assert float(env.global_feats[1, 0]) > 0.5  # BlindSelect
    env.restore_and_encode(1, snap, resample_seed=999)
    assert float(env.global_feats[1, 1]) > 0.5  # Now SelectingHand
    assert not bool(env.is_macro[1])
    assert int(env.action_mask[1].sum()) > 0


def test_same_seed_restart_reproduces_the_run() -> None:
    """Phase 4a: restoring a run-start snapshot with `resample_seed=None` is bit-exact.

    Replaying the same actions inside the episode reproduces the identical state; the run only
    diverges after it ends, where the env auto-resets onto a fresh random seed (env-side RNG,
    deliberately not part of the snapshot).
    """
    env = FastBalatroVecEnv(num_envs=2, back_keys=["b_red"], stakes=[8], seed=5, num_threads=2)
    batch = env.reset(seeds=["AAAAAAA1", "AAAAAAA2"])
    start_snap = env.snapshot_env(0)
    start_hash = env.state_hash(0)

    actions: list[int] = []
    hashes: list[str] = []
    while len(actions) < 64:
        a0 = int(np.flatnonzero(batch.action_mask[0])[0])
        actions.append(a0)
        a1 = int(np.flatnonzero(batch.action_mask[1])[0])
        batch = env.step(np.array([a0, a1], dtype=np.int64))
        hashes.append(env.state_hash(0))
        if bool(batch.terminated[0] | batch.truncated[0]):
            break
    assert len(actions) >= 3, "episode should last a few steps before ending"

    # Same-seed restart: no hidden resample → identical state, identical replay.
    env.restore_and_encode(0, start_snap, None)
    assert env.state_hash(0) == start_hash
    for k, a0 in enumerate(actions[:-1]):
        a1 = int(np.flatnonzero(batch.action_mask[1])[0])
        batch = env.step(np.array([a0, a1], dtype=np.int64))
        assert env.state_hash(0) == hashes[k], f"diverged at step {k}"


def test_stage3_boss_practice_and_plateau_lr_smoke(tmp_path: Path) -> None:
    cfg = TrainConfig(
        num_envs=8,
        num_threads=2,
        rollout_steps=16,
        back_keys=("b_red", "b_blue"),
        stakes=(6, 8),
        total_steps=384,
        minibatch_size=64,
        microbatch_size=32,
        ppo_epochs=1,
        d_model=64,
        n_layers=1,
        n_heads=4,
        d_ff=128,
        d_subset=32,
        run_dir=str(tmp_path / "s3_smoke"),
        eval_every=1,
        eval_seeds=2,
        eval_batch_envs=2,
        eval_stake=8,
        eval_all_decks=True,
        save_every=3,
        boss_practice_prob=0.5,
        boss_practice_min_ante=1,
        boss_practice_warmup=1,
        boss_practice_capture_prob=1.0,
        boss_practice_failure_driven=True,
        retry_same_seed_prob=1.0,
        retry_same_seed_max=1,
        lr_plateau_patience=1,
    )
    rec = train(cfg)
    assert rec["bp_size"] >= 1.0
    assert "loss_mode_ante" in rec and "retry_win_rate" in rec
    assert rec["bp_failure_driven"] == 1.0
    assert (tmp_path / "s3_smoke" / "best.pt").exists()
    assert (tmp_path / "s3_smoke" / "latest.pt").exists()


def test_boss_search_agent_smoke() -> None:
    model = BalatroEntityNet(ModelConfig(d_model=64, n_layers=1, n_heads=4, d_ff=128, d_subset=32))
    scfg = SearchConfig(
        num_worlds=4,
        top_k=3,
        min_ante=1,
        boss_only=False,
        skip_top1_prob=1.0,
        max_rollout_steps=6,
        num_threads=2,
    )
    res = evaluate_with_search(
        model,
        split="DEV-500",
        limit=2,
        back="b_red",
        stake=8,
        search_cfg=scfg,
        device=torch.device("cpu"),
    )
    assert res.n_seeds == 2
    assert res.searches_run >= 1
    agent = BossSearchAgent(model, scfg, device=torch.device("cpu"))
    assert agent.searches_run == 0
