"""[v3 · 吞吐] 采样/更新异步重叠（--async-rollout）冒烟测试。

覆盖：
  * 异步模式下能跑完多次更新（生成线程 + 双 buffer 轮换 + 权重快照同步）。
  * 记录的指标是有限数（loss 不发散、sps > 0、t_roll 为暴露等待时间 ≥ 0）。
  * 后台线程出错会被主线程重新抛出（不能静默死循环）。
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from prnt.train import TrainConfig, train


def _base_cfg(run_dir: str, **kw: object) -> TrainConfig:
    cfg = dict(
        num_envs=8,
        num_threads=2,
        rollout_steps=16,
        back_keys=("b_red",),
        stakes=(1,),
        total_steps=384,          # 128 步/更新 × 3 次更新
        minibatch_size=64,
        microbatch_size=32,
        ppo_epochs=1,
        d_model=64,
        n_layers=1,
        n_heads=4,
        d_ff=128,
        d_subset=32,
        run_dir=run_dir,
        eval_every=1,
        eval_seeds=2,
        eval_batch_envs=2,
        eval_stake=1,
        save_every=3,
        compile=False,
    )
    cfg.update(kw)
    return TrainConfig(**cfg)  # type: ignore[arg-type]


def test_async_rollout_matches_sync_update_count(tmp_path: Path) -> None:
    """异步路径要真的跑满 total_steps（不能提前退出/死循环）。"""
    rec = train(_base_cfg(str(tmp_path / "async_smoke"), async_rollout=True))
    assert rec["step"] >= 384
    assert rec["update"] == 3
    assert rec["sps"] > 0
    assert math.isfinite(rec["pg_loss"])
    assert math.isfinite(rec["v_loss"])
    # t_roll 在异步模式下 = 主线程空等后台采集的时间，必须非负且远小于整轮耗时上界
    assert rec["t_roll"] >= 0.0
    assert (tmp_path / "async_smoke" / "latest.pt").exists()


def test_async_rollout_collects_and_updates_on_rotated_buffers(tmp_path: Path) -> None:
    """转两圈 buffer：指标应持续落在正常区间，且 action 熵不塌成常数。"""
    rec = train(
        _base_cfg(
            str(tmp_path / "async_rot"),
            async_rollout=True,
            total_steps=1024,     # 8 次更新 → 双 buffer 轮换多次
            eval_every=4,
        )
    )
    assert rec["step"] >= 1024
    for k in ("pg_loss", "v_loss", "approx_kl", "clip_frac", "aux_cover", "ent_tac", "ent_mac"):
        v = rec.get(k)
        assert v is not None and math.isfinite(float(v)), f"{k} missing/not finite: {v}"
    # 熵没有塌成常数：3 次更新后动作分布仍应有可观的熵
    assert float(rec["ent_tac"]) > 1.0
    assert float(rec["ent_mac"]) > 0.0


def test_async_rollout_propagates_background_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """后台采集线程抛异常时，主线程必须把它抛出（而不是永久等待）。"""
    from prnt.env import FastBalatroVecEnv

    calls = {"n": 0}
    real_step = FastBalatroVecEnv.step
    # 每次采集 = rollout_steps(16) 次 env.step；prime 那次在主线程，之后都在后台线程。
    raise_after = 40

    def boom(self: object, actions: object) -> object:
        calls["n"] += 1
        if calls["n"] > raise_after:
            raise RuntimeError("async collect boom")
        return real_step(self, actions)  # type: ignore[arg-type]

    monkeypatch.setattr(FastBalatroVecEnv, "step", boom)
    with pytest.raises(RuntimeError, match="async collect boom"):
        train(
            _base_cfg(
                str(tmp_path / "async_err"),
                async_rollout=True,
                total_steps=1024,
            )
        )


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-q"]))
