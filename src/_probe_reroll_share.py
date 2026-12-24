"""[v3.1·第 5/6 次修订] 量一下：专职 reroll 练习 env 到底在 batch 里占多大比例。

用法：
    python src/_probe_reroll_share.py --envs 64 --dedicated 8 --force 0.5 --steps 4096
    # 想量「真实配置」（金注 + 真 checkpoint）：
    python src/_probe_reroll_share.py --envs 64 --dedicated 8 --force 0.5 --steps 4096 \
        --stakes 6,7,8,8 --min-ante 4 --start-from runs/v31/b_red/stage4/latest.pt
打印每个 update 的 reroll_practice / reroll_force（及占 步数 的比例）。
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "external" / "PRNT" / "src"))

from prnt.train import TrainConfig, train  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--envs", type=int, default=64)
    p.add_argument("--dedicated", type=int, default=8)
    p.add_argument("--force", type=float, default=0.5)
    p.add_argument("--steps", type=int, default=8192)
    p.add_argument("--rollout-steps", type=int, default=64)
    p.add_argument("--stakes", default="1")
    p.add_argument("--min-ante", type=int, default=1)
    p.add_argument("--start-from", default="")
    p.add_argument("--out", default="")
    a = p.parse_args()

    stakes = tuple(int(s) for s in a.stakes.split(",") if s.strip())
    tmp = Path(a.out) if a.out else Path(tempfile.mkdtemp(prefix="reroll_share_"))
    cfg = TrainConfig(
        num_envs=a.envs,
        num_threads=2,
        rollout_steps=a.rollout_steps,
        back_keys=("b_red",),
        stakes=stakes,
        total_steps=a.steps,
        minibatch_size=256,
        microbatch_size=128,
        ppo_epochs=1,
        d_model=64,
        n_layers=1,
        n_heads=4,
        d_ff=128,
        d_subset=32,
        run_dir=str(tmp / "run"),
        eval_every=0,
        save_every=0,
        reward_mode="milestone_ante",
        retry_ladder=(2, 1, 1),          # 和真实配置一致
        ladder_blind_snap_prob=0.35,
        ladder_blind_min_ante=2,
        reroll_practice_prob=0.30,
        reroll_practice_min_ante=a.min_ante,
        reroll_practice_envs=a.dedicated,
        reroll_practice_force_prob=a.force,
        boss_practice_prob=0.0,
        boss_swap_prob=0.15,
        ent_coef_tac=0.0015,
        ent_coef_mac=0.0015,
        compile=False,
    )
    # 真 checkpoint 要按它的 model_config 建网：直接抄 checkpoint 里的 config，
    # 并把 total_steps 设成「当前 step + 想量的步数」（否则 while global_step < total 直接不进）。
    if a.start_from:
        import torch

        ck = torch.load(a.start_from, map_location="cpu", weights_only=False)
        mc = ck.get("model_config") or {}
        for field in ("d_model", "n_layers", "n_heads", "d_ff", "d_subset"):
            if field in mc:
                setattr(cfg, field, mc[field])
        cfg.resume = a.start_from
        cfg.total_steps = int(ck.get("global_step", 0)) + int(a.steps)
    train(cfg)
    mfile = tmp / "run" / "metrics.jsonl"
    rows = [json.loads(ln) for ln in mfile.read_text(encoding="utf-8").splitlines() if ln.strip()]
    per_upd_steps = a.envs * cfg.rollout_steps
    print(f"\n=== envs={a.envs} dedicated={a.dedicated} ({a.dedicated / a.envs:.1%}) "
          f"force={a.force} stakes={stakes} min_ante={a.min_ante} "
          f"({per_upd_steps} steps/update) ===")
    for r in rows:
        rp = float(r.get("reroll_practice", 0.0))
        rf = float(r.get("reroll_force", 0.0))
        print(f"  step={int(r.get('step', 0)):>9,} "
              f"reroll_practice={rp:>8.0f} ({rp / per_upd_steps:6.2%}) "
              f"reroll_force={rf:>8.0f} ({rf / per_upd_steps:6.2%}) "
              f"ante={float(r.get('train_mean_ante', 0.0)):.2f} "
              f"rnd={float(r.get('train_mean_rounds', 0.0)):.2f} "
              f"win={float(r.get('train_win_rate', 0.0)):.3f}")
    if rows:
        rp = sum(float(r.get("reroll_practice", 0.0)) for r in rows)
        rf = sum(float(r.get("reroll_force", 0.0)) for r in rows)
        n = len(rows) * per_upd_steps
        print(f"  合计: reroll_practice={rp:,.0f} ({rp / n:.2%}) "
              f"reroll_force={rf:,.0f} ({rf / n:.2%})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
