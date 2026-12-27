"""[诊断] v3 新增的观测块到底有没有「活着」的信号（喂的不是常数列）。

    python src/_probe_v3_feats_alive.py [stake=8] [steps=2000]

只跑环境（随机策略）——**不动训练机的训练**，也不需要模型。
检查：
  g[312..342]  6 个消耗品槽 ×5（能不能用 / 要不要选目标 / 用掉后牌型档位 / 同花 / 顺子）
  g[342..390]  4 个优惠券槽 ×12（买了之后各个标量怎么变，引擎真兑一次 diff 出来）
  g[390..422]  本底注券 32 维 one-hot（只在商店露过面才写）
  g[422..426]  券价格 / 差额 / 买得起 / 剩余店数
  preview row16/17（这一手喂多少成长 / 喂了几个小丑）、tok_feats[32]/[33]（各自上一步的成长）
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PRNT_SRC = ROOT / "external" / "PRNT" / "src"
if str(PRNT_SRC) not in sys.path:
    sys.path.insert(0, str(PRNT_SRC))
_VENV_PY = ROOT / "external" / "PRNT" / ".venv" / "Scripts" / "python.exe"
if _VENV_PY.exists() and Path(sys.executable).resolve() != _VENV_PY.resolve():
    raise SystemExit(subprocess.call([str(_VENV_PY), str(Path(__file__).resolve()), *sys.argv[1:]]))

import numpy as np  # noqa: E402

from prnt.env import FastBalatroVecEnv  # noqa: E402

CONS_COLS = ["usable_now", "needs_target", "best_tier_after", "can_flush_after", "can_straight_after"]
VOUCH_COLS = [
    "affordable", "handsΔ", "discardsΔ", "hand_sizeΔ", "joker_slotsΔ", "consumable_slotsΔ",
    "interest_capΔ", "reroll_costΔ", "anteΔ", "shop_friendlinessΔ", "spawn_rateΔ", "boss_rerollΔ",
]


def main() -> int:
    stake = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
    envs = 16
    env = FastBalatroVecEnv(envs, back_keys=["b_red"], stakes=[stake], seed=17, num_threads=6)
    batch = env.reset()
    rng = np.random.default_rng(11)

    cons, vouch, onehot, misc, p16, p17, tf32, tf33 = [], [], [], [], [], [], [], []
    for _ in range(steps):
        g = batch.global_feats
        cons.append(g[:, 312:342].copy())
        vouch.append(g[:, 342:390].copy())
        onehot.append(g[:, 390:422].copy())
        misc.append(g[:, 422:426].copy())
        prev = batch.play_previews
        p16.append(prev[:, :, 16].max(axis=1).copy())
        p17.append(prev[:, :, 17].max(axis=1).copy())
        tf = batch.tok_feats
        tf32.append(tf[:, :, 32].copy())
        tf33.append(tf[:, :, 33].copy())
        acts = np.empty(envs, dtype=np.int64)
        for i in range(envs):
            legal = np.flatnonzero(batch.action_mask[i])
            acts[i] = int(rng.choice(legal)) if legal.size else 1274
        batch = env.step(acts)

    C = np.concatenate(cons, axis=0)       # (N, 30)
    V = np.concatenate(vouch, axis=0)      # (N, 48)
    O = np.concatenate(onehot, axis=0)     # (N, 32)
    M = np.concatenate(misc, axis=0)       # (N, 4)
    N = C.shape[0]
    print(f"stake={stake} 样本 {N:,} 行（{envs} env × {steps} 步）\n")

    print("== g[312..342] 消耗品时机预览（6 槽 ×5）==")
    Cs = C.reshape(N, 6, 5)
    for j, name in enumerate(CONS_COLS):
        col = Cs[:, :, j]
        print(f"  {name:<18} 槽级>0 占比 {100 * (col > 0).mean():5.1f}%   max={col.max():.2f}")
    any_cons = (Cs.reshape(N, 6, 5).sum(axis=2) > 0).any(axis=1)
    print(f"  有至少一张消耗品被预览到的步占比: {100 * any_cons.mean():.1f}%")

    print("\n== g[342..390] 优惠券「买了会怎样」预览（4 槽 ×12）==")
    Vs = V.reshape(N, 4, 12)
    nonempty_slot = (Vs.sum(axis=2) > 0)
    print(f"  有券可预览的步占比: {100 * nonempty_slot.any(axis=1).mean():.1f}%"
          f"   槽数分布: {[round(100 * (nonempty_slot.sum(axis=1) == k).mean(), 1) for k in range(5)]}%")
    for j, name in enumerate(VOUCH_COLS):
        col = Vs[:, :, j]
        print(f"  {name:<18} 槽级>0 占比 {100 * (col > 0).mean():5.1f}%   max={col.max():.2f}")

    print("\n== g[390..422] 本底注券 one-hot 32 维 ==")
    s = O.sum(axis=1)
    print(f"  恰好 1 个 1 的步占比 {100 * (np.abs(s - 1.0) < 1e-6).mean():5.1f}%"
          f"   全 0 的步占比 {100 * (s < 0.5).mean():5.1f}%"
          f"   异常(既非0也非1) {100 * ((s > 0.5) & (np.abs(s - 1) > 1e-6)).mean():.2f}%")
    hit = np.flatnonzero(s > 0.5)
    if hit.size:
        idx = np.argmax(O[hit], axis=1)
        uniq = np.unique(idx)
        print(f"  出现过 {len(uniq)} 种不同的券（one-hot 位置）: {uniq[:16]}…")

    print("\n== g[422..426] 券价格 / 差额 / 买得起 / 剩余店数 ==")
    for j, name in enumerate(["价格/10", "差额/25", "买得起", "剩余店数/3"]):
        c = M[:, j]
        print(f"  {name:<12} min={c.min():.3f} max={c.max():.3f} mean={c.mean():.3f} "
              f" >0占比 {100 * (c > 0).mean():5.1f}%")

    P16, P17 = np.concatenate(p16), np.concatenate(p17)
    print(f"\n== preview row16/17（喂成长）==")
    print(f"  row16 max={P16.max():.3f}  >0占比 {100 * (P16 > 0).mean():5.1f}%")
    print(f"  row17 max={P17.max():.3f}  >0占比 {100 * (P17 > 0).mean():5.1f}%")

    T32, T33 = np.concatenate(tf32, axis=0), np.concatenate(tf33, axis=0)
    print(f"\n== tok_feats[32]/[33]（每个小丑自己上一步的成长）==")
    print(f"  [32] max={T32.max():.3f}  >0占比 {100 * (T32 > 0).mean():5.1f}%")
    print(f"  [33] max={T33.max():.3f}  >0占比 {100 * (T33 > 0).mean():5.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
