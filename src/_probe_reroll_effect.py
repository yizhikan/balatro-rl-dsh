"""[诊断] 重掷 Boss 那条线到底学到没有：
  ① 100 局金注里到底买了哪些券（Director's Cut / Retcon 有没有）
  ② 把真实局面构造成「有 DC + $10 + 杀手 Boss」的选盲注状态（= 练习局那套），看策略会不会选 RerollBoss
"""

from __future__ import annotations

import sys
import subprocess
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PRNT_SRC = ROOT / "external" / "PRNT" / "src"
if str(PRNT_SRC) not in sys.path:
    sys.path.insert(0, str(PRNT_SRC))
_VENV_PY = ROOT / "external" / "PRNT" / ".venv" / "Scripts" / "python.exe"
if _VENV_PY.exists() and Path(_VENV_PY).resolve() != Path(sys.executable).resolve():
    raise SystemExit(subprocess.call([str(_VENV_PY), str(Path(__file__).resolve()), *sys.argv[1:]]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from prnt.env import FastBalatroVecEnv, center_keys  # noqa: E402
from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat  # noqa: E402
from prnt.seeds import SPLIT_MAP  # noqa: E402
from prnt.train import VOUCHER_BUY_ACT_START, VOUCHER_TOKEN_START, construct_reroll_snapshot  # noqa: E402

ACT_REROLL_BOSS = 1276
ACT_SELECT_BLIND = 1274


def load(path: Path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = BalatroEntityNet(ModelConfig(**ck["model_config"]))
    load_state_dict_compat(m, {k.removeprefix("_orig_mod."): v for k, v in ck["model"].items()})
    return m.to(device).eval(), device


def logits_of(model, device, b, idx=None):
    if idx is None:
        idx = np.arange(b.global_feats.shape[0])
    with torch.inference_mode():
        return model(
            torch.from_numpy(b.global_feats[idx]).to(device),
            torch.from_numpy(b.tok_valid[idx]).to(device),
            torch.from_numpy(b.tok_kind[idx]).to(device),
            torch.from_numpy(b.tok_center[idx]).to(device),
            torch.from_numpy(b.tok_slot[idx]).to(device),
            torch.from_numpy(b.tok_feats[idx]).to(device),
            torch.from_numpy(b.play_previews[idx]).to(device),
            torch.from_numpy(b.action_mask[idx]).to(device),
            None,
        )[0].float().cpu()


def main() -> int:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "logs" / "ckpt_v31_s3.pt"
    model, device = load(path)
    keys = center_keys()

    # ① 买过哪些券
    seeds = list(SPLIT_MAP["FINAL-3000"])[:64]
    env = FastBalatroVecEnv(32, back_keys=["b_red"], stakes=[8], num_threads=8, auto_reset=True)
    b = env.reset(seeds=seeds[:32])
    bought: Counter[str] = Counter()
    n_games = 0
    for _ in range(1200):
        lg = logits_of(model, device, b)
        acts = lg.argmax(dim=-1).numpy().astype(np.int64)
        for i, a in enumerate(acts):
            if VOUCHER_BUY_ACT_START <= a < VOUCHER_BUY_ACT_START + 4:
                slot = int(a) - VOUCHER_BUY_ACT_START
                cid = int(b.tok_center[i, VOUCHER_TOKEN_START + slot]) - 1
                if 0 <= cid < len(keys):
                    bought[keys[cid]] += 1
        b = env.step(acts)
        n_games += int((b.terminated | b.truncated).sum())
    print(f"① {n_games} 局金注里买券（{sum(bought.values())} 次）:")
    for k, v in bought.most_common(12):
        print(f"    {k:24s} {v}")
    print(f"   Director's Cut 买过: {bought.get('v_directors_cut', 0)} 次; "
          f"Retcon: {bought.get('v_retcon', 0)} 次")

    # ② 构造「DC + $10 + 杀手 Boss」局面，看会不会重掷
    env2 = FastBalatroVecEnv(32, back_keys=["b_red"], stakes=[8], seed=11, num_threads=8, auto_reset=False)
    b2 = env2.reset(seeds=seeds[32:64])
    made = 0
    tried = 0
    rerolls = 0
    p_reroll_sum = 0.0
    for _ in range(800):
        lg = logits_of(model, device, b2)
        acts = lg.argmax(dim=-1).numpy().astype(np.int64)
        # 在「选盲注 且 ante>=4」的时刻构造一次
        ph = np.argmax(b2.global_feats[:, :7], axis=1)
        ante = np.rint(b2.global_feats[:, 8] * 8.0).astype(int)
        for i in np.flatnonzero((ph == 0) & (ante >= 4)):
            i = int(i)
            if made >= 160:
                break
            snap = env2.snapshot_env(i)
            new = construct_reroll_snapshot(snap, "bl_wall", money=10.0)
            if new is None:
                continue
            tried += 1
            env2.restore_and_encode(i, new, None)
            sub = np.array([i])
            lg2 = logits_of(model, device, b2, sub)
            mask = b2.action_mask[i]
            if not bool(mask[ACT_REROLL_BOSS]):
                continue
            made += 1
            probs = torch.softmax(lg2[0], dim=-1).numpy()
            p_rb = float(probs[ACT_REROLL_BOSS])
            p_rb_masked = p_rb / max(1e-9, float(probs[mask].sum()))
            p_reroll_sum += p_rb_masked
            pick = int(lg2[0].argmax())
            if pick == ACT_REROLL_BOSS:
                rerolls += 1
            # 选回 SelectBlind 继续跑
            b2 = env2.step(np.where(np.arange(32) == i, ACT_SELECT_BLIND, acts).astype(np.int64))
            acts = None
            break
        if acts is None:
            continue
        b2 = env2.step(acts)
        made_done = made >= 160
        if made_done:
            break
    if made:
        print(f"\n② 构造了 {made} 个「DC + $10 + The Wall」的选盲注局面（试 {tried} 次）:")
        print(f"   策略选 RerollBoss 的比例: {rerolls}/{made} = {100 * rerolls / made:.1f}%")
        print(f"   策略给 RerollBoss 的平均概率（在合法动作上归一）: {100 * p_reroll_sum / made:.2f}%")
    else:
        print("\n② 没构造出可用局面（ante>=4 的选盲注状态太少）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
