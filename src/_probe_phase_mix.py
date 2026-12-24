"""[v3.2] 「从盲注开局练，后面不也会遇到商店吗？」—— 量一下普通对局里各阶段的步数占比。

输出：
  - 各 phase 的步数占比（0 选盲注 / 1 出牌 / 2 结分 / 3 商店 / 4 开卡包）
  - **ante>=4 阶段**里的商店步数 / 出牌步数（= 从盲注开局练习时能"顺带"练到多少商店决策）
  - 每局平均能进几次 ante>=4 的商店（而盲注开局练习要打通那一轮才进得去）

用法： python src/_probe_phase_mix.py <ckpt> [局数]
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
if _VENV_PY.exists() and Path(_VENV_PY).resolve() != Path(sys.executable).resolve():
    raise SystemExit(subprocess.call([str(_VENV_PY), str(Path(__file__).resolve()), *sys.argv[1:]]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from prnt.env import FastBalatroVecEnv  # noqa: E402
from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat  # noqa: E402
from prnt.seeds import SPLIT_MAP  # noqa: E402

NAMES = {0: "选盲注", 1: "出牌", 2: "结分", 3: "商店", 4: "开卡包", 5: "结束"}


def main() -> int:
    ck = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "logs" / "ckpt_v31_s3.pt"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 64
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    c = torch.load(ck, map_location="cpu", weights_only=False)
    m = BalatroEntityNet(ModelConfig(**c["model_config"]))
    load_state_dict_compat(m, {k.removeprefix("_orig_mod."): v for k, v in c["model"].items()})
    m.to(device).eval()

    seeds = list(SPLIT_MAP["DEV-500"])[:n]
    env = FastBalatroVecEnv(n, back_keys=["b_red"], stakes=[8], num_threads=8, auto_reset=False)
    b = env.reset(seeds=seeds)
    done = np.zeros(n, dtype=bool)
    cnt = {k: 0 for k in NAMES}
    cnt_late = {k: 0 for k in NAMES}
    shop_visits_late = 0
    was_shop = np.zeros(n, dtype=bool)
    for _ in range(4000):
        idx = np.flatnonzero(~done)
        if idx.size == 0:
            break
        ph = np.argmax(b.global_feats[:, :7], axis=1)
        ante = np.rint(b.global_feats[:, 8] * 8.0).astype(int)
        for i in idx:
            k = int(ph[i])
            cnt[k] = cnt.get(k, 0) + 1
            if ante[i] >= 4:
                cnt_late[k] = cnt_late.get(k, 0) + 1
                if k == 3 and not was_shop[i]:
                    shop_visits_late += 1
        was_shop = ph == 3
        with torch.inference_mode():
            lg = m(
                torch.from_numpy(b.global_feats[idx]).to(device),
                torch.from_numpy(b.tok_valid[idx]).to(device),
                torch.from_numpy(b.tok_kind[idx]).to(device),
                torch.from_numpy(b.tok_center[idx]).to(device),
                torch.from_numpy(b.tok_slot[idx]).to(device),
                torch.from_numpy(b.tok_feats[idx]).to(device),
                torch.from_numpy(b.play_previews[idx]).to(device),
                torch.from_numpy(b.action_mask[idx]).to(device),
            )[0].float()
        acts = np.zeros(n, dtype=np.int64)
        acts[idx] = lg.argmax(dim=-1).cpu().numpy()
        b = env.step(acts)
        done |= b.terminated | b.truncated

    tot = sum(cnt.values())
    print(f"检查点 {ck}  局数={n}  总步数={tot:,}")
    print("各阶段步数占比：")
    for k in sorted(NAMES):
        if cnt.get(k):
            print(f"  {NAMES[k]:<6} {cnt[k]:>8,}  {100 * cnt[k] / tot:5.1f}%")
    tl = sum(cnt_late.values())
    if tl:
        print(f"\nante>=4 的步数 {tl:,}：")
        for k in sorted(NAMES):
            if cnt_late.get(k):
                print(f"  {NAMES[k]:<6} {cnt_late[k]:>8,}  {100 * cnt_late[k] / tl:5.1f}%")
        print(f"  商店步数 / 出牌步数 = {cnt_late.get(3, 0) / max(1, cnt_late.get(1, 0)):.3f}")
        print(f"  ante>=4 商店开门次数 = {shop_visits_late}（每局 {shop_visits_late / n:.2f} 次）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
