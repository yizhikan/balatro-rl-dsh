"""[诊断 · v3.1] 「重掷 Boss」这一步的**advantage** 到底有多大（决定它学不学得会）。

在同一个选盲注局面上量两个 V：
  V_before = V(Boss = The Wall, 手里 $m, 有 Director's Cut)
  V_after  = V(Boss = 随机普通 Boss, 手里 $(m-10), DC 已用掉)   ← 真的重掷之后的样子
ΔV = V_after − V_before 就是那一步的 advantage（不含即时 reward，重掷本身 r≈0）。

如果 ΔV ≈ 0：练习局构造的 `money=10` 让「重掷完就破产」把钱的价值抵掉了，白练。
如果 ΔV 明显 > 0：策略该学得会，学不会就是别的地方（比如熵/梯度被别的项淹没）。

用法： python src/_probe_reroll_advantage.py <ckpt> [步数]
"""
from __future__ import annotations

import subprocess
import sys
from collections import defaultdict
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
from prnt.train import construct_reroll_snapshot  # noqa: E402

ACT_REROLL_BOSS = 1276
NORMALS = ("bl_hook", "bl_head", "bl_window", "bl_club", "bl_goad", "bl_pillar")
MONIES = (10.0, 20.0, 30.0, 40.0)


def load(path: Path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = BalatroEntityNet(ModelConfig(**ck["model_config"]))
    load_state_dict_compat(m, {k.removeprefix("_orig_mod."): v for k, v in ck["model"].items()})
    return m.to(device).eval(), device


def eval_one(model, device, env, i):
    keys = ("global_feats", "tok_valid", "tok_kind", "tok_center", "tok_slot", "tok_feats",
            "play_previews", "action_mask")
    with torch.inference_mode():
        out = model(*[torch.from_numpy(getattr(env, k)[i:i + 1]).to(device) for k in keys], None)
    logits = out[0].float().cpu()[0]
    v_mac = float(out[2].float().cpu()[0])
    probs = torch.softmax(logits, dim=-1).numpy()
    mask = env.action_mask[i].astype(bool)
    p_rb = float(probs[ACT_REROLL_BOSS]) / max(1e-9, float(probs[mask].sum()))
    return v_mac, p_rb, bool(mask[ACT_REROLL_BOSS])


def main() -> int:
    ck = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "logs" / "ckpt_v31_s3.pt"
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 800
    model, device = load(ck)
    seeds = list(SPLIT_MAP["FINAL-3000"])[:32]
    env = FastBalatroVecEnv(32, back_keys=["b_red"], stakes=[8], seed=9, num_threads=8,
                            auto_reset=True)
    b = env.reset(seeds=seeds)

    before: dict[float, list[float]] = defaultdict(list)
    after: dict[float, list[float]] = defaultdict(list)
    p_before: dict[float, list[float]] = defaultdict(list)
    n_states = 0

    for _ in range(steps):
        with torch.inference_mode():
            lg = model(
                torch.from_numpy(b.global_feats).to(device),
                torch.from_numpy(b.tok_valid).to(device),
                torch.from_numpy(b.tok_kind).to(device),
                torch.from_numpy(b.tok_center).to(device),
                torch.from_numpy(b.tok_slot).to(device),
                torch.from_numpy(b.tok_feats).to(device),
                torch.from_numpy(b.play_previews).to(device),
                torch.from_numpy(b.action_mask).to(device),
                None,
            )[0].float().cpu()
        acts = lg.argmax(dim=-1).numpy().astype(np.int64)
        ph = np.argmax(b.global_feats[:, :7], axis=1)
        ante = np.rint(b.global_feats[:, 8] * 8.0).astype(int)
        for idx in np.flatnonzero((ph == 0) & (ante >= 4))[:2]:
            i = int(idx)
            if n_states >= 24:
                break
            snap = env.snapshot_env(i)
            ok = False
            for money in MONIES:
                cur = construct_reroll_snapshot(snap, "bl_wall", money=money)
                if cur is None:
                    continue
                env.restore_and_encode(i, cur, None)
                v0, p0, legal0 = eval_one(model, device, env, i)
                if not legal0:
                    continue
                vs = []
                for key in NORMALS:
                    # 重掷之后：Boss 换成随机（这里逐个取平均），钱 −$10
                    nxt = construct_reroll_snapshot(snap, key, money=money - 10.0)
                    if nxt is None:
                        continue
                    env.restore_and_encode(i, nxt, None)
                    v1, _, _ = eval_one(model, device, env, i)
                    vs.append(v1)
                if not vs:
                    continue
                ok = True
                before[money].append(v0)
                after[money].append(float(np.mean(vs)))
                p_before[money].append(p0)
            env.restore_and_encode(i, snap, None)
            if ok:
                n_states += 1
        b = env.step(acts)
        if n_states >= 24:
            break

    print(f"用了 {n_states} 个 ante>=4 的选盲注局面（Boss=The Wall，有 DC）：")
    print(f"{'money':>7}{'n':>5}{'V(墙)':>10}{'V(重掷后)':>12}{'ΔV':>9}{'P(Reroll)':>12}")
    for money in MONIES:
        if not before.get(money):
            continue
        vb = float(np.mean(before[money]))
        va = float(np.mean(after[money]))
        print(f"{money:>7.0f}{len(before[money]):>5}{vb:>10.3f}{va:>12.3f}"
              f"{va - vb:>+9.3f}{100 * np.mean(p_before[money]):>11.2f}%")
    print("\nΔV > 0 表示「重掷」按 critic 是划算的 ⇒ 该学得会；ΔV ≈ 0 就是白练。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
