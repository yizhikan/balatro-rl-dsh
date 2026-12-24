"""[诊断 · v3.1] critic 到底分不分得清「同一个局面 × 不同 Boss」？

为什么问这个：reroll-practice 已经把「DC + $10 + 杀手 Boss」的选盲注局面塞进 batch
（1.9%），但策略选 RerollBoss 的比例还是 ~1.5%。如果 critic 给「杀手 Boss」和
「普通 Boss」的 V 几乎一样，那么 RerollBoss 的 advantage ≈ 0 ⇒ **策略没东西可学**，
问题在 critic 而不是探索。

做法：跑金注对局，遇到 ante>=4 的选盲注就快照一次，然后用同一个局面构造多个
「Boss 变体」（其余完全一样），比较模型的 v_mac 与 RerollBoss 的动作概率。

用法： python src/_probe_boss_value.py <ckpt> [对局步数]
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
from prnt.train import REROLL_KILLER_BOSSES, construct_reroll_snapshot  # noqa: E402

ACT_REROLL_BOSS = 1276
ACT_SELECT_BLIND = 1274


def load(path: Path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = BalatroEntityNet(ModelConfig(**ck["model_config"]))
    load_state_dict_compat(m, {k.removeprefix("_orig_mod."): v for k, v in ck["model"].items()})
    return m.to(device).eval(), device


def eval_one(model, device, env, i):
    """返回 (v_mac, p_reroll_masked) —— 只看 env i 这一行。"""
    obs = {k: getattr(env, k)[i:i + 1] for k in (
        "global_feats", "tok_valid", "tok_kind", "tok_center", "tok_slot", "tok_feats",
        "play_previews", "action_mask")}
    with torch.inference_mode():
        out = model(
            torch.from_numpy(obs["global_feats"]).to(device),
            torch.from_numpy(obs["tok_valid"]).to(device),
            torch.from_numpy(obs["tok_kind"]).to(device),
            torch.from_numpy(obs["tok_center"]).to(device),
            torch.from_numpy(obs["tok_slot"]).to(device),
            torch.from_numpy(obs["tok_feats"]).to(device),
            torch.from_numpy(obs["play_previews"]).to(device),
            torch.from_numpy(obs["action_mask"]).to(device),
            None,
        )
    logits = out[0].float().cpu()[0]
    v_mac = float(out[2].float().cpu()[0])
    probs = torch.softmax(logits, dim=-1).numpy()
    mask = env.action_mask[i].astype(bool)
    p_rb = float(probs[ACT_REROLL_BOSS]) / max(1e-9, float(probs[mask].sum()))
    return v_mac, p_rb, bool(mask[ACT_REROLL_BOSS])


def main() -> int:
    ck = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "logs" / "ckpt_v31_s3.pt"
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 900
    model, device = load(ck)
    seeds = list(SPLIT_MAP["FINAL-3000"])[:32]
    env = FastBalatroVecEnv(32, back_keys=["b_red"], stakes=[8], seed=7, num_threads=8,
                            auto_reset=True)
    b = env.reset(seeds=seeds)

    # 变体：4 个杀手 Boss + 4 个「随便」Boss（都从同一个局面构造）
    killers = ["bl_wall", "bl_needle", "bl_water", "bl_eye"]
    normals = ["bl_hook", "bl_head", "bl_window", "bl_club"]
    v_by_boss: dict[str, list[float]] = defaultdict(list)
    p_by_boss: dict[str, list[float]] = defaultdict(list)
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
        cands = np.flatnonzero((ph == 0) & (ante >= 4))
        for idx in cands[:2]:
            i = int(idx)
            if n_states >= 24:
                break
            snap = env.snapshot_env(i)
            base = construct_reroll_snapshot(snap, "bl_wall", money=10.0)
            if base is None:
                continue
            n_states += 1
            for key in killers + normals:
                new = construct_reroll_snapshot(snap, key, money=10.0)
                if new is None:
                    continue
                env.restore_and_encode(i, new, None)
                v, p, legal = eval_one(model, device, env, i)
                if not legal:
                    continue
                v_by_boss[key].append(v)
                p_by_boss[key].append(p)
            # 恢复原局面后继续按原动作走
            env.restore_and_encode(i, snap, None)
        b = env.step(acts)
        if n_states >= 24:
            break

    print(f"用了 {n_states} 个 ante>=4 的选盲注局面 × {len(killers) + len(normals)} 个 Boss 变体")
    print(f"{'Boss':<14}{'n':>4}{'V(mean)':>10}{'V(std)':>9}{'P(RerollBoss)':>15}")
    rows = []
    for key in killers + normals:
        vs = v_by_boss.get(key) or []
        ps = p_by_boss.get(key) or []
        if not vs:
            continue
        rows.append((key, len(vs), float(np.mean(vs)), float(np.std(vs)), float(np.mean(ps))))
    for key, n, v, s, p in sorted(rows, key=lambda r: r[2]):
        tag = "  ← 杀手" if key in killers else ""
        print(f"{key:<14}{n:>4}{v:>10.3f}{s:>9.3f}{100 * p:>14.2f}%{tag}")
    kv = [r[2] for r in rows if r[0] in killers]
    nv = [r[2] for r in rows if r[0] in normals]
    if kv and nv:
        print(f"\n杀手 Boss 平均 V = {np.mean(kv):.3f}  |  普通 Boss 平均 V = {np.mean(nv):.3f}"
              f"  |  差 = {np.mean(nv) - np.mean(kv):+.3f}")
        print("（差值 ≈ 0 ⇒ critic 分不清 Boss 难度 ⇒ RerollBoss 的 advantage ≈ 0 ⇒ 策略学不动）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
