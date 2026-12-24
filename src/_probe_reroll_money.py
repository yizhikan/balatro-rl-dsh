"""[诊断 · v3.1] 为什么「有 DC 也不重掷」？先查「钱」这条：

同一个「杀手 Boss + DC」选盲注局面，只改**手里有多少钱**，看策略给 RerollBoss 的
概率怎么变、critic 的 V 怎么变。

如果钱少（=10，重掷完就剩 $0）时 P(RerollBoss) 明显低于钱多（=30/50），说明
**练习局构造的 `money=10` 教会了它「重掷会把自己花穷」** ⇒ 该把构造的钱调高
（真实玩家买 DC 那会儿通常不止 $10）。

用法： python src/_probe_reroll_money.py <ckpt> [步数]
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
MONIES = (10.0, 20.0, 40.0)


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
    pick = int(np.argmax(np.where(mask, logits.numpy(), -1e9)))
    return v_mac, p_rb, pick, bool(mask[ACT_REROLL_BOSS])


def main() -> int:
    ck = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "logs" / "ckpt_v31_s3.pt"
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 800
    model, device = load(ck)
    seeds = list(SPLIT_MAP["FINAL-3000"])[:32]
    env = FastBalatroVecEnv(32, back_keys=["b_red"], stakes=[8], seed=5, num_threads=8,
                            auto_reset=True)
    b = env.reset(seeds=seeds)

    p_money: dict[float, list[float]] = defaultdict(list)
    v_money: dict[float, list[float]] = defaultdict(list)
    pick_rb = {m: 0 for m in MONIES}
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
            if n_states >= 30:
                break
            snap = env.snapshot_env(i)
            ok = False
            for money in MONIES:
                new = construct_reroll_snapshot(snap, "bl_wall", money=money)
                if new is None:
                    continue
                env.restore_and_encode(i, new, None)
                v, p, pick, legal = eval_one(model, device, env, i)
                if not legal:
                    continue
                ok = True
                p_money[money].append(p)
                v_money[money].append(v)
                if pick == ACT_REROLL_BOSS:
                    pick_rb[money] += 1
            env.restore_and_encode(i, snap, None)
            if ok:
                n_states += 1
        b = env.step(acts)
        if n_states >= 30:
            break

    print(f"用了 {n_states} 个 ante>=4 的选盲注局面（The Wall + Director's Cut），只改手里的钱：")
    print(f"{'money':>8}{'n':>5}{'V(mean)':>11}{'P(RerollBoss)':>16}{'argmax=重掷':>13}")
    for money in MONIES:
        ps, vs = p_money.get(money) or [], v_money.get(money) or []
        if not ps:
            continue
        print(f"{money:>8.0f}{len(ps):>5}{np.mean(vs):>11.3f}"
              f"{100 * np.mean(ps):>15.2f}%{pick_rb[money]:>10}/{len(ps)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
