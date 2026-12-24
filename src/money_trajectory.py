"""[诊断] 钱的轨迹：每个底注开始时的钱、存活步里有多少钱、商店时手上有多少钱、死时多少钱。"""

from __future__ import annotations

import collections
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
import torch  # noqa: E402

from prnt.env import FastBalatroVecEnv  # noqa: E402
from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat  # noqa: E402
from prnt.seeds import SPLIT_MAP  # noqa: E402


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=ROOT / "runs" / "v2" / "b_red" / "stage6" / "best.pt")
    ap.add_argument("--seeds", type=int, default=300)
    ap.add_argument("--stake", type=int, default=8)
    ap.add_argument("--num-threads", type=int, default=8)
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = BalatroEntityNet(ModelConfig(**ck["model_config"]))
    load_state_dict_compat(model, {k.removeprefix("_orig_mod."): v for k, v in ck["model"].items()})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    seeds = list(SPLIT_MAP["FINAL-3000"])[: args.seeds]
    money_by_ante: dict[int, list[int]] = collections.defaultdict(list)
    n_alive = 0
    n_ge10 = 0
    n_ge25 = 0
    shop_money: list[int] = []
    death_money: list[int] = []
    win_money: list[int] = []
    for off in range(0, len(seeds), 64):
        chunk = seeds[off : off + 64]
        k = len(chunk)
        env = FastBalatroVecEnv(num_envs=k, back_keys=["b_red"], stakes=[args.stake],
                                num_threads=args.num_threads, auto_reset=False)
        batch = env.reset(seeds=chunk)
        fin = np.zeros(k, dtype=np.bool_)
        last_ante = np.zeros(k, dtype=int)
        while not bool(fin.all()):
            act = np.flatnonzero(~fin)
            with torch.inference_mode():
                logits = model(
                    torch.from_numpy(batch.global_feats[act]).to(device),
                    torch.from_numpy(batch.tok_valid[act]).to(device),
                    torch.from_numpy(batch.tok_kind[act]).to(device),
                    torch.from_numpy(batch.tok_center[act]).to(device),
                    torch.from_numpy(batch.tok_slot[act]).to(device),
                    torch.from_numpy(batch.tok_feats[act]).to(device),
                    torch.from_numpy(batch.play_previews[act]).to(device),
                    torch.from_numpy(batch.action_mask[act]).to(device),
                    None,
                )[0]
            acts = np.zeros(k, dtype=np.int64)
            acts[act] = logits.argmax(dim=-1).cpu().numpy()
            g = batch.global_feats
            money = np.rint(g[:, 28] * 25.0).astype(int)
            ante = np.rint(g[:, 8] * 8.0).astype(int)
            phase = np.argmax(g[:, :7], axis=1)
            for e in np.flatnonzero((~fin) & (phase == 0) & (ante != last_ante)):
                money_by_ante[int(ante[e])].append(int(money[e]))
                last_ante[e] = int(ante[e])
            alive = ~fin
            n_alive += int(alive.sum())
            n_ge10 += int(((money >= 10) & alive).sum())
            n_ge25 += int(((money >= 25) & alive).sum())
            shop_money.extend(money[alive & (phase == 3)].tolist())
            batch = env.step(acts)
            newly = (~fin) & (batch.terminated | batch.truncated)
            for e in np.flatnonzero(newly):
                (win_money if bool(batch.ep_won[e]) else death_money).append(int(money[e]))
            fin |= newly

    print("每个底注开始时的钱（均值 / 中位）:")
    for a in sorted(money_by_ante):
        v = money_by_ante[a]
        print(f"  ante {a}: 均值 ${np.mean(v):5.1f}  中位 ${np.median(v):4.0f}  n={len(v)}")
    print(f"存活步里: 钱>=10 占 {100 * n_ge10 / max(1, n_alive):.1f}%   钱>=25（吃满利息上限）占 {100 * n_ge25 / max(1, n_alive):.1f}%")
    if shop_money:
        print(f"商店阶段手上的钱: 均值 ${np.mean(shop_money):.1f}  中位 ${np.median(shop_money):.0f}（n={len(shop_money)}）")
    if death_money:
        print(f"死亡时手上的钱: 均值 ${np.mean(death_money):.1f}  中位 ${np.median(death_money):.0f}")
    if win_money:
        print(f"通关时手上的钱: 均值 ${np.mean(win_money):.1f}  中位 ${np.median(win_money):.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
