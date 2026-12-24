"""逐 Boss 死亡/通过报表（v3 评测项）：看当前模型到底被哪些 Boss 打死。

用法：
    python src/boss_report.py --ckpt runs/v2/b_red/stage6/latest.pt \
        --split FINAL-3000 --seeds 400 --stake 8 --out logs/boss_report.json

输出：
    - 总通关率
    - 死在哪一底注的分布
    - 每个 Boss 的「致死次数 / 遇到次数 / 致死率」
    - 最致命的 Top-10
"""

from __future__ import annotations

import argparse
import collections
import json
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

# 30 个盲注（0 = small, 1 = big, 2..29 = 28 个 Boss），照 jackdaw-data 的 BLINDS 顺序
BLIND_NAMES = {
    0: "Small Blind", 1: "Big Blind",
    2: "The Hook", 3: "The Ox", 4: "The House", 5: "The Wall", 6: "The Wheel",
    7: "The Arm", 8: "The Club", 9: "The Fish", 10: "The Psychic", 11: "The Goad",
    12: "The Water", 13: "The Window", 14: "The Manacle", 15: "The Eye", 16: "The Mouth",
    17: "The Plant", 18: "The Serpent", 19: "The Pillar", 20: "The Needle",
    21: "The Head", 22: "The Tooth", 23: "The Flint", 24: "The Mark",
    25: "Amber Acorn", 26: "Verdant Leaf", 27: "Violet Vessel", 28: "Crimson Heart",
    29: "Cerulean Bell",
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--split", default="FINAL-3000")
    ap.add_argument("--seeds", type=int, default=400)
    ap.add_argument("--back", default="b_red")
    ap.add_argument("--stake", type=int, default=8)
    ap.add_argument("--batch-envs", type=int, default=64)
    ap.add_argument("--num-threads", type=int, default=8)
    ap.add_argument("--ema", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = BalatroEntityNet(ModelConfig(**ck["model_config"]))
    state = ck["ema"] if (args.ema and "ema" in ck) else ck["model"]
    load_state_dict_compat(model, {k.removeprefix("_orig_mod."): v for k, v in state.items()})
    model.to(device).eval()

    seeds = list(SPLIT_MAP[args.split])[: args.seeds]
    wins = 0
    n = 0
    deaths_by_boss: collections.Counter[int] = collections.Counter()
    seen_by_boss: collections.Counter[int] = collections.Counter()
    deaths_by_ante: collections.Counter[int] = collections.Counter()
    deaths_non_boss = 0

    for off in range(0, len(seeds), args.batch_envs):
        chunk = seeds[off : off + args.batch_envs]
        k = len(chunk)
        env = FastBalatroVecEnv(
            num_envs=k, back_keys=[args.back], stakes=[args.stake],
            num_threads=min(args.num_threads, k), auto_reset=False,
        )
        batch = env.reset(seeds=chunk)
        fin = np.zeros(k, dtype=np.bool_)
        cur_boss = np.zeros(k, dtype=int)
        cur_isboss = np.zeros(k, dtype=np.bool_)
        cur_ante = np.ones(k, dtype=int)
        encountered: set[tuple[int, int]] = set()  # (env_local, boss_id) 本局遇到过的 Boss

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
            cur_boss = np.rint(g[:, 46] * 30.0).astype(int) - 1  # BLINDS.len() = 30
            cur_isboss = g[:, 13] > 0.5
            cur_ante = np.rint(g[:, 8] * 8.0).astype(int)
            for e in np.flatnonzero(~fin):
                if bool(cur_isboss[e]) and int(cur_boss[e]) >= 2:
                    encountered.add((int(e), int(cur_boss[e])))

            batch = env.step(acts)
            newly = (~fin) & (batch.terminated | batch.truncated)
            if bool(newly.any()):
                for e in np.flatnonzero(newly):
                    n += 1
                    if bool(batch.ep_won[e]):
                        wins += 1
                    elif bool(cur_isboss[e]):
                        deaths_by_boss[int(cur_boss[e])] += 1
                        deaths_by_ante[int(cur_ante[e])] += 1
                    else:
                        deaths_non_boss += 1
                fin |= newly

        for e, bid in encountered:
            seen_by_boss[bid] += 1

    print(f"评测: ckpt={args.ckpt} split={args.split} back={args.back} stake={args.stake} n={n}")
    print(f"通关率: {100 * wins / max(1, n):.1f}%  ({wins}/{n})")
    print(f"死亡: Boss 盲 {sum(deaths_by_boss.values())} ｜ 非 Boss 盲 {deaths_non_boss}")
    print("死在哪一底注: " + "  ".join(
        f"{a}:{c}" for a, c in sorted(deaths_by_ante.items())
    ))
    print("\n逐 Boss（致死次数 / 遇到局数 / 致死率）:")
    rows = []
    for bid in sorted(seen_by_boss, key=lambda b: -deaths_by_boss.get(b, 0)):
        d = deaths_by_boss.get(bid, 0)
        s = seen_by_boss[bid]
        rows.append({
            "boss_id": bid, "name": BLIND_NAMES.get(bid, str(bid)),
            "deaths": d, "seen": s, "death_rate": d / s if s else 0.0,
        })
    for r in rows:
        print(f"  {r['name']:15s} 死 {r['deaths']:3d} / 遇 {r['seen']:3d}   {100 * r['death_rate']:5.1f}%")

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({
            "ckpt": str(args.ckpt), "split": args.split, "back": args.back,
            "stake": args.stake, "n": n, "wins": wins,
            "win_rate": wins / max(1, n),
            "deaths_by_ante": {str(k): v for k, v in sorted(deaths_by_ante.items())},
            "deaths_non_boss": deaths_non_boss,
            "bosses": rows,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n写入 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
