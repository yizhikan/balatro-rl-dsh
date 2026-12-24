"""[诊断] 商店里「小丑牌被买的意愿」按 key 统计 —— 判断成长型小丑是「一开始就估值低」
还是「估值不低、只是没喂起来」。

对每个商店阶段的每个在售小丑槽位，记录：
  * 策略给它买动作的**概率**（合法动作上 softmax 后取该槽的概率）
  * 该买动作的 **future_corr（12 步后价值读数）**
按 key 聚合，再按「成长型 / 非成长型」分组比较（成长型名单来自 `logs/growth_jokers.json`）。

用法:
    python src\\joker_pick_probe.py --ckpt runs/v2/b_red/stage6/best.pt --seeds 200 --stake 8
"""

from __future__ import annotations

import collections
import json
import re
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

CENTER_SRC = ROOT / "external" / "jackdaw-v0.3.2" / "crates" / "jackdaw-data" / "src" / "generated.rs"
ACT_BUY_SHOP_START = 1283
ACT_BUY_AND_USE_START = 1289
ACT_REDEEM_VOUCHER_START = 1295
ACT_OPEN_BOOSTER_START = 1299
ACT_SELL_JOKER_START = 1309
TOK_JOKER_START = 16
TOK_CONSUMABLE_START = 28
TOK_SHOP_CARD_START = 34
TOK_VOUCHER_START = 40
TOK_BOOSTER_START = 44


def _parse_centers() -> dict[int, str]:
    s = CENTER_SRC.read_text(encoding="utf-8")
    seg = s[s.find("pub static CENTERS"):]
    out: dict[int, str] = {}
    idx = 0
    for m in re.finditer(r"Center \{(.*?)\n    \}", seg, re.S):
        key = re.search(r'key: "([^"]+)"', m.group(1))
        if key:
            out[idx] = key.group(1)
        idx += 1
    return out


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=ROOT / "runs" / "v2" / "b_red" / "stage6" / "best.pt")
    ap.add_argument("--tag", default="v2")
    ap.add_argument("--seeds", type=int, default=200)
    ap.add_argument("--stake", type=int, default=8)
    ap.add_argument("--back", default="b_red")
    ap.add_argument("--batch-envs", type=int, default=48)
    ap.add_argument("--num-threads", type=int, default=6)
    args = ap.parse_args()

    centers = _parse_centers()
    growth = set(json.loads((ROOT / "logs" / "growth_jokers.json").read_text(encoding="utf-8")))
    growth.add("j_dna")  # DNA 往牌堆复制牌，没有 ability 计数器，但也是成长型
    print(f"growth jokers: {len(growth)}", flush=True)

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = BalatroEntityNet(ModelConfig(**ck["model_config"]))
    load_state_dict_compat(model, {k.removeprefix("_orig_mod."): v for k, v in ck["model"].items()})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    seeds = list(SPLIT_MAP["FINAL-3000"])[: args.seeds]
    # per key: [出现次数, 买概率之和, 买过的次数, future_corr 之和]
    stats: dict[str, list[float]] = collections.defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])
    by_ante: dict[int, dict[str, list[float]]] = collections.defaultdict(dict)
    shop_steps = 0

    for off in range(0, len(seeds), args.batch_envs):
        chunk = seeds[off : off + args.batch_envs]
        k = len(chunk)
        env = FastBalatroVecEnv(
            num_envs=k, back_keys=[args.back], stakes=[args.stake],
            num_threads=args.num_threads, auto_reset=False,
        )
        batch = env.reset(seeds=chunk)
        fin = np.zeros(k, dtype=np.bool_)
        while not bool(fin.all()):
            act = np.flatnonzero(~fin)
            with torch.inference_mode():
                out = model(
                    torch.from_numpy(batch.global_feats[act]).to(device),
                    torch.from_numpy(batch.tok_valid[act]).to(device),
                    torch.from_numpy(batch.tok_kind[act]).to(device),
                    torch.from_numpy(batch.tok_center[act]).to(device),
                    torch.from_numpy(batch.tok_slot[act]).to(device),
                    torch.from_numpy(batch.tok_feats[act]).to(device),
                    torch.from_numpy(batch.play_previews[act]).to(device),
                    torch.from_numpy(batch.action_mask[act]).to(device),
                    None,
                )
            logits = out[0]
            future = out[6]
            probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
            acts = np.zeros(k, dtype=np.int64)
            acts[act] = logits.argmax(dim=-1).cpu().numpy()
            probs_full = np.zeros((k, probs.shape[-1]), dtype=np.float32)
            probs_full[act] = probs
            fut_full = np.zeros((k, future.shape[-1]), dtype=np.float32)
            fut_full[act] = future.cpu().numpy()

            g = batch.global_feats
            phase = np.argmax(g[:, :7], axis=1)
            ante = np.rint(g[:, 8] * 8.0).astype(int)

            for e in np.flatnonzero(phase == 3):  # Shop
                shop_steps += 1
                for slot in range(6):
                    t = TOK_SHOP_CARD_START + slot
                    if not batch.tok_valid[e, t]:
                        continue
                    cid = int(batch.tok_center[e, t]) - 1
                    key = centers.get(cid, f"center{cid}")
                    a_buy = ACT_BUY_SHOP_START + slot
                    a_use = ACT_BUY_AND_USE_START + slot
                    if not batch.action_mask[e, a_buy] and not batch.action_mask[e, a_use]:
                        continue
                    p = float(probs_full[e, a_buy] + probs_full[e, a_use])
                    picked = int(1 if acts[e] in (a_buy, a_use) else 0)
                    fv = float(max(fut_full[e, a_buy], fut_full[e, a_use]))
                    s = stats[key]
                    s[0] += 1
                    s[1] += p
                    s[2] += picked
                    s[3] += fv
                    an = by_ante[int(ante[e])]
                    s2 = an.setdefault(key, [0.0, 0.0, 0.0, 0.0])
                    s2[0] += 1
                    s2[1] += p
                    s2[2] += picked
                    s2[3] += fv

            batch = env.step(acts)
            fin |= (~fin) & (batch.terminated | batch.truncated)

    rows = []
    for key, (n, psum, picked, fsum) in stats.items():
        if n < 5:
            continue
        rows.append(dict(key=key, n=int(n), buy_prob=psum / n, buy_rate=picked / n,
                         fut=float(fsum / n), growth=key in growth))
    rows.sort(key=lambda r: -r["buy_prob"])
    out_path = ROOT / "logs" / f"joker_pick_probe_{args.tag}.json"
    out_path.write_text(json.dumps(dict(shop_steps=shop_steps, rows=rows,
                                        by_ante={str(a): {k2: [round(x, 3) for x in v2] for k2, v2 in v.items()}
                                                 for a, v in by_ante.items()}),
                                   ensure_ascii=False, indent=2), encoding="utf-8")

    def _grp(flag: bool) -> tuple[float, float, float, int]:
        sel = [r for r in rows if r["growth"] == flag]
        if not sel:
            return 0.0, 0.0, 0.0, 0
        w = sum(r["n"] for r in sel)
        return (sum(r["buy_prob"] * r["n"] for r in sel) / w,
                sum(r["buy_rate"] * r["n"] for r in sel) / w,
                sum(r["fut"] * r["n"] for r in sel) / w,
                len(sel))

    gp, gr, gf, gn = _grp(True)
    np_, nr, nf, nn = _grp(False)
    print(f"\n=== {args.tag}: 商店步数 {shop_steps:,}，出现≥5 次的小丑 {len(rows)} 种 ===")
    print(f"成长型   ({gn:3d} 种): 买概率 {100 * gp:.2f}%  实际买率 {100 * gr:.2f}%  12 步价值读数 {gf:+.3f}")
    print(f"非成长型 ({nn:3d} 种): 买概率 {100 * np_:.2f}%  实际买率 {100 * nr:.2f}%  12 步价值读数 {nf:+.3f}")
    print("\n买概率最高 15 个:")
    for r in rows[:15]:
        print(f"  {r['key']:22s} n={r['n']:5d} 买概率={100 * r['buy_prob']:5.2f}%  "
              f"买率={100 * r['buy_rate']:5.2f}%  fut={r['fut']:+.3f}{'  [成长]' if r['growth'] else ''}")
    print("\n成长型小丑逐个:")
    for r in sorted([r for r in rows if r["growth"]], key=lambda r: -r["buy_prob"]):
        print(f"  {r['key']:22s} n={r['n']:5d} 买概率={100 * r['buy_prob']:5.2f}%  "
              f"买率={100 * r['buy_rate']:5.2f}%  fut={r['fut']:+.3f}")
    print(f"\n写入 {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
