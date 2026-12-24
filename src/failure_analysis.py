"""[诊断] 失败局的行为特征：钱花没花、消耗牌/星球牌用没用、小丑买卖、钢铁牌触发……

对每局记录（金注，贪心）：
  - 结局 / 底注 / 清掉的盲注数
  - 钱的轨迹：结束时、最高、累计「花掉」（money 下降之和）
  - 动作计数：买小丑、买卖小丑（sell joker）、用消耗牌（并按 星球/塔罗/幻灵 分类）、
    买优惠券、开卡包、挑卡、重掷商店、跳盲注、重掷 Boss
  - 小丑数（结束时最高）、消耗牌数
  - 钢铁牌（steel）持在手上（每步是否有 steel 在 hand）、「出牌时 steel 留在手上」的次数
（获胜局 vs 失败局 对比）

用法：
  python src/failure_analysis.py --ckpt runs/v2/b_red/stage6/best.pt --seeds 600 --stake 8
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import defaultdict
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

from prnt.env import FastBalatroVecEnv, MAX_TOKENS  # noqa: E402
from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat  # noqa: E402
from prnt.seeds import SPLIT_MAP  # noqa: E402

CENTER_SRC = ROOT / "external" / "jackdaw-v0.3.2" / "crates" / "jackdaw-data" / "src" / "generated.rs"

# 动作段（照 crates/balatro-fast/src/constants.rs）
A_SELECT_BLIND, A_SKIP_BLIND, A_REROLL_BOSS, A_CASHOUT, A_REROLL_SHOP = 1274, 1275, 1276, 1277, 1278
A_NEXT_ROUND, A_SKIP_PACK = 1279, 1280
A_BUY_SHOP, A_BUY_USE, A_VOUCHER, A_OPEN_BOOSTER, A_PICK_PACK = 1283, 1289, 1295, 1299, 1303
A_SELL_JOKER, A_SELL_CONS, A_USE_CONS = 1309, 1321, 1327
N_BUY_SHOP, N_BUY_USE, N_VOUCHER, N_OPEN_BOOSTER, N_PICK_PACK = 6, 6, 4, 4, 6
N_SELL_JOKER, N_SELL_CONS, N_USE_CONS = 12, 6, 6
TOK_CONSUMABLE_START = 28  # CONSUMABLE_SLICE
TOK_SHOP_START = 34
TOK_HAND_START = 0
HAND_WINDOW = 10


def _parse_centers() -> dict[int, tuple[str, str]]:
    s = CENTER_SRC.read_text(encoding="utf-8")
    i = s.find("pub static CENTERS")
    seg = s[i:]
    out: dict[int, tuple[str, str]] = {}
    idx = 0
    for m in re.finditer(r"Center \{(.*?)\n    \}", seg, re.S):
        body = m.group(1)
        key = re.search(r'key: "([^"]+)"', body)
        st = re.search(r"set: CenterSet::(\w+)", body)
        if key and st:
            out[idx] = (key.group(1), st.group(1))
            idx += 1
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--split", default="FINAL-3000")
    ap.add_argument("--seeds", type=int, default=600)
    ap.add_argument("--back", default="b_red")
    ap.add_argument("--stake", type=int, default=8)
    ap.add_argument("--batch-envs", type=int, default=64)
    ap.add_argument("--num-threads", type=int, default=8)
    ap.add_argument("--ema", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    centers = _parse_centers()
    steel_id = next((cid for cid, (k, _) in centers.items() if k == "m_steel"), None)
    print(f"centers={len(centers)}  steel_id={steel_id}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = BalatroEntityNet(ModelConfig(**ck["model_config"]))
    state = ck["ema"] if (args.ema and "ema" in ck) else ck["model"]
    load_state_dict_compat(model, {k.removeprefix("_orig_mod."): v for k, v in state.items()})
    model.to(device).eval()

    seeds = list(SPLIT_MAP[args.split])[: args.seeds]
    rows: list[dict] = []

    for off in range(0, len(seeds), args.batch_envs):
        chunk = seeds[off : off + args.batch_envs]
        k = len(chunk)
        env = FastBalatroVecEnv(
            num_envs=k, back_keys=[args.back], stakes=[args.stake],
            num_threads=min(args.num_threads, k), auto_reset=False,
        )
        batch = env.reset(seeds=chunk)
        fin = np.zeros(k, dtype=np.bool_)
        st = [defaultdict(float) for _ in range(k)]
        last_money = np.zeros(k, dtype=np.float64)
        first_money = np.zeros(k, dtype=np.float64)
        played_rounds = np.zeros(k, dtype=np.float64)

        while not bool(fin.all()):
            act_idx = np.flatnonzero(~fin)
            money = np.rint(batch.global_feats[:, 28] * 25.0).astype(np.float64)
            first_money = np.where(first_money == 0.0, money, first_money)
            st_money = money
            with torch.inference_mode():
                logits = model(
                    torch.from_numpy(batch.global_feats[act_idx]).to(device),
                    torch.from_numpy(batch.tok_valid[act_idx]).to(device),
                    torch.from_numpy(batch.tok_kind[act_idx]).to(device),
                    torch.from_numpy(batch.tok_center[act_idx]).to(device),
                    torch.from_numpy(batch.tok_slot[act_idx]).to(device),
                    torch.from_numpy(batch.tok_feats[act_idx]).to(device),
                    torch.from_numpy(batch.play_previews[act_idx]).to(device),
                    torch.from_numpy(batch.action_mask[act_idx]).to(device),
                    None,
                )[0]
            acts = np.zeros(k, dtype=np.int64)
            acts[act_idx] = logits.argmax(dim=-1).cpu().numpy()

            # 统计动作（用动作前的 obs 查槽位上的卡牌 center）
            cons_center = batch.tok_center[:, TOK_CONSUMABLE_START:TOK_CONSUMABLE_START + N_USE_CONS]
            shop_center = batch.tok_center[:, TOK_SHOP_START:TOK_SHOP_START + N_BUY_SHOP]
            hand_steel = (
                (batch.tok_kind[:, :HAND_WINDOW] == 1)
                & (batch.tok_center[:, :HAND_WINDOW] == (steel_id + 1))
            )
            for i in act_idx:
                i = int(i)
                a = int(acts[i])
                s = st[i]
                s["actions"] += 1
                s["money_max"] = max(s["money_max"], float(money[i]))
                if a < 637:
                    s["play"] += 1
                elif a < 1274:
                    s["discard"] += 1
                elif a == A_SKIP_BLIND:
                    s["skip_blind"] += 1
                elif a == A_REROLL_BOSS:
                    s["reroll_boss"] += 1
                elif a == A_REROLL_SHOP:
                    s["reroll_shop"] += 1
                elif a == A_SKIP_PACK:
                    s["skip_pack"] += 1
                elif A_BUY_SHOP <= a < A_BUY_SHOP + N_BUY_SHOP:
                    slot = a - A_BUY_SHOP
                    s["buy_shop"] += 1
                    cid = int(shop_center[i, slot]) - 1
                    if cid in centers:
                        if centers[cid][1] == "Joker":
                            s["buy_joker"] += 1
                        elif centers[cid][1] in ("Planet", "Tarot", "Spectral"):
                            s["buy_consumable"] += 1
                elif A_VOUCHER <= a < A_VOUCHER + N_VOUCHER:
                    s["buy_voucher"] += 1
                elif A_BUY_USE <= a < A_BUY_USE + N_BUY_USE:
                    s["buy_use"] += 1
                    slot = a - A_BUY_USE
                    cid = int(shop_center[i, slot]) - 1
                    if cid in centers and centers[cid][1] in ("Planet", "Tarot", "Spectral"):
                        s["buy_use_consumable"] += 1
                elif A_OPEN_BOOSTER <= a < A_OPEN_BOOSTER + N_OPEN_BOOSTER:
                    s["open_booster"] += 1
                elif A_PICK_PACK <= a < A_PICK_PACK + N_PICK_PACK:
                    s["pick_pack"] += 1
                elif A_SELL_JOKER <= a < A_SELL_JOKER + N_SELL_JOKER:
                    s["sell_joker"] += 1
                elif A_SELL_CONS <= a < A_SELL_CONS + N_SELL_CONS:
                    s["sell_consumable"] += 1
                elif A_USE_CONS <= a < A_USE_CONS + N_USE_CONS:
                    slot = a - A_USE_CONS
                    cid = int(cons_center[i, slot]) - 1
                    if cid in centers:
                        st_name = centers[cid][1]
                        s[f"use_{st_name}"] += 1
                    s["use_consumable"] += 1
                if bool(hand_steel[i].any()):
                    s["steel_hand_steps"] += 1

            batch = env.step(acts)
            new_money = np.rint(batch.global_feats[:, 28] * 25.0).astype(np.float64)
            spent = np.maximum(0.0, st_money - new_money)
            for i in act_idx:
                i = int(i)
                st[i]["spent"] += float(spent[i])
                st[i]["money_at_end"] = float(new_money[i])
            last_money = new_money
            played_rounds = np.maximum(played_rounds, batch.ep_rounds)

            newly = (~fin) & (batch.terminated | batch.truncated)
            if bool(newly.any()):
                for i in np.flatnonzero(newly):
                    i = int(i)
                    rows.append({
                        "won": bool(batch.ep_won[i]),
                        "ante": float(batch.ep_ante[i]),
                        "rounds": float(batch.ep_rounds[i]),
                        **{k2: float(v2) for k2, v2 in st[i].items()},
                    })
                fin |= newly

    wins = [r for r in rows if r["won"]]
    losses = [r for r in rows if not r["won"]]
    keys = sorted({k for r in rows for k in r if k not in ("won",)})
    print(f"\nn={len(rows)}  通关 {len(wins)} ({100*len(wins)/len(rows):.1f}%)  失败 {len(losses)}")

    def agg(rs: list[dict], key: str) -> float:
        vals = [r.get(key, 0.0) for r in rs]
        return float(np.mean(vals)) if vals else 0.0

    print(f"\n{'指标':<22}{'失败局':>10}{'通关局':>10}   说明")
    notes = {
        "ante": "死在哪一底注 / 通关局=8-9",
        "rounds": "清掉的盲注数",
        "actions": "总决策步数",
        "play": "出牌次数",
        "discard": "弃牌次数",
        "skip_blind": "跳盲注次数",
        "reroll_shop": "重掷商店次数",
        "reroll_boss": "重掷 Boss 次数",
        "skip_pack": "跳过卡包次数",
        "buy_shop": "买东西次数（含小丑/消耗品）",
        "buy_joker": "买小丑次数",
        "buy_consumable": "买消耗品次数",
        "buy_voucher": "买优惠券次数",
        "open_booster": "开卡包次数",
        "pick_pack": "从卡包里挑卡次数",
        "sell_joker": "卖小丑次数（换更好的）",
        "sell_consumable": "卖消耗品次数",
        "use_consumable": "使用消耗品次数",
        "use_Planet": "用星球牌次数（升级手牌）",
        "use_Tarot": "用塔罗牌次数",
        "use_Spectral": "用幻灵牌次数",
        "money_max": "手上钱的最高值",
        "money_at_end": "结束时手上的钱",
        "spent": "累计花掉的钱",
        "steel_hand_steps": "手里有钢铁牌的步数",
    }
    for key in keys:
        print(f"{key:<22}{agg(losses, key):>10.2f}{agg(wins, key):>10.2f}   {notes.get(key, '')}")

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({
            "n": len(rows), "wins": len(wins),
            "agg_loss": {k: agg(losses, k) for k in keys},
            "agg_win": {k: agg(wins, k) for k in keys},
        }, indent=2), encoding="utf-8")
        print(f"\n写入 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
