"""[诊断] 模型会不会「调顺序」：小丑左右换位 / 手牌左右换位 / 排序 这些动作到底用不用？

动作位（constants.rs）：
  1281/1282  SortHand(rank/suit)
  1333..1344  SwapJokersRight(i)   i=0..10   （相邻两个小丑换位）
  1344..1359  SwapHandRight(i)     i=0..14   （相邻两张手牌换位）
小丑顺序对得分/产出很关键：Hanging Chad（最先打出的牌再触发 2 次）、
Blueprint/Brainstorm（复制右边那张小丑）、Certificate（每回合造塔罗）、
Hallucination（开包造塔罗）……

    python src/_probe_swap_order.py --ckpt logs/ckpt_v3_s5_latest.pt --seeds 100
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from collections import Counter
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

A_PLAY, A_DISCARD = 0, 637
A_META = 1274
NAMES = {
    1274: "SelectBlind", 1275: "SkipBlind", 1276: "RerollBoss", 1277: "CashOut",
    1278: "RerollShop", 1279: "NextRound", 1280: "SkipPack",
    1281: "SortHand(rank)", 1282: "SortHand(suit)",
}


def cat(a: int) -> str:
    if a < A_DISCARD:
        return "PlayHand"
    if a < A_META:
        return "Discard"
    if a < 1283:
        return NAMES.get(a, f"meta{a}")
    if a < 1289:
        return "BuyShop"
    if a < 1295:
        return "BuyAndUse"
    if a < 1299:
        return "RedeemVoucher"
    if a < 1303:
        return "OpenBooster"
    if a < 1309:
        return "PickPack"
    if a < 1321:
        return "SellJoker"
    if a < 1327:
        return "SellConsumable"
    if a < 1333:
        return "UseConsumable"
    if a < 1344:
        return "SwapJokerRight"
    if a < 1359:
        return "SwapHandRight"
    if a < 1375:
        return "TargetCard"
    return "Confirm/Cancel"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--stake", type=int, default=8)
    ap.add_argument("--batch-envs", type=int, default=48)
    ap.add_argument("--num-threads", type=int, default=12)
    ap.add_argument("--split", default="FINAL-3000")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = BalatroEntityNet(ModelConfig(**ck["model_config"]))
    load_state_dict_compat(model, {k.removeprefix("_orig_mod."): v for k, v in ck["model"].items()})
    model.to(device).eval()

    seeds = list(SPLIT_MAP[args.split])[: args.seeds]
    cnt: Counter[str] = Counter()
    swap_budget_mask = 0
    for off in range(0, len(seeds), args.batch_envs):
        chunk = seeds[off : off + args.batch_envs]
        k = len(chunk)
        env = FastBalatroVecEnv(num_envs=k, back_keys=["b_red"], stakes=[args.stake],
                                num_threads=min(args.num_threads, k), auto_reset=False)
        batch = env.reset(seeds=chunk)
        fin = np.zeros(k, dtype=np.bool_)
        while not bool(fin.all()):
            act_idx = np.flatnonzero(~fin)
            swap_budget_mask += int(batch.action_mask[act_idx, 1333:1359].sum())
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
            for a in acts[~fin]:
                cnt[cat(int(a))] += 1
            batch = env.step(acts)
            fin |= batch.terminated | batch.truncated

    total = sum(cnt.values())
    print(f"ckpt={args.ckpt.name} stake={args.stake} seeds={args.seeds} 决策步数={total:,}")
    print(f"全程可用的换位动作位总数（mask 计数）={swap_budget_mask:,}")
    print(f"{'动作族':<18}{'次数':>10}{'占比':>9}")
    for name, n in cnt.most_common():
        print(f"{name:<18}{n:>10,}{100 * n / total:7.2f}%")
    swaps = cnt["SwapJokerRight"] + cnt["SwapHandRight"]
    print(f"\n换位动作合计: joker={cnt['SwapJokerRight']}  hand={cnt['SwapHandRight']}  "
          f"排序={cnt['SortHand(rank)'] + cnt['SortHand(suit)']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
