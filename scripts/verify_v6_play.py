"""v6 整局 smoke：用「ONNX 主干 + ONNX 宏观头」贪心打几局，**每一步**都和
「PyTorch 主干 + 训练器那份宏观头」对拍，确认助手那条路打出来的是一模一样的棋。

这**不是**在量胜率（真要量得跑 200 局，口径见 README）——几局只为验：
  1. 宏观头在真对局里真的被用上（宏观决策行的步数 / 候选集 / 覆盖了多少步）；
  2. 助手侧 `copilot/macro.py`（numpy+ORT）和训练侧 `scratch_v6/macro_hook.py`（torch）
     在**整局**上逐位一致（不只是随机走到的孤立局面）；
  3. 跑完不崩、局数/底注/回合数正常。

用法：python scripts/verify_v6_play.py --checkpoint models/v6/best_v6_ema.pt --games 3
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "external" / "PRNT" / "src"))

_MACRO_CFG = {
    "d_model": 192,
    "n_heads": 6,
    "n_state_layers": 4,
    "n_action_layers": 2,
    "dim_ff": 512,
    "dropout": 0.10,
    "action_dropout": 0.08,
    "num_sim_features": 8,
    "max_candidates": 32,
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="models/v6/best_v6_ema.pt")
    ap.add_argument("--games", type=int, default=3)
    ap.add_argument("--split", default="DEV-500")
    ap.add_argument("--back", default="b_red")
    ap.add_argument("--stake", type=int, default=8)
    ap.add_argument("--max-free-moves", type=int, default=6)
    args = ap.parse_args()

    import torch

    from copilot import onnx_policy
    from prnt.env import FastBalatroVecEnv
    from prnt.live_steam import load_policy
    from prnt.seeds import SPLIT_MAP
    from scratch_v5.macro_model import V5MacroConfig, V5MacroNet
    from scratch_v6.macro_hook import apply_macro_logits

    ckpt = _ROOT / args.checkpoint
    onnx_path = onnx_policy.resolve(ckpt)
    if onnx_path is None:
        print(f"[x] 找不到 {ckpt} 的 ONNX")
        return 2
    model, _meta = load_policy(ckpt, device="cpu", use_ema=True)
    assert model is not None
    model.eval()
    pol = onnx_policy.OnnxPolicy(onnx_path)
    if pol.macro is None:
        print("[x] 这份 ONNX 旁边没有 macro_head.onnx（先跑 scripts/export_onnx_macro.py）")
        return 2

    ck = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    state = (ck.get("ema") or ck.get("model") or {}) if isinstance(ck, dict) else {}
    sd = {k[len("macro_head."):]: v for k, v in state.items() if k.startswith("macro_head.")}
    net = V5MacroNet(V5MacroConfig(**_MACRO_CFG))
    net.load_state_dict(sd)
    net.eval()

    seeds = list(SPLIT_MAP[args.split])[: max(1, args.games)]
    print(f"权重 {ckpt.name}（ONNX {onnx_path.name} + {pol.macro.path.name}）")
    print(f"种子 {args.split}[:{len(seeds)}] = {seeds}，{args.back} / stake {args.stake}")

    total_steps = 0
    total_macro = 0
    total_mismatch = 0
    total_tie = 0
    worst_macro_diff = 0.0
    worst_tie_gap = 0.0
    wins = 0
    for seed in seeds:
        env = FastBalatroVecEnv(
            num_envs=1,
            back_keys=[args.back],
            stakes=[args.stake],
            num_threads=1,
            max_free_moves=args.max_free_moves,
            auto_reset=False,
        )
        batch = env.reset(seeds=[seed])
        steps = 0
        macro_steps = 0
        mismatch = 0
        tie = 0
        done = False
        while not done and steps < 20000:
            obs = {
                "global_feats": batch.global_feats[0],
                "tok_valid": batch.tok_valid[0],
                "tok_kind": batch.tok_kind[0],
                "tok_center": batch.tok_center[0],
                "tok_slot": batch.tok_slot[0],
                "tok_feats": batch.tok_feats[0],
                "play_previews": batch.play_previews[0],
                "action_mask": batch.action_mask[0],
            }
            mask = np.asarray(obs["action_mask"]).astype(bool)
            # 助手那条路
            final_o = pol.final_logits(obs, mask)
            a_o = int(np.argmax(final_o))
            # 训练器那条路（参考）
            with torch.inference_mode():
                base_t = model(
                    torch.from_numpy(obs["global_feats"][None]),
                    torch.from_numpy(obs["tok_valid"][None]),
                    torch.from_numpy(obs["tok_kind"][None]),
                    torch.from_numpy(obs["tok_center"][None]),
                    torch.from_numpy(obs["tok_slot"][None]),
                    torch.from_numpy(obs["tok_feats"][None]),
                    torch.from_numpy(obs["play_previews"][None]),
                    torch.from_numpy(mask.reshape(1, -1)),
                )[0]
                final_t = apply_macro_logits(
                    base_t,
                    torch.from_numpy(obs["global_feats"][None]),
                    torch.from_numpy(obs["tok_valid"][None]),
                    torch.from_numpy(obs["tok_kind"][None]),
                    torch.from_numpy(obs["tok_center"][None]),
                    torch.from_numpy(obs["tok_slot"][None]),
                    torch.from_numpy(obs["tok_feats"][None]),
                    torch.from_numpy(obs["play_previews"][None]),
                    torch.from_numpy(mask.reshape(1, -1)),
                    net,
                    num_candidates=int(_MACRO_CFG["max_candidates"]),
                )[0].numpy()
            a_t = int(np.argmax(final_t))
            is_macro = pol.macro.is_macro_row(obs["global_feats"], base_t[0].numpy())
            if is_macro:
                macro_steps += 1
                live = final_t > -1e8
                if int(live.sum()) != int((final_o > -1e8).sum()) or not np.array_equal(
                    live, final_o > -1e8
                ):
                    print(f"  [x] seed {seed} 第 {steps} 步候选集不一致")
                    mismatch += 1
                else:
                    worst_macro_diff = max(
                        worst_macro_diff,
                        float(np.max(np.abs(final_t[live] - final_o[live]))),
                    )
            if a_o != a_t:
                # 两个候选 logit 差得和数值误差同量级（≈1e-4）时 argmax 会翻 —— 这是浮点近并列，
                # 不是逻辑不一致。把这类的「分差」记下来，分差大的才算真不一致。
                gap = float(final_t[a_t] - final_t[a_o])
                worst_tie_gap = max(worst_tie_gap, gap)
                if gap < 5e-4:
                    tie += 1
                else:
                    mismatch += 1
                    if mismatch <= 3:
                        print(
                            f"  [x] seed {seed} 第 {steps} 步动作不一致：onnx={a_o} "
                            f"torch={a_t}（分数差 {gap:.2e}）"
                        )
            steps += 1
            batch = env.step(np.array([a_o], dtype=np.int64))
            done = bool((batch.terminated | batch.truncated)[0])
        won = bool(batch.ep_won[0])
        wins += int(won)
        print(
            f"  seed {seed}: {'通关' if won else '失败'}  ante {float(batch.ep_ante[0]):.0f}  "
            f"rounds {float(batch.ep_rounds[0]):.0f}  步数 {steps}（宏观决策行 {macro_steps}）  "
            f"不一致 {mismatch} / 近并列 {tie}"
        )
        total_steps += steps
        total_macro += macro_steps
        total_mismatch += mismatch
        total_tie += tie

    print(
        f"\n合计：{len(seeds)} 局 / 通关 {wins} / 步数 {total_steps} / 宏观决策行 {total_macro} / "
        f"动作不一致 {total_mismatch} / 数值近并列 {total_tie}（最大分差 {worst_tie_gap:.2e}）/ "
        f"宏观行候选内最大 |Δlogit| {worst_macro_diff:.2e}"
    )
    ok = total_mismatch == 0 and total_macro > 0 and worst_macro_diff < 1e-3
    print(
        "[OK] 助手那条路（ONNX+宏观头）和训练器那条路逐步一致"
        if ok
        else "[警告] 有偏差"
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
