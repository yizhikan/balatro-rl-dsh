"""对比 torch 策略和 ONNX 策略在**真观测**上的输出（top-k 动作 + 概率是否一致）。

给「不带 torch 的小打包」把关：ONNX 版必须给出同一套建议。

用法：python scripts/verify_onnx_parity.py --checkpoint models/v4_stages/stageD_best_ema.pt --states 60
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "external" / "PRNT" / "src"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="models/v4_stages/stageD_best_ema.pt")
    ap.add_argument("--states", type=int, default=60)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    import torch

    from copilot import onnx_policy
    from prnt.env import FastBalatroVecEnv
    from prnt.live_steam import load_policy, select_action

    ckpt = _ROOT / args.checkpoint
    onnx_path = onnx_policy.resolve(ckpt)
    if onnx_path is None:
        print(f"[x] 找不到 {ckpt} 对应的 ONNX（先跑 scripts/export_onnx_policy.py）")
        return 2
    print("ONNX:", onnx_path)

    model, _meta = load_policy(ckpt, device="cpu", use_ema=True)
    assert model is not None
    model.eval()
    pol = onnx_policy.OnnxPolicy(onnx_path)
    dev = torch.device("cpu")

    env = FastBalatroVecEnv(
        num_envs=1, back_keys=["b_red"], stakes=[8], num_threads=1, auto_reset=True
    )
    rng = np.random.default_rng(args.seed)

    def obs_of(batch) -> dict[str, np.ndarray]:
        return {
            "global_feats": batch.global_feats[0],
            "tok_valid": batch.tok_valid[0],
            "tok_kind": batch.tok_kind[0],
            "tok_center": batch.tok_center[0],
            "tok_slot": batch.tok_slot[0],
            "tok_feats": batch.tok_feats[0],
            "play_previews": batch.play_previews[0],
            "action_mask": batch.action_mask[0],
        }

    b = env.reset()
    n = 0
    same_top = 0
    same_top3 = 0
    same_set = 0
    worst_logit = 0.0
    worst_prob = 0.0
    while n < args.states:
        obs = obs_of(b)
        mask = np.asarray(obs["action_mask"]).astype(bool)
        if not mask.any():
            b = env.reset()
            continue
        a_t, top_t = select_action(model, obs, mask, device=dev, greedy=True, top_k=3)
        a_o, top_o = select_action_onnx_wrap(pol, obs, mask)
        logit_t = _torch_logits(model, obs, mask, torch)
        logit_o = pol.logits(obs, mask)
        worst_logit = max(worst_logit, float(np.max(np.abs(logit_t - logit_o))))
        worst_prob = max(
            worst_prob,
            float(max(abs(p1 - p2) for (_, p1), (_, p2) in zip(top_t, top_o))),
        )
        same_top += int(a_t == a_o)
        same_top3 += int([i for i, _ in top_t] == [i for i, _ in top_o])
        same_set += int(set(i for i, _ in top_t) == set(i for i, _ in top_o))
        n += 1
        # 随机往下走（覆盖不同阶段）
        legal = np.flatnonzero(mask)
        b = env.step(np.array([int(rng.choice(legal))], dtype=np.int64))

    print(f"对比 {n} 个真实局面：")
    print(f"  argmax 一致: {same_top}/{n}")
    print(f"  top-3 顺序一致: {same_top3}/{n}（集合一致 {same_set}/{n}）")
    print(f"  最大 |Δlogit| = {worst_logit:.2e}，top-3 概率最大差 = {worst_prob:.2e}")
    ok = same_top == n and worst_logit < 1e-4
    print("[OK] ONNX 与 torch 一致" if ok else "[警告] 有偏差，别急着换 ONNX")
    return 0 if ok else 1


def select_action_onnx_wrap(pol, obs, mask):
    from copilot import onnx_policy

    return onnx_policy.select_action_onnx(pol, obs, mask, greedy=True, top_k=3)


def _torch_logits(model, obs, mask, torch):
    with torch.inference_mode():
        g = torch.from_numpy(obs["global_feats"][None])
        tv = torch.from_numpy(obs["tok_valid"][None])
        tk = torch.from_numpy(obs["tok_kind"][None])
        tc = torch.from_numpy(obs["tok_center"][None])
        ts = torch.from_numpy(obs["tok_slot"][None])
        tf = torch.from_numpy(obs["tok_feats"][None])
        pr = torch.from_numpy(obs["play_previews"][None])
        mk = torch.from_numpy(np.asarray(mask).reshape(1, -1))
        out = model(g, tv, tk, tc, ts, tf, pr, mk)[0]
        return out[0].numpy()


if __name__ == "__main__":
    raise SystemExit(main())
