"""对比 torch 策略和 ONNX 策略在**真观测**上的输出（top-k 动作 + 概率是否一致）。

给「不带 torch 的小打包」把关：ONNX 版必须给出同一套建议。

v6 的权重还带一个宏观头（`macro_head.onnx`）：`--checkpoint` 指到带宏观头的那份时，
这个脚本比的是**整套策略**（主干 + 宏观头的候选重排）——ONNX 侧走 `copilot/macro.py`，
torch 侧走训练器那份 `scratch_v6/macro_hook.py`（需要本地有 `scratch_v6/`，不进仓库）。
两份实现必须给出同一个动作，不然助手和训练日志里的胜率就不是一回事。

用法：
  python scripts/verify_onnx_parity.py --checkpoint models/v4_stages/stageD_best_ema.pt --states 60
  python scripts/verify_onnx_parity.py --checkpoint models/v6/best_v6_ema.pt --states 60
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "external" / "PRNT" / "src"))

#: 宏观头的结构（v5 d192 那个；和 `scripts/export_onnx_macro.py` 同一份）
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


def build_torch_macro(ckpt: Path, torch):
    """从 v6 ckpt 的 `macro_head.*` 权重造出 `V5MacroNet`（训练器那份）。

    拿不到 `scratch_v5/`（不进仓库）或 ckpt 里没有宏观头权重 ⇒ 返回 None。
    """
    try:
        from scratch_v5.macro_model import V5MacroConfig, V5MacroNet
    except Exception as exc:  # noqa: BLE001
        print(f"[i] 没有 scratch_v5/（{type(exc).__name__}）⇒ 只比主干，宏观头跳过")
        return None
    ck = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    state = (ck.get("ema") or ck.get("model") or {}) if isinstance(ck, dict) else {}
    sd = {
        k.removeprefix("_orig_mod.").removeprefix("macro_head."): v
        for k, v in state.items()
        if k.startswith("macro_head.") or k.startswith("_orig_mod.macro_head.")
    }
    if not sd:
        return None
    net = V5MacroNet(V5MacroConfig(**_MACRO_CFG))
    missing, unexpected = net.load_state_dict(sd, strict=False)
    if missing or unexpected:
        print(f"[x] 宏观头权重对不上：missing={missing[:3]} unexpected={unexpected[:3]}")
        return None
    return net.eval()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="models/v4_stages/stageD_best_ema.pt")
    ap.add_argument("--states", type=int, default=60)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument(
        "--no-macro",
        action="store_true",
        help="就算旁边有宏观头也不用（只比主干那 1377 维 logits）",
    )
    args = ap.parse_args()

    import torch

    from copilot import macro as macro_mod
    from copilot import onnx_policy
    from prnt.env import FastBalatroVecEnv
    from prnt.live_steam import load_policy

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
    if args.no_macro:
        pol.macro = None

    # torch 侧的宏观头（训练器那份）。ONNX 侧由 pol.macro 自己管。
    macro_net = None
    macro_apply = None
    if pol.macro is not None and not args.no_macro:
        macro_net = build_torch_macro(ckpt, torch)
        if macro_net is None:
            print("[!] ONNX 侧挂了宏观头，但 torch 侧造不出来 ⇒ 只能比主干（结果不作数）")
            return 3
        from scratch_v6.macro_hook import apply_macro_logits

        macro_apply = apply_macro_logits
        print(f"宏观头：ONNX {pol.macro.path.name} ↔ torch V5MacroNet（d192）")
    else:
        print("宏观头：无（只比主干）")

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
    macro_rows = 0
    same_top = 0
    same_top3 = 0
    same_set = 0
    worst_logit = 0.0
    worst_prob = 0.0
    worst_macro_logit = 0.0
    while n < args.states:
        obs = obs_of(b)
        mask = np.asarray(obs["action_mask"]).astype(bool)
        if not mask.any():
            b = env.reset()
            continue
        base_t = _torch_logits(model, obs, mask, torch)
        final_t = base_t
        is_macro = False
        if pol.macro is not None:
            is_macro = pol.macro.is_macro_row(obs["global_feats"], base_t)
            if macro_apply is not None:
                final_t = _torch_macro_final(macro_apply, macro_net, obs, mask, base_t, torch)
        final_o = pol.final_logits(obs, mask)
        base_o = pol.logits(obs, mask)

        worst_logit = max(worst_logit, float(np.max(np.abs(base_t - base_o))))
        if is_macro:
            macro_rows += 1
            # 宏观行：非候选位置两边都是 -1e9，只比「不是 -1e9」的位置
            live = final_t > -1e8
            if bool(live.any()):
                worst_macro_logit = max(
                    worst_macro_logit, float(np.max(np.abs(final_t[live] - final_o[live])))
                )
                n_live = int(live.sum())
                n_live_o = int((final_o > -1e8).sum())
                if n_live != n_live_o:
                    print(f"  [x] #{n} 候选集不一样：torch {n_live} 个 / onnx {n_live_o} 个")
                    return 1

        a_t, top_t = onnx_policy.select_action_from_logits(final_t, mask, greedy=True, top_k=3)
        a_o, top_o = onnx_policy.select_action_from_logits(final_o, mask, greedy=True, top_k=3)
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

    print(f"对比 {n} 个真实局面（其中宏观决策行 {macro_rows} 个）：")
    print(f"  argmax 一致: {same_top}/{n}")
    print(f"  top-3 顺序一致: {same_top3}/{n}（集合一致 {same_set}/{n}）")
    print(f"  主干最大 |Δlogit| = {worst_logit:.2e}，top-3 概率最大差 = {worst_prob:.2e}")
    if pol.macro is not None:
        print(f"  宏观行候选内最大 |Δlogit| = {worst_macro_logit:.2e}")
    ok = same_top == n and worst_logit < 1e-4 and worst_macro_logit < 1e-4
    if pol.macro is not None and macro_rows == 0:
        print("[!] 一个宏观决策行都没走到：这次没验到宏观头，多给点 --states / 换个 --seed")
        ok = False
    print("[OK] ONNX 与 torch 一致" if ok else "[警告] 有偏差，别急着换 ONNX")
    return 0 if ok else 1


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


def _torch_macro_final(apply_macro_logits, macro_net, obs, mask, base_logits, torch):
    """训练器那条路：`apply_macro_logits(主干 logits, …, macro_head)` → 整行 logits。"""
    with torch.inference_mode():
        out = apply_macro_logits(
            torch.from_numpy(base_logits[None]),
            torch.from_numpy(obs["global_feats"][None]),
            torch.from_numpy(obs["tok_valid"][None]),
            torch.from_numpy(obs["tok_kind"][None]),
            torch.from_numpy(obs["tok_center"][None]),
            torch.from_numpy(obs["tok_slot"][None]),
            torch.from_numpy(obs["tok_feats"][None]),
            torch.from_numpy(obs["play_previews"][None]),
            torch.from_numpy(np.asarray(mask).reshape(1, -1)),
            macro_net,
            num_candidates=int(_MACRO_CFG["max_candidates"]),
        )
    return out[0].numpy()


if __name__ == "__main__":
    raise SystemExit(main())
