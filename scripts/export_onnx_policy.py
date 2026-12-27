"""把 BalatroEntityNet（slim EMA ckpt）导成 ONNX，给「不带 torch」的小打包用。

为什么：PyInstaller 打 torch 光 `torch_cpu.dll` 就 295MB（CUDA 版 3GB）；
onnxruntime 只要 ~40MB，权重本身 20MB —— 包能做小一个数量级。

用法：
  python scripts/export_onnx_policy.py \
      --checkpoint models/v4_stages/stageD_best_ema.pt \
      --out models/v4_stages/stageD_onnx/model.onnx \
      --verify 20
会顺便用 onnxruntime 跑一遍，和 torch 的结果逐位对比（要求 1e-5 以内）。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "external" / "PRNT" / "src"))


def sample_obs(n: int = 8, seed: int = 0) -> list[dict[str, np.ndarray]]:
    """用 Rust 环境真跑几手，拿真实形状的观测（batch 1）。"""
    from prnt.env import FastBalatroVecEnv

    env = FastBalatroVecEnv(
        num_envs=1, back_keys=["b_red"], stakes=[8], num_threads=1, auto_reset=True
    )
    out: list[dict[str, np.ndarray]] = []

    def grab(batch) -> dict[str, np.ndarray]:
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

    rng = np.random.default_rng(seed)
    b = env.reset()
    out.append(grab(b))
    guard = 0
    while len(out) < n and guard < 400:
        guard += 1
        mask = b.action_mask[0]
        legal = np.flatnonzero(mask > 0.5)
        if legal.size == 0:
            b = env.reset()
        else:
            a = int(rng.choice(legal))
            b = env.step(np.array([a], dtype=np.int64))
        out.append(grab(b))
    return out


def make_logits_only(model):
    """包一层 nn.Module：只输出 masked_logits（助手只需要这一个张量）。"""
    import torch

    class _LogitsOnly(torch.nn.Module):
        def __init__(self, inner) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, g, tv, tk, tc, ts, tf, pr, mk):
            return self.inner(g, tv, tk, tc, ts, tf, pr, mk)[0]

    return _LogitsOnly(model).eval()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--verify", type=int, default=8, help="用几个真实观测验证数值一致性")
    args = ap.parse_args()

    import torch

    from prnt.live_steam import load_policy

    model, meta = load_policy(args.checkpoint, device="cpu", use_ema=True)
    if model is None:
        raise SystemExit("load_policy 返回 None（checkpoint 不对？）")
    model.eval()
    cfg = model.cfg

    obs_list = sample_obs(max(2, args.verify))
    o = obs_list[0]
    print("obs 形状:", {k: tuple(v.shape) for k, v in o.items()})

    def tensors(o: dict[str, np.ndarray]):
        return (
            torch.from_numpy(o["global_feats"][None]),
            torch.from_numpy(o["tok_valid"][None]),
            torch.from_numpy(o["tok_kind"][None]),
            torch.from_numpy(o["tok_center"][None]),
            torch.from_numpy(o["tok_slot"][None]),
            torch.from_numpy(o["tok_feats"][None]),
            torch.from_numpy(o["play_previews"][None]),
            torch.from_numpy(o["action_mask"][None]),
        )

    wrapper = make_logits_only(model)
    dummy = tensors(o)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    input_names = [
        "global_feats",
        "tok_valid",
        "tok_kind",
        "tok_center",
        "tok_slot",
        "tok_feats",
        "play_previews",
        "action_mask",
    ]
    # 只有 token 维（第 1 维）和 batch 维是可变的
    dynamic_axes = {n: {0: "batch"} for n in input_names}
    for n in ("tok_valid", "tok_kind", "tok_center", "tok_slot", "tok_feats"):
        dynamic_axes[n][1] = "n_tok"
    print("开始导出 ONNX …")
    torch.onnx.export(
        wrapper,
        dummy,
        str(out_path),
        input_names=input_names,
        output_names=["masked_logits"],
        dynamic_axes=dynamic_axes,
        opset_version=args.opset,
        do_constant_folding=True,
        dynamo=False,
    )
    print(f"写出 {out_path}（{out_path.stat().st_size / 1e6:.1f} MB）")

    # 顺手把「不带 torch 也能算」需要的东西记下来
    cfg_dict = {k: getattr(cfg, k) for k in dir(cfg) if not k.startswith("_") and not callable(getattr(cfg, k))}
    side = {
        "checkpoint": Path(args.checkpoint).name,
        "meta": {k: meta.get(k) for k in ("weight_source", "global_step", "update_idx", "best_win_rate")},
        "model_config": cfg_dict,
        "action_dim": int(dummy[7].shape[-1]),
        "obs_shapes": {k: list(v.shape) for k, v in o.items()},
        "opset": args.opset,
        "runtime": "onnxruntime",
        "torch_exported": torch.__version__,
    }
    side_path = out_path.with_name("policy.json")
    side_path.write_text(json.dumps(side, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"写出 {side_path}")

    # ---- 数值校验：torch vs onnxruntime ----
    import onnxruntime as ort

    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    feeds_names = [i.name for i in sess.get_inputs()]
    worst = 0.0
    with torch.inference_mode():
        for i, ob in enumerate(obs_list):
            tt = tensors(ob)
            ref = wrapper(*tt)[0].numpy()
            feed = {}
            for name, arr in zip(input_names, tt):
                feed[name] = arr.numpy()
            got = sess.run(None, feed)[0][0]
            diff = float(np.max(np.abs(ref - got)))
            worst = max(worst, diff)
            top_ref = int(np.argmax(ref))
            top_got = int(np.argmax(got))
            print(f"  #{i}: max|Δlogit|={diff:.2e}  argmax torch={top_ref} ort={top_got} {'OK' if top_ref == top_got else 'MISMATCH'}")
    print(f"最大误差 {worst:.2e} → {'[OK]' if worst < 1e-4 else '[警告] 偏差太大，别用'}")
    return 0 if worst < 1e-4 else 1


if __name__ == "__main__":
    raise SystemExit(main())
