"""把 v6 的**宏观头**（V5MacroNet）导成 ONNX，给「不带 torch 的小打包」用。

为什么单独一个 ONNX：v6 = v4 主干 + 宏观头。主干照旧由 `scripts/export_onnx_policy.py`
出 `model.onnx`（1377 维 masked logits）；宏观头是另一个网络（d192，2,961,606 参数，
权重在 ckpt 的 `macro_head.*` 键里），只在「宏观决策行」上把候选集内的分布换掉。
两个网络拆成两个 ONNX 最省事：主干那个一行不用改，宏观头这个只有 11MB，
候选重排（按 base logit 取前 K、排除排序类动作）在助手侧用 numpy 做（`copilot/macro.py`）。

用法：
  python scripts/export_onnx_macro.py \
      --checkpoint models/v6/best_v6.pt \
      --out models/v6_onnx/macro_head.onnx \
      --verify 8

产物：`macro_head.onnx` + `macro.json`（配置 / 元信息 / 候选规则常量）。
脚本自己会用真观测验一遍 torch 和 onnxruntime 的 policy_logit 逐位一致。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "external" / "PRNT" / "src"))

#: 宏观头的结构（v5 d192 那个；ckpt 里只有权重，没有 config）
MACRO_CONFIG_D192 = {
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
EXPECTED_PARAMS = 2_961_606


def target_token_indices_vec(action_ids):
    """`scratch_v5/macro_model.py::target_token_indices` 的**可导出版**（同一个映射）。

    原版用 `.cpu().tolist()` 逐元素查表 —— 数据依赖的 Python 循环，导不出 ONNX。
    这里改成分段线性：`target = base - lo + action`（对落在 [lo, hi) 里的动作）。
    脚本会把两边在整段动作空间上对拍，不一样就直接退出。
    """
    import torch

    ranges = (
        (1283, 1289, 34),
        (1289, 1295, 34),
        (1295, 1299, 40),
        (1299, 1303, 44),
        (1303, 1309, 48),
        (1309, 1321, 16),
        (1321, 1327, 28),
        (1327, 1333, 28),
    )
    out = torch.full_like(action_ids, -1)
    for lo, hi, base in ranges:
        hit = (action_ids >= lo) & (action_ids < hi)
        out = torch.where(hit, action_ids - lo + base, out)
    return out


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
            b = env.step(np.array([int(rng.choice(legal))], dtype=np.int64))
        out.append(grab(b))
    return out


def fix_bool_where(path: Path) -> int:
    """把「输出是 bool 的 Where」改写成 `Cast→Where(float)→Cast`。

    onnxruntime 没有 bool 版 Where 的 kernel（`NOT_IMPLEMENTED: Could not find an
    implementation for Where(16)`），而 V5MacroNet.forward 里那句
    `safe_a_valid[~rows_with_actions, 0] = True`（防止全 mask 的 softmax）会导出成一个
    bool 输出 Where。bool → float(0/1) → bool 是**无损**的，所以只改图、不动数值。
    """
    import onnx
    from onnx import TensorProto, helper, shape_inference

    model = onnx.load(str(path))
    m = shape_inference.infer_shapes(model)
    g = m.graph
    types: dict[str, int] = {}
    for vi in list(g.value_info) + list(g.input) + list(g.output):
        types[vi.name] = vi.type.tensor_type.elem_type
    for init in g.initializer:
        types[init.name] = init.data_type

    new_nodes = []
    fixed = 0
    for node in g.node:
        if node.op_type == "Where" and types.get(node.output[0]) == TensorProto.BOOL:
            cond, x, y = node.input[:3]
            out = node.output[0]
            cx, cy, mid = f"{out}__fix_x_f", f"{out}__fix_y_f", f"{out}__fix_f"
            new_nodes.append(
                helper.make_node("Cast", [x], [cx], to=TensorProto.FLOAT, name=f"{node.name}__fx")
            )
            new_nodes.append(
                helper.make_node("Cast", [y], [cy], to=TensorProto.FLOAT, name=f"{node.name}__fy")
            )
            new_nodes.append(helper.make_node("Where", [cond, cx, cy], [mid], name=f"{node.name}__fw"))
            new_nodes.append(
                helper.make_node("Cast", [mid], [out], to=TensorProto.BOOL, name=f"{node.name}__fo")
            )
            fixed += 1
        else:
            new_nodes.append(node)
    if fixed:
        del g.node[:]
        g.node.extend(new_nodes)
        onnx.save(m, str(path))
    return fixed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, help="v6 的 ckpt（带 macro_head.* 键）")
    ap.add_argument("--out", required=True, help="输出 macro_head.onnx")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--verify", type=int, default=8)
    args = ap.parse_args()

    import torch
    from scratch_v5 import macro_model
    from scratch_v5.macro_model import V5MacroConfig, V5MacroNet

    ckpt_path = _ROOT / args.checkpoint if not Path(args.checkpoint).is_absolute() else Path(args.checkpoint)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ck.get("ema") or ck.get("model") or {}
    state = {k.removeprefix("_orig_mod."): v for k, v in state.items()}
    macro_sd = {k.removeprefix("macro_head."): v for k, v in state.items() if k.startswith("macro_head.")}
    if not macro_sd:
        raise SystemExit(f"[x] {ckpt_path} 里没有 macro_head.* 键（不是 v6 的 ckpt？）")

    net = V5MacroNet(V5MacroConfig(**MACRO_CONFIG_D192))
    missing, unexpected = net.load_state_dict(macro_sd, strict=False)
    if missing or unexpected:
        raise SystemExit(f"[x] macro_head 权重对不上：missing={missing[:5]} unexpected={unexpected[:5]}")
    n_params = net.count_parameters()
    print(f"宏观头参数 {n_params:,}（期望 {EXPECTED_PARAMS:,}）")
    if n_params != EXPECTED_PARAMS:
        raise SystemExit("[x] 参数个数不对：配置或 ckpt 不是 d192 那份")
    net.eval()

    # 逐元素查表 vs 分段线性：整段动作空间对拍
    ids = torch.arange(0, 1377, dtype=torch.long).reshape(1, -1)
    ref_map = macro_model.target_token_indices(ids)
    new_map = target_token_indices_vec(ids)
    if not torch.equal(ref_map, new_map):
        bad = (ref_map != new_map).nonzero()[:10].tolist()
        raise SystemExit(f"[x] target_token_indices 对拍失败：{bad}")
    print("target_token_indices 对拍 OK（1377 个动作逐个一致）")

    # 换成可导出版（forward 里按模块全局查名字，monkeypatch 就够）
    macro_model.target_token_indices = target_token_indices_vec

    class _MacroOut(torch.nn.Module):
        """只输出 policy_logit (B, K) —— 助手只需要这一个张量。"""

        def __init__(self, inner) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, g, tv, tk, ts, tf, pr, mk, ids, valid, prior):
            # tok_center 在 V5MacroNet.forward 里是 `del` 掉的（内容已经在 tok_feats 里），
            # 所以这里拿 tk 顶它的位置；其余都必须喂**真**输入。
            out = self.inner(g, tv, tk, tk, ts, tf, pr, mk, ids, valid, prior)
            return out["policy_logit"]

    obs_list = sample_obs(max(2, args.verify))

    def obs_tensors(o: dict[str, np.ndarray], ids_np: np.ndarray, valid_np: np.ndarray, prior_np: np.ndarray):
        return (
            torch.from_numpy(o["global_feats"][None]),
            torch.from_numpy(o["tok_valid"][None]),
            torch.from_numpy(np.ascontiguousarray(o["tok_kind"][None], dtype=np.int16)),
            torch.from_numpy(np.ascontiguousarray(o["tok_slot"][None], dtype=np.int16)),
            torch.from_numpy(o["tok_feats"][None]),
            torch.from_numpy(o["play_previews"][None]),
            torch.from_numpy(np.asarray(o["action_mask"])[None].astype(np.bool_)),
            torch.from_numpy(ids_np[None]),
            torch.from_numpy(valid_np[None]),
            torch.from_numpy(prior_np[None]),
        )

    o0 = obs_list[0]
    # K 固定 = 候选槽位数（= num_candidates）。torch 的 MultiheadAttention 导出会把 K 烘成
    # 常量，所以 dummy 必须用真实的 K（32）；助手侧永远喂满 K 个槽位（不够补 invalid 槽）。
    k = int(MACRO_CONFIG_D192["max_candidates"])
    ids0 = np.array(list(range(1274, 1274 + k)), dtype=np.int64)
    valid0 = np.ones(k, dtype=np.bool_)
    prior0 = np.linspace(-4.0, -0.1, k).astype(np.float32)
    dummy = obs_tensors(o0, ids0, valid0, prior0)

    wrapper = _MacroOut(net).eval()
    input_names = [
        "global_feats",
        "tok_valid",
        "tok_kind",
        "tok_slot",
        "tok_feats",
        "play_previews",
        "action_mask",
        "action_ids",
        "action_valid",
        "prior_log_prob",
    ]
    dynamic_axes = {n: {0: "batch"} for n in input_names}
    for n in ("tok_valid", "tok_kind", "tok_slot", "tok_feats"):
        dynamic_axes[n][1] = "n_tok"
    dynamic_axes["action_ids"][1] = "n_cand"
    dynamic_axes["action_valid"][1] = "n_cand"
    dynamic_axes["prior_log_prob"][1] = "n_cand"

    out_path = _ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    print("开始导出 ONNX …")
    torch.onnx.export(
        wrapper,
        dummy,
        str(out_path),
        input_names=input_names,
        output_names=["policy_logit"],
        dynamic_axes=dynamic_axes,
        opset_version=args.opset,
        do_constant_folding=True,
        dynamo=False,
    )
    print(f"写出 {out_path}（{out_path.stat().st_size / 1e6:.1f} MB）")
    n_fixed = fix_bool_where(out_path)
    print(f"改写 bool 输出 Where：{n_fixed} 处（onnxruntime 没有这种 kernel）")

    meta = {
        "kind": "v6_macro_head",
        "checkpoint": ckpt_path.name,
        "model_config": MACRO_CONFIG_D192,
        "n_candidates": k,  # 图里烘死了这个 K（助手永远喂满 K 个槽位）
        "params": n_params,
        "update_idx": ck.get("update_idx"),
        "global_step": ck.get("global_step"),
        "best_win_rate": ck.get("best_win_rate"),
        "opset": args.opset,
        "torch_exported": torch.__version__,
    }
    side = out_path.with_name("macro.json")
    side.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"写出 {side}")

    # ---- 数值校验：torch vs onnxruntime ----
    import onnxruntime as ort

    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    names = [i.name for i in sess.get_inputs()]
    worst = 0.0
    with torch.inference_mode():
        for i, ob in enumerate(obs_list):
            ids_np = np.array(list(range(1274, 1274 + k)), dtype=np.int64)
            valid_np = np.ones(k, dtype=np.bool_)
            valid_np[-3:] = False  # 顺便验一下 padding 槽
            prior_np = np.linspace(-3.0, -0.5, k).astype(np.float32)
            tt = obs_tensors(ob, ids_np, valid_np, prior_np)
            ref = wrapper(*tt)[0].numpy()
            feed = {n: t.numpy() for n, t in zip(input_names, tt)}
            got = sess.run(None, {n: feed[n] for n in names})[0][0]
            live = valid_np.astype(bool)
            diff = float(np.max(np.abs(ref[live] - got[live])))
            worst = max(worst, diff)
            print(f"  #{i}: max|Δpolicy_logit|={diff:.2e}")
    print(f"最大误差 {worst:.2e} → {'[OK]' if worst < 1e-4 else '[警告] 偏差太大'}")
    return 0 if worst < 1e-4 else 1


if __name__ == "__main__":
    raise SystemExit(main())
