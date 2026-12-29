"""「不带 torch」的策略推理：把 BalatroEntityNet 导成 ONNX，用 onnxruntime 跑。

为什么要这个：PyInstaller 打 torch，光 `torch_cpu.dll` 就 295MB（CUDA 版 3GB）；
onnxruntime 解压后 ~40MB，ONNX 权重 17MB —— 打包体积能小一个数量级。

导出：`scripts/export_onnx_policy.py --checkpoint ... --out <dir>/model.onnx`
数值：导出脚本会用真观测逐位对比 torch 和 onnxruntime（本地实测 max|Δlogit| ≈ 2e-5，
      argmax 完全一致），推理数学和 `prnt.live_steam.select_action` 一模一样。

v6 的权重在同一个目录里还带一个 `macro_head.onnx`（宏观决策头，见 `copilot/macro.py`）：
有它的话 `final_logits()` 会按宏观规则把宏观决策行（选盲注/商店/卡包）的分布换成
候选集上的宏观策略；没有就原样返回主干 logits（v4 及更早的权重走这条）。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from copilot import macro as macro_mod

#: ONNX 的输入名（顺序和导出脚本一致）
INPUT_NAMES = (
    "global_feats",
    "tok_valid",
    "tok_kind",
    "tok_center",
    "tok_slot",
    "tok_feats",
    "play_previews",
    "action_mask",
)


def torch_available() -> bool:
    """这台机器/这个打包里有没有 torch。"""
    try:
        import importlib.util

        return importlib.util.find_spec("torch") is not None
    except Exception:  # noqa: BLE001
        return False


def ort_available() -> bool:
    try:
        import importlib.util

        return importlib.util.find_spec("onnxruntime") is not None
    except Exception:  # noqa: BLE001
        return False


def resolve(checkpoint: str | Path | None) -> Path | None:
    """从一个 checkpoint 路径推出对应的 ONNX 目录/文件（找不到 → None）。

    支持三种给法：
      · `<...>/model.onnx`              → 它自己
      · `<...>/stageD_onnx`（目录）      → 目录里的 model.onnx
      · `<...>/stageD_best_ema.pt`      → 同级的 `stageD_onnx/model.onnx`
        也认「上一级的 `<目录名>_onnx`」：`models/v6/best_v6.pt` → `models/v6_onnx/model.onnx`
    """
    if checkpoint is None:
        return None
    s = str(checkpoint).strip()
    if not s or s.lower() == "none":
        return None
    p = Path(s)
    if p.is_file() and p.suffix.lower() == ".onnx":
        return p
    if p.is_dir():
        for name in ("model.onnx", "policy.onnx"):
            if (p / name).is_file():
                return p / name
        return None
    if p.suffix.lower() in (".pt", ".pth", ".ckpt"):
        stem = p.name
        for suf in ("_best_ema.pt", "_best_full.pt", "_ema.pt", ".pt", ".pth", ".ckpt"):
            if stem.endswith(suf):
                base = stem[: -len(suf)]
                break
        else:
            base = p.stem
        for cand in (
            p.parent / f"{base}_onnx" / "model.onnx",
            p.parent / f"{base}" / "model.onnx",
            p.parent.parent / f"{p.parent.name}_onnx" / "model.onnx",
        ):
            if cand.is_file():
                return cand
    return None


class OnnxPolicy:
    """ONNX 策略：`forward(obs, mask) -> probs`，接口尽量贴近 `prnt.live_steam`。"""

    def __init__(self, onnx_path: str | Path) -> None:
        import onnxruntime as ort

        path = Path(onnx_path)
        if not path.is_file():
            raise FileNotFoundError(f"ONNX 模型不存在：{path}")
        self.path = path
        side = path.with_name("policy.json")
        self.meta: dict[str, Any] = {"checkpoint": str(path), "weight_source": "onnx"}
        self.cfg: dict[str, Any] = {}
        if side.is_file():
            try:
                data = json.loads(side.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                data = {}
            self.cfg = data.get("model_config") or {}
            self.meta.update({k: v for k, v in (data.get("meta") or {}).items() if v is not None})
            self.meta["checkpoint"] = str(path)
            self.meta["action_dim"] = data.get("action_dim")
        opts = ort.SessionOptions()
        # 单样本、小网络：线程少一点反而快，也不抢游戏的 CPU
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self._names = [i.name for i in self.session.get_inputs()]
        # v6：同一目录里的宏观头（有就挂上；v4 及更早的权重没有这个文件）
        self.macro: macro_mod.MacroHook | None = None
        macro_path = macro_mod.resolve_macro(path)
        if macro_path is not None:
            self.macro = macro_mod.MacroHook(macro_path)
            self.meta["macro_head"] = str(macro_path)
            self.meta["weight_source"] = f"{self.meta.get('weight_source', 'onnx')}+macro"

    def logits(self, obs: dict[str, np.ndarray], mask: np.ndarray) -> np.ndarray:
        """跑一次前向，返回 (action_dim,) 的 masked logits（主干那一层）。"""
        f = self._feed(obs, mask)
        out = self.session.run(None, f)[0]
        return np.asarray(out[0], dtype=np.float32)

    def final_logits(self, obs: dict[str, np.ndarray], mask: np.ndarray) -> np.ndarray:
        """这个局面真正用的 logits：主干 + （宏观决策行）宏观头的候选重排。"""
        base = self.logits(obs, mask)
        if self.macro is None:
            return base
        return self.macro.apply(base, obs, mask)

    def _feed(self, obs: dict[str, np.ndarray], mask: np.ndarray) -> dict[str, np.ndarray]:
        m = np.asarray(mask).reshape(1, -1).astype(np.bool_)
        feed = {
            "global_feats": np.ascontiguousarray(obs["global_feats"][None], dtype=np.float32),
            "tok_valid": np.ascontiguousarray(obs["tok_valid"][None], dtype=np.bool_),
            "tok_kind": np.ascontiguousarray(obs["tok_kind"][None], dtype=np.int16),
            "tok_center": np.ascontiguousarray(obs["tok_center"][None], dtype=np.int16),
            "tok_slot": np.ascontiguousarray(obs["tok_slot"][None], dtype=np.int16),
            "tok_feats": np.ascontiguousarray(obs["tok_feats"][None], dtype=np.float32),
            "play_previews": np.ascontiguousarray(obs["play_previews"][None], dtype=np.float32),
            "action_mask": m,
        }
        return {k: feed[k] for k in self._names}


def select_action_onnx(
    policy: OnnxPolicy,
    obs: dict[str, np.ndarray],
    filtered_mask: np.ndarray,
    *,
    greedy: bool = True,
    temperature: float = 1.0,
    rng: np.random.Generator | None = None,
    top_k: int = 3,
) -> tuple[int, list[tuple[int, float]]]:
    """跟 `prnt.live_steam.select_action` 一模一样的选取逻辑（只是换成 numpy/ORT）。"""
    return select_action_from_logits(
        policy.final_logits(obs, np.asarray(filtered_mask).reshape(-1)),
        filtered_mask,
        greedy=greedy,
        temperature=temperature,
        rng=rng,
        top_k=top_k,
    )


def select_action_from_logits(
    logits: np.ndarray,
    filtered_mask: np.ndarray,
    *,
    greedy: bool = True,
    temperature: float = 1.0,
    rng: np.random.Generator | None = None,
    top_k: int = 3,
) -> tuple[int, list[tuple[int, float]]]:
    """给定一整行 logits，按 mask 内 softmax 取 top-k / 贪心动作。

    torch 路 + 宏观头也用这一份（见 `copilot/advisor.py::_select`）——
    两个后端必须走同一套概率/取整逻辑，否则「建议」和「接管」会对不上。
    """
    mask = np.asarray(filtered_mask).reshape(-1)
    legal_ids = np.flatnonzero(mask.astype(np.bool_))
    if legal_ids.size == 0:
        raise RuntimeError("No legal BalatroBot actions available in filtered action_mask")

    temp = max(float(temperature), 1e-4)
    logits = np.asarray(logits, dtype=np.float32).reshape(-1)
    z = logits.astype(np.float64) / temp
    z -= z.max()  # 和 torch.softmax 一样先减最大值，数值稳定
    e = np.exp(z)
    probs = (e / e.sum()).astype(np.float32)
    probs = probs * mask.astype(np.float32)
    s = float(probs.sum())
    if s <= 0.0:
        probs = mask.astype(np.float32) / float(legal_ids.size)
    else:
        probs = probs / s

    k = min(int(top_k), int(legal_ids.size))
    order = np.argsort(-probs, kind="stable")[:k]
    top_list = [(int(i), float(probs[int(i)])) for i in order]
    if greedy:
        chosen = top_list[0][0]
    else:
        p = probs.astype(np.float64)
        p = p / p.sum()
        gen = rng or np.random.default_rng()
        chosen = int(gen.choice(p.size, p=p))
    return chosen, top_list
