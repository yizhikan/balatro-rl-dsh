"""Balatro 助手：用训练好的模型在你打牌时给「下一步最佳行动」建议。

只读：不会替你出牌（除非你点了「一键接管」）。
用法见 `copilot/README.md`；入口是 `python -m copilot`。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

__all__ = ["advisor", "server", "default_checkpoint", "DEFAULT_WEIGHTS"]

_ROOT = Path(__file__).resolve().parent.parent

#: 默认权重（按优先级）：v4 全解冻链 stage F（金注 38.5%）优先，其次 stage D、stage C、v3.2 的 S7/S6。
#: `.pt` 是 torch 版权重（开发/训练机上有 torch 时用）；`stageF_onnx/model.onnx` 是小打包版
#: （不带 torch，走 onnxruntime —— 数值和 .pt 完全一致，见 `copilot/onnx_policy.py`）。
DEFAULT_WEIGHTS = (
    "models/v4_stages/stageF_best_ema.pt",
    "models/v4_stages/stageF_onnx/model.onnx",
    "models/v4_stages/stageD_best_ema.pt",
    "models/v4_stages/stageD_onnx/model.onnx",
    "models/v4_stages/stageC_best_ema.pt",
    "models/v32_stages/stage7_best_ema.pt",
    "models/v32_stages/stage6_best_ema.pt",
)


def default_checkpoint() -> str | None:
    """找一个能用的本地权重（`--checkpoint` 没给时用）。"""
    for rel in DEFAULT_WEIGHTS:
        p = _ROOT / rel
        if p.is_file():
            return str(p)
    models = _ROOT / "models"
    if models.is_dir():
        onnx = sorted(models.glob("**/*.onnx"))
        if onnx:
            return str(onnx[-1])
        best = sorted(models.glob("**/*.pt"))
        return str(best[-1]) if best else None
    return None


def check_checkpoint(path: str) -> dict[str, Any]:
    """（自检用）这个权重能不能被 `load_policy` 吃下去。"""
    from prnt.live_steam import load_policy

    model, meta = load_policy(path, device="cpu", use_ema=True)
    cfg = model.cfg if model is not None else None
    return {
        "meta": meta,
        "d_model": getattr(cfg, "d_model", None),
        "n_layers": getattr(cfg, "n_layers", None),
        "num_value_bins": getattr(cfg, "num_value_bins", None),
        "value_min": getattr(cfg, "value_min", None),
        "value_max": getattr(cfg, "value_max", None),
        "params": sum(p.numel() for p in model.parameters()) if model is not None else 0,
    }
