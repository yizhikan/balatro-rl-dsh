"""[v3.2] 把训练检查点压成「只留权重」的小文件（给它下到本地做评测用）。

73MB 的 latest/best.pt 里大部分是优化器状态（Muon/AdamW）；评测只要 `model` / `ema`
两份权重 + model_config（5.3M 参数 × 2 ≈ 42MB，只留 EMA 则约 21MB）。
用法： python src/_slim_ckpt.py <in.pt> <out.pt> [ema|both]
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch


def main() -> int:
    src = Path(sys.argv[1])
    dst = Path(sys.argv[2])
    which = sys.argv[3] if len(sys.argv) > 3 else "both"
    ck = torch.load(src, map_location="cpu", weights_only=False)
    out: dict = {
        "model_config": ck["model_config"],
        "global_step": ck.get("global_step"),
        "update_idx": ck.get("update_idx"),
        "best_win_rate": ck.get("best_win_rate"),
    }
    if which in ("ema", "both") and "ema" in ck:
        out["ema"] = {k: v.float() for k, v in ck["ema"].items()}
    if which in ("model", "both") and "model" in ck:
        out["model"] = {k: v.float() for k, v in ck["model"].items()}
    torch.save(out, dst)
    mb = dst.stat().st_size / 1e6
    print(f"{src} → {dst}  ({mb:.1f} MB, 含 {[k for k in ('ema', 'model') if k in out]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
