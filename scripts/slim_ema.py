"""把完整检查点（73MB：model+ema+优化器+RNG…）瘦身成「精简 EMA」（~21MB），助手用。

完整检查点里有 numpy 对象，`torch.load(weights_only=True)`（`load_policy` 就是这么读的）会拒绝，
精简版只留 `model_config` / `ema` / `global_step` / `update_idx` / `best_win_rate`，全是张量+纯数据。

用法：python scripts/slim_ema.py <完整.pt> <输出_ema.pt>
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

KEEP = ("model_config", "ema", "global_step", "update_idx", "best_win_rate")


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    ck = torch.load(src, map_location="cpu", weights_only=False)
    if not isinstance(ck, dict) or "ema" not in ck:
        print(f"[FAIL] {src} 里没有 ema 权重")
        return 1
    slim = {k: ck[k] for k in KEEP if k in ck}
    if "model_config" not in slim and "model_config" in ck:
        slim["model_config"] = ck["model_config"]
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(slim, dst)
    size = dst.stat().st_size / 1e6
    print(f"写出 {dst}（{size:.1f} MB）；keys={sorted(slim)}")
    print(f"  global_step={slim.get('global_step')} update_idx={slim.get('update_idx')} "
          f"best_win_rate={slim.get('best_win_rate')}")
    print(f"  ema 张量数={len(slim['ema'])}")

    # 用 load_policy 真验一遍（weights_only=True 这条路）
    from prnt.live_steam import load_policy

    model, meta = load_policy(str(dst), device="cpu", use_ema=True)
    cfg = model.cfg
    print(f"[OK] load_policy 成功：weight_source={meta['weight_source']} "
          f"step={meta['global_step']} d_model={cfg.d_model} n_layers={cfg.n_layers} "
          f"bins={cfg.num_value_bins} value=[{cfg.value_min},{cfg.value_max}] "
          f"params={sum(p.numel() for p in model.parameters()):,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
