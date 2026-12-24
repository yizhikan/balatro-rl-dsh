"""核对刚下载的 14 个阶段 EMA 检查点：能否加载、step/upd/best_wr、参数量、obs 维度。"""
from __future__ import annotations

from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "models" / "v32_stages"

rows = []
for p in sorted(D.glob("*.pt")):
    ck = torch.load(p, map_location="cpu", weights_only=False)
    mc = ck.get("model_config") or {}
    ema = ck.get("ema") or {}
    n = sum(v.numel() for v in ema.values())
    gd = mc.get("d_global") or mc.get("global_dim")
    rows.append((p.name, int(ck.get("global_step") or 0), ck.get("update_idx"),
                 ck.get("best_win_rate"), n, gd, len(ema)))

print(f"{'文件':<26}{'step':>14}{'upd':>10}{'best_wr':>10}{'参数量':>12}{'d_global':>10}{'张量':>6}")
for name, step, upd, bw, n, gd, nk in rows:
    bws = f"{float(bw) * 100:.1f}%" if isinstance(bw, (int, float)) and bw >= 0 else "—"
    print(f"{name:<26}{step:>14,}{str(upd):>10}{bws:>10}{n:>12,}{str(gd):>10}{nk:>6}")

print("\n== model_config 关键字段（取第一个文件） ==")
ck0 = torch.load(sorted(D.glob("*.pt"))[0], map_location="cpu", weights_only=False)
mc = ck0["model_config"]
for k in sorted(mc):
    print(f"  {k} = {mc[k]}")
