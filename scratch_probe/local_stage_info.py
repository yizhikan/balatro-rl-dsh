"""[本机只读] 看 v3.3 各阶段的 checkpoint step / metrics 起止行数，用来算 S4 的真实起点。"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
import torch  # noqa: E402

base = ROOT / "runs/v33/b_red"
for st in ("stage1", "stage2", "stage3"):
    ck_b = base / st / "best.pt"
    ck_l = base / st / "latest.pt"
    if ck_b.exists():
        ckb = torch.load(ck_b, map_location="cpu", weights_only=False)
        print(f"{st}/best.pt   step={int(ckb.get('global_step') or 0):>13,}  "
              f"upd={ckb.get('update_idx')}  best_wr={ckb.get('best_win_rate')}")
    if ck_l.exists():
        ckl = torch.load(ck_l, map_location="cpu", weights_only=False)
        print(f"{st}/latest.pt step={int(ckl.get('global_step') or 0):>13,}  "
              f"upd={ckl.get('update_idx')}  best_wr={ckl.get('best_win_rate')}")
    m = base / st / "metrics.jsonl"
    if m.exists():
        rows = [json.loads(l) for l in m.read_text(encoding="utf-8").splitlines() if l.strip()]
        print(f"  metrics: {len(rows)} 行  step {int(rows[0]['step']):,} → {int(rows[-1]['step']):,}  "
              f"upd {rows[0].get('upd')} → {rows[-1].get('upd')}")
