"""[只读] 暖启动 run 的 eval 序列 + metrics 趋势。"""
from __future__ import annotations

import json
import re
from pathlib import Path

RUN = Path("/root/balatro-rl/runs/v4/v4fix_warmstart_chain_to1300m/stageA_50gold_lr6250e_800u")
EVAL_RE = re.compile(r"win=([0-9.]+)%.*?(\d+)/200\) mean_ante=([0-9.]+) max_ante=(\d+) rounds=([0-9.]+)")


def main() -> int:
    log = (RUN / "launch.log").read_text(encoding="utf-8", errors="replace")
    print("== eval 序列 ==")
    for ln in log.splitlines():
        if "EVAL EMA" in ln:
            print("  " + ln.strip()[:150])
    for key in ("plateau", "lr_scale", "lr 缩放", "学不动"):
        hits = [ln for ln in log.splitlines() if key in ln]
        if hits:
            print(f"\n  [{key}] x{len(hits)}: " + hits[-1].strip()[:150])
    rows = [json.loads(l) for l in (RUN / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"\n== metrics 趋势 (rows={len(rows)}) ==")
    idxs = sorted({0, len(rows) // 4, len(rows) // 2, 3 * len(rows) // 4, len(rows) - 1})
    for i in idxs:
        if i < 0 or i >= len(rows):
            continue
        r = rows[i]
        print(
            f"  upd={r.get('update'):>8.0f} step={r.get('step'):>12,.0f} "
            f"kl={r.get('approx_kl'):.4f} ent_tac={r.get('ent_tac'):.2f} v_loss={r.get('v_loss'):.3f} "
            f"pg={r.get('pg_loss'):+.4f} train_win={r.get('train_win_rate'):.3f} "
            f"ante={r.get('train_mean_ante'):.2f} clip={r.get('clip_frac'):.3f} "
            f"early_stop={r.get('early_stop'):.0f}"
        )
    last = rows[-1]
    print(f"\n  最新: upd={last.get('update'):.0f} step={last.get('step'):,.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
