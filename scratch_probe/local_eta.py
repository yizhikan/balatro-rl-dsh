"""[本机只读] v3.3 某个阶段的 速度 / eval 序列 / ETA。

用法： python scratch_probe/local_eta.py [stage3] [总步数上限]
"""
from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STAGE = sys.argv[1] if len(sys.argv) > 1 else "stage3"
TOTAL = int(sys.argv[2]) if len(sys.argv) > 2 else 64_500_000


def main() -> None:
    m = ROOT / f"runs/v33/b_red/{STAGE}/metrics.jsonl"
    rows = [json.loads(l) for l in m.read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()]
    sps = [float(r.get("sps", 0.0) or 0.0) for r in rows if r.get("sps")]
    for n in (40, 100, 300, len(sps)):
        tail = [s for s in sps[-n:] if s > 0]
        if tail:
            print(f"  最近 {len(tail):>4} 次 update 的 sps: 均值 {statistics.mean(tail):,.0f}  "
                  f"中位 {statistics.median(tail):,.0f}  最大 {max(tail):,.0f}")
    last = rows[-1]
    step = int(last["step"])
    mid = statistics.median([s for s in sps[-100:] if s > 0])
    rem = TOTAL - step
    print(f"\n  {STAGE}: {step:,} / {TOTAL:,}  （{step / TOTAL * 100:.1f}%）  剩 {rem:,} 步")
    print(f"  按中位 {mid:,.0f} sps → {rem / mid / 3600:.1f} 小时")
    print(f"  末行: ante={float(last.get('train_mean_ante', 0)):.2f} "
          f"kl={float(last.get('approx_kl', 0)):.4f} "
          f"ent=({float(last.get('ent_tac', 0)):.2f}/{float(last.get('ent_mac', 0)):.2f}) "
          f"pg={float(last.get('pg_loss', 0)):+.4f} vf={float(last.get('v_loss', 0)):.3f}")

    log = ROOT / f"logs/v33_b_red_{STAGE}.log"
    text = log.read_text(encoding="utf-8", errors="replace")
    ev = re.findall(r"\[EVAL[^\]]*\] win=([\d.]+)% .*?mean_ante=([\d.]+)", text)
    wr = [float(a) for a, _ in ev]
    ma = [float(b) for _, b in ev]
    if not wr:
        print(f"\n  {STAGE} 还没有 eval 记录")
        return
    print(f"\n  {STAGE} eval 共 {len(wr)} 次: 最好 {max(wr):.2f}%  最近 10 次均值 "
          f"{statistics.mean(wr[-10:]):.2f}%  末次 {wr[-1]:.2f}% (ante {ma[-1]:.2f})")
    print("  序列:", " ".join(f"{x:.1f}" for x in wr))


if __name__ == "__main__":
    main()
