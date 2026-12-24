"""[只读] 某个阶段的 速度统计 + 最近 eval 序列 + ETA（不改任何东西）。

用法： python remote_eta.py [stage7] [总步数上限]
"""
from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path("/root/balatro-rl")
STAGE = sys.argv[1] if len(sys.argv) > 1 else "stage6"
TOTAL = int(sys.argv[2]) if len(sys.argv) > 2 else (500_000_000 if STAGE == "stage6" else 1_300_000_000)


def main() -> None:
    rows = [json.loads(l) for l in (ROOT / f"runs/v32/b_red/{STAGE}/metrics.jsonl")
            .read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()]
    sps = [float(r.get("sps", 0.0) or 0.0) for r in rows if r.get("sps")]
    for n in (40, 100, 300, len(sps)):
        tail = [s for s in sps[-n:] if s > 0]
        if tail:
            print(f"  最近 {len(tail):>4} 次 update 的 sps: 均值 {statistics.mean(tail):,.0f}  "
                  f"中位 {statistics.median(tail):,.0f}  最大 {max(tail):,.0f}")
    last = rows[-1]
    step = int(last["step"])
    sps_mid = statistics.median([s for s in sps[-100:] if s > 0])
    rem = TOTAL - step
    print(f"\n  {STAGE}: {step:,} / {TOTAL:,}  （{step / TOTAL * 100:.1f}%）  剩 {rem:,} 步")
    print(f"  按中位 {sps_mid:,.0f} sps → {rem / sps_mid / 3600:.1f} 小时")
    print(f"  按均值 → {rem / statistics.mean([s for s in sps[-100:] if s > 0]) / 3600:.1f} 小时")

    # eval 序列
    logs = sorted(ROOT.glob(f"logs/*v32*{STAGE}*.log"), key=lambda p: p.stat().st_mtime)
    text = logs[-1].read_text(encoding="utf-8", errors="replace")
    ev = re.findall(r"\[EVAL EMA DEV-500 b_red S8 n=200\] win=([\d.]+)% .*?mean_ante=([\d.]+)", text)
    wr = [float(a) for a, _ in ev]
    if not wr:
        print(f"\n  {STAGE} 还没有 eval 记录（log={logs[-1].name}）")
        return
    print(f"\n  {STAGE} DEV-200 eval 共 {len(wr)} 次: 最好 {max(wr):.2f}%  最近 20 次均值 "
          f"{statistics.mean(wr[-20:]):.2f}%  最近 5 次 {[f'{x:.1f}' for x in wr[-5:]]}")
    # 每 10 次一档看趋势
    for i in range(0, len(wr), 10):
        blk = wr[i:i + 10]
        print(f"    #{i + 1:>3}–{i + len(blk):<3}: 均值 {statistics.mean(blk):5.2f}%  最好 {max(blk):5.2f}%")


if __name__ == "__main__":
    main()
