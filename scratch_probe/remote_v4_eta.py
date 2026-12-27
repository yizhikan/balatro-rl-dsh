"""[只读] v4 链：当前阶段速度 + ETA（阶段 D 剩多少 / 整条链 E、F 还剩多久）+ eval 走势。

只读 metrics.jsonl / launch.log，不写任何东西。
用法： python src/_remote_run.py scratch_probe/remote_v4_eta.py
"""
from __future__ import annotations

import datetime as dt
import json
import os
import re
import statistics
import time
from pathlib import Path

CHAIN = Path("/root/balatro-rl/runs/v4/v40_unfrozen_lowlr_chain_new1p3b")
STAGES = [
    ("stageA_50gold_800u", 838_860_800),
    ("stageB_625gold_1100u", 910_950_400),
    ("stageC_75gold_1500u", 1_009_254_400),
    ("stageD_875gold_2000u", 1_140_326_400),
    ("stageE_100gold_2436u", 1_299_972_096),
    ("stageF_100gold_tail786m", 2_086_404_096),
]


def rows_for(stage: str) -> list[dict]:
    p = CHAIN / stage / "metrics.jsonl"
    if not p.is_file():
        return []
    out = []
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except Exception:  # noqa: BLE001
            continue
    return out


def hms(seconds: float) -> str:
    if seconds <= 0:
        return "0"
    h = seconds / 3600.0
    if h < 1:
        return f"{seconds / 60:.0f} 分钟"
    if h < 48:
        return f"{h:.1f} 小时"
    return f"{h / 24:.1f} 天"


def main() -> None:
    now = time.time()
    # 找到正在跑的阶段
    cur = None
    cur_rows: list[dict] = []
    for name, total in STAGES:
        rows = rows_for(name)
        if rows:
            step = max(int(r.get("step") or 0) for r in rows)
            if step < total:
                cur, cur_rows = name, rows
                break
            last = name
            last_rows = rows
    if cur is None:
        print("所有阶段都跑完了？")
        name, total = STAGES[-1]
        cur_rows = rows_for(name)
        step = max(int(r.get("step") or 0) for r in cur_rows)
        print(f"最后阶段 {name}: {step:,} / {total:,}")
        remaining = 0
    else:
        total = dict(STAGES)[cur]
        step = max(int(r.get("step") or 0) for r in cur_rows)
        remaining = total - step

    print(f"现在: {dt.datetime.fromtimestamp(now):%Y-%m-%d %H:%M:%S}")
    print(f"当前阶段: {cur}   {step:,} / {total:,}（{100 * step / total:.2f}%）剩 {remaining:,} 步")

    sps = [float(r.get("sps") or 0.0) for r in cur_rows if float(r.get("sps") or 0.0) > 0]
    for n in (50, 200, 1000):
        tail = sps[-n:]
        if tail:
            print(f"  最近 {len(tail):>4} 次 update sps: 均值 {statistics.mean(tail):,.0f} / 中位 {statistics.median(tail):,.0f}")

    # 用「文件最后改动时间」也算一个真实速率（避免 sps 字段口径奇怪）
    mp = CHAIN / (cur or STAGES[-1][0]) / "metrics.jsonl"
    if mp.is_file():
        mt = mp.stat().st_mtime
        print(f"  metrics.jsonl 最后一次写入: {dt.datetime.fromtimestamp(mt):%H:%M:%S}（{now - mt:.0f} 秒前）")

    med = statistics.median(sps[-200:]) if sps else 0.0
    mean = statistics.mean(sps[-200:]) if sps else 0.0
    for label, rate in (("中位", med), ("均值", mean)):
        if rate > 0:
            print(f"  [{label} {rate:,.0f} sps] 本阶段剩 {hms(remaining / rate)} → 约 "
                  f"{dt.datetime.fromtimestamp(now + remaining / rate):%m-%d %H:%M}")

    # 整条链还剩多久
    if cur is not None and med > 0:
        chain_tail = STAGES[-1][1] - step
        print(f"  整条链（含 E/F）还剩 {chain_tail:,} 步 → {hms(chain_tail / med)} → 约 "
              f"{dt.datetime.fromtimestamp(now + chain_tail / med):%m-%d %H:%M}")
        for name, total in STAGES:
            if name == cur:
                continue
            if total > step:
                print(f"    · {name}: 剩 {total - step:,} 步（{hms((total - step) / med)}）")
                step = total

    # eval 走势 + 最好一次
    print("\n--- 当前阶段 eval ---")
    pattern = re.compile(r"win=([\d.]+)% \((\d+)/(\d+)\)")
    evals: list[tuple[str, float, str]] = []
    for r in cur_rows:
        for k, v in r.items():
            if "win" in str(k).lower() and isinstance(v, (int, float)):
                pass
        txt = json.dumps(r, ensure_ascii=False)
        m = pattern.search(txt)
        if m:
            evals.append((str(r.get("step") or ""), float(m.group(1)), txt[:0]))
    if not evals:
        print("  （metrics 里没解析到 win=xx% 的 eval 行，改看 launch.log）")
        lp = CHAIN / (cur or "") / "launch.log"
        if lp.is_file():
            for line in lp.read_text(encoding="utf-8", errors="replace").splitlines():
                m = pattern.search(line)
                if m:
                    evals.append((line[:19], float(m.group(1)), ""))
    if evals:
        vals = [e[1] for e in evals]
        print(f"  共 {len(vals)} 次 eval；均值 {statistics.mean(vals):.2f}%  最高 {max(vals):.2f}%")
        print("  最近 8 次:", [f"{v:.1f}%" for v in vals[-8:]])
        # 每 5 次一档
        for i in range(0, len(vals), max(1, len(vals) // 6)):
            chunk = vals[i : i + max(1, len(vals) // 6)]
            print(f"    #{i + 1:>3}–{i + len(chunk):<3}: 均值 {statistics.mean(chunk):.2f}%  最好 {max(chunk):.2f}%")
    # best.pt 时间
    bp = CHAIN / (cur or "") / "best.pt"
    if bp.is_file():
        st = bp.stat()
        print(f"\n  best.pt: {st.st_size / 1e6:.1f} MB, 改动 {dt.datetime.fromtimestamp(st.st_mtime):%m-%d %H:%M}")
    for f in ("launch.log", "master.log"):
        p = CHAIN / (cur or "") / f
        if p.is_file():
            print(f"  {f}: {p.stat().st_size / 1024:.0f} KB, 改动 {dt.datetime.fromtimestamp(p.stat().st_mtime):%m-%d %H:%M}")


if __name__ == "__main__":
    main()
