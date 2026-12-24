"""v1 / v2 / v3 / v3.1 同期对比（按累计步数对齐 eval，分注级）。"""
from __future__ import annotations

import glob
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load(p: Path) -> list[dict]:
    rows = []
    for l in p.read_text(encoding="utf-8").splitlines():
        l = l.strip()
        if not l:
            continue
        try:
            rows.append(json.loads(l))
        except Exception:
            pass
    return rows


def series(globpat: str, *, glob2: str | None = None) -> list[dict]:
    out = []
    for pat in filter(None, [globpat, glob2]):
        for cfg_p in sorted(glob.glob(str(ROOT / pat)),
                            key=lambda s: int(re.search(r"stage(\d+)", s).group(1))):
            d = Path(cfg_p).parent
            cfg = json.loads(Path(cfg_p).read_text(encoding="utf-8"))
            st = cfg.get("eval_stake") or (cfg.get("stakes") or [1])[0]
            for r in load(d / "metrics.jsonl"):
                if "eval_win_rate" in r:
                    out.append({"step": int(r["step"]), "win": r["eval_win_rate"],
                                "ante": r.get("eval_mean_ante", 0.0), "stake": st,
                                "upd": int(r["update"])})
    return out


S = {
    "v1 (n=64)": series("runs/stage*/config.json"),
    "v2 (n=200)": series("runs/v2/b_red/stage*/config.json"),
    "v3 (n=200)": series("logs/metrics_v3_stage*/metrics.jsonl", glob2=None),
    "v3.1 (n=200)": series("logs/_v31fake/config.json"),
}

# v3 / v3.1 的 metrics 都在 logs/ 下（没有 config.json），单独拼
def series_logs(pattern: str) -> list[dict]:
    out = []
    for p in sorted(glob.glob(str(ROOT / pattern))):
        st = int(re.search(r"stage(\d+)", p).group(1))
        # 注级：S1/S2 = 1；S3 = 6；S4+ = 8（来自 stages_v3 定义）
        eval_stake = 1 if st <= 2 else (6 if st == 3 else 8)
        for r in load(Path(p)):
            if "eval_win_rate" in r:
                out.append({"step": int(r["step"]), "win": r["eval_win_rate"],
                            "ante": r.get("eval_mean_ante", 0.0), "stake": eval_stake,
                            "upd": int(r["update"])})
    return sorted(out, key=lambda x: x["step"])


S["v3 (n=200)"] = series_logs("logs/metrics_v3_stage*.jsonl")
S["v3.1 (n=200)"] = series_logs("logs/metrics_v31_stage*.jsonl")

for k, ser in S.items():
    if not ser:
        continue
    print(f"[{k}] eval 点数 {len(ser)}，最后到 {ser[-1]['step'] / 1e6:.1f}M 步，"
          f"注级 {sorted({s['stake'] for s in ser})}")

print("\n== 白注 eval（S1+S2，0→34.5M）==")
print("步数(M) | " + " | ".join(f"{k:>14s}" for k in S))
for m in (5, 10, 15, 20, 22, 26, 30, 34):
    cells = []
    for k, ser in S.items():
        pts = [p for p in ser if p["stake"] == 1]
        if not pts:
            cells.append(f"{'—':>14s}")
            continue
        p = min(pts, key=lambda p: abs(p["step"] / 1e6 - m))
        cells.append(f"{100 * p['win']:5.1f}%" if abs(p["step"] / 1e6 - m) <= 2.5 else f"{'—':>14s}")
    print(f"{m:7d} | " + " | ".join(f"{c:>14s}" for c in cells))

print("\n== stake-6 eval（S3：34.5M→64.5M）==")
print("步数(M) | " + " | ".join(f"{k:>14s}" for k in S))
for m in (36, 40, 45, 50, 55, 60, 64):
    cells = []
    for k, ser in S.items():
        pts = [p for p in ser if p["stake"] == 6]
        if not pts:
            cells.append(f"{'—':>14s}")
            continue
        p = min(pts, key=lambda p: abs(p["step"] / 1e6 - m))
        cells.append(f"{100 * p['win']:5.1f}%" if abs(p["step"] / 1e6 - m) <= 2.5 else f"{'—':>14s}")
    print(f"{m:7d} | " + " | ".join(f"{c:>14s}" for c in cells))

print("\n== 各自「到目前最好的一次」==")
for k, ser in S.items():
    if not ser:
        continue
    for st in (1, 6, 8):
        pts = [p for p in ser if p["stake"] == st]
        if not pts:
            continue
        b = max(pts, key=lambda p: p["win"])
        last = pts[-1]
        print(f"  {k:14s} stake{st}: 峰 {100 * b['win']:.1f}% @{b['step'] / 1e6:.0f}M | "
              f"最新 {100 * last['win']:.1f}% @{last['step'] / 1e6:.0f}M")
