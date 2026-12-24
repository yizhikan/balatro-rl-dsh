"""同期对比：v1 / v2 / v3 在**相同累计步数**下的 eval 曲线（含 eval 用的注级）。"""
from __future__ import annotations

import glob
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_rows(p: Path) -> list[dict]:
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


def series_v12(pattern: str) -> list[dict]:
    out = []
    for cfg_p in sorted(glob.glob(str(ROOT / pattern)), key=lambda s: int(re.search(r"stage(\d+)", s).group(1))):
        d = Path(cfg_p).parent
        cfg = json.loads(Path(cfg_p).read_text(encoding="utf-8"))
        st = cfg.get("eval_stake")
        stake = st if st else (cfg.get("stakes") or [1])[0]
        for r in load_rows(d / "metrics.jsonl"):
            if "eval_win_rate" in r:
                out.append({
                    "stage": d.name, "step": int(r["step"]), "upd": int(r["update"]),
                    "win": r["eval_win_rate"], "ante": r.get("eval_mean_ante", 0.0),
                    "stake": stake, "n": cfg.get("eval_seeds"),
                })
    return out


def series_v3() -> list[dict]:
    data = json.loads((ROOT / "logs" / "v3_stage_evals.json").read_text(encoding="utf-8"))
    out = []
    for st in data:
        stake = st["eval_stake"] or (st["stakes"] or [1])[0]
        for e in st["evals"]:
            out.append({
                "stage": st["stage"], "step": e["step"], "upd": e["upd"],
                "win": e["win"], "ante": e["ante"], "stake": stake, "n": 200,
            })
    return out


S = {
    "v1 (n=64)": series_v12("runs/stage*/config.json"),
    "v2 (n=200)": series_v12("runs/v2/b_red/stage*/config.json"),
    "v3 (n=200)": series_v3(),
}

print("== eval 曲线（按 eval 用的注级分组；同一行 = 同一累计步数附近）==")
for stake in (1, 6, 8):
    print(f"\n--- eval 注级 = {stake} ---")
    for k, ser in S.items():
        pts = [p for p in ser if p["stake"] == stake]
        if not pts:
            continue
        show = pts if len(pts) <= 26 else pts[:: max(1, len(pts) // 26)]
        print(f"  {k}: " + "  ".join(f"{p['step'] / 1e6:.0f}M:{100 * p['win']:.1f}%" for p in show))

print("\n== 同一累计步数下，金注(8) eval 胜率对比 ==")
marks = [66, 70, 75, 80, 90, 100, 110, 120, 130, 139]
hdr = "步数(M) | " + " | ".join(f"{k:>16s}" for k in S)
print(hdr)
for m in marks:
    cells = []
    for k, ser in S.items():
        pts = [p for p in ser if p["stake"] == 8]
        if not pts:
            cells.append(f"{'—':>16s}")
            continue
        p = min(pts, key=lambda p: abs(p["step"] / 1e6 - m))
        if abs(p["step"] / 1e6 - m) > 4:
            cells.append(f"{'—':>16s}")
        else:
            cells.append(f"{100 * p['win']:5.1f}% (a{p['ante']:4.2f})")
    print(f"{m:7d} | " + " | ".join(f"{c:>16s}" for c in cells))

print("\n== 各 recipe 最后一步 & 最后几次金注 eval ==")
for k, ser in S.items():
    g = [p for p in ser if p["stake"] == 8]
    if not g:
        print(f"  {k}: 没有金注 eval")
        continue
    print(f"  {k}: 最后一步 {ser[-1]['step']:,}；最后 5 次金注 " +
          " ".join(f"{100 * p['win']:.1f}%" for p in g[-5:]) +
          f"  均 ante {sum(p['ante'] for p in g[-5:]) / len(g[-5:]):.2f}")

print("\n== FINAL-3000（400 局，另跑的口径）参照 ==")
fin = json.loads((ROOT / "logs" / "v2_vs_v1_final.json").read_text(encoding="utf-8"))
for r in fin:
    print(f"  {r['label']:22s} step={r['step']:>12,} 注{r['stake']}  "
          f"win={100 * r['win_rate']:5.2f}%  ante={r['mean_ante']:.2f}")
