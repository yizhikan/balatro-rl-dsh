"""[v3.2] 打印 A/B 两路「逐次 eval」明细 + 训练侧指标对比。

用法（远端）： python src/_remote_ab_series.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ARMS = [("A  shop_mix=0.0", "ab2_shop0"), ("B  shop_mix=0.5", "ab2_shop50")]


def rows(rd: str) -> list[dict]:
    f = ROOT / "runs" / "v32" / rd / "metrics.jsonl"
    if not f.exists():
        return []
    return [json.loads(ln) for ln in f.read_text(encoding="utf-8").splitlines() if ln.strip()]


def main() -> int:
    for tag, rd in ARMS:
        rs = rows(rd)
        ev = [(int(r["step"]), float(r["eval_win_rate"]) * 100.0, float(r.get("eval_mean_ante", 0.0)))
              for r in rs if r.get("eval_win_rate") is not None]
        print(f"=== {tag}（{len(rs)} 个 update，{len(ev)} 次 eval）===")
        print("  逐次 eval: " + "  ".join(f"{w:.1f}%" for _, w, _ in ev))
        print("  对应 ante: " + "  ".join(f"{a:.2f}" for _, _, a in ev))
        if rs:
            tail = rs[-220:] if len(rs) > 220 else rs
            def mean_of(k: str) -> float:
                v = [float(r[k]) for r in tail if r.get(k) is not None]
                return sum(v) / len(v) if v else float("nan")
            print(f"  训练侧（最后 {len(tail)} 个 update 均值）: "
                  f"ante={mean_of('train_mean_ante'):.2f} "
                  f"rounds={mean_of('train_mean_rounds'):.2f} "
                  f"win={100 * mean_of('train_win_rate'):.1f}% "
                  f"ent={mean_of('ent_tac'):.2f}/{mean_of('ent_mac'):.2f} "
                  f"kl={mean_of('approx_kl'):.4f} "
                  f"v_loss={mean_of('v_loss'):.2f} "
                  f"p_win={100 * mean_of('practice_win_rate'):.1f}% "
                  f"practice={mean_of('practice_count'):.0f}/upd "
                  f"boss_swap={mean_of('boss_swap'):.0f}")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
