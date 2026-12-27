"""[本地只读] v3.3d（老师在线蒸馏）状态：进度 / 速度 / 蒸馏指标 / DEV-200 eval 序列。

用法： python scratch_probe/v33d_status.py [stage1] [总步数]
"""
from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STAGE = sys.argv[1] if len(sys.argv) > 1 else "stage1"
TOTAL = int(sys.argv[2]) if len(sys.argv) > 2 else 200_000_000


def main() -> None:
    run_dir = ROOT / "runs/v33d/b_red" / STAGE
    rows = [json.loads(l) for l in (run_dir / "metrics.jsonl").read_text(
        encoding="utf-8", errors="replace").splitlines() if l.strip()]
    last = rows[-1]
    step = int(last["step"])
    sps = [float(r.get("sps", 0) or 0) for r in rows if r.get("sps")]
    mid = statistics.median(sps[-100:]) if sps else 0.0
    print(f"updates={len(rows)}  step={step:,}/{TOTAL:,} ({step / TOTAL * 100:.1f}%)  "
          f"剩 {TOTAL - step:,} 步")
    print(f"sps: 最近40 中位 {statistics.median(sps[-40:]):,.0f} / 最近100 中位 {mid:,.0f} → "
          f"ETA {((TOTAL - step) / max(mid, 1)) / 3600:.1f} 小时")
    print(f"末行: roll={last['t_roll']:.1f}s upd={last['t_upd']:.1f}s | "
          f"rl_scale={last.get('rl_scale')} coef={last.get('teacher_kl_coef'):.3f} | "
          f"kl={last['approx_kl']:.4f} ent={last['ent_tac']:.2f}/{last['ent_mac']:.2f}")
    print("\n蒸馏指标（每 20 个 update 取一点）:")
    for r in rows[::20] + [rows[-1]]:
        print(f"  upd {int(r['update']):>4} step {int(r['step']):>10,}  "
              f"teacher_kl={r.get('teacher_loss', 0):.3f}  agree={100 * r.get('teacher_agree', 0):5.1f}%  "
              f"kl_coef={r.get('teacher_kl_coef', 0):.2f}  rl={r.get('rl_scale')}  "
              f"ent={r['ent_tac']:.2f}/{r['ent_mac']:.2f}  "
              f"ante={r['train_mean_ante']:.2f} win={100 * r['train_win_rate']:.1f}%")

    log = ROOT / f"logs/v33d_b_red_{STAGE}.log"
    text = log.read_text(encoding="utf-8", errors="replace")
    # ⚠️ 只统计**金注（S8）**的 eval：v3.3d 第一版漏了 `--eval-stake 8`，前两发是白注（S1），
    #    不能混进曲线（白注 45% ≠ 金注 45%）。
    ev = re.findall(
        r"\[EVAL EMA DEV-500 b_red S(\d+) n=\d+\] win=([\d.]+)% .*?mean_ante=([\d.]+)", text)
    gold = [(float(w), float(a)) for s, w, a in ev if s == "8"]
    other = [(s, float(w)) for s, w, a in ev if s != "8"]
    if other:
        print(f"\n⚠️ 已忽略 {len(other)} 发非金注 eval: "
              + " ".join(f"S{s}:{w:.1f}%" for s, w in other))
    if not gold:
        print("\n还没有金注 DEV-200 eval（每 20 个 update 一次）")
        return
    wr = [w for w, _ in gold]
    ma = [a for _, a in gold]
    print(f"\n金注 DEV-200 eval 共 {len(wr)} 次: 最好 {max(wr):.2f}%  末次 {wr[-1]:.2f}% "
          f"(ante {ma[-1]:.2f})")
    print("  序列:", " ".join(f"{x:.1f}" for x in wr))


if __name__ == "__main__":
    main()
