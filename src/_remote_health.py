"""[v3.x] 远端「健康体检」：把历史上踩过的坑逐条扫一遍。

用法（远端或本地都行）： python src/_remote_health.py runs/v32/b_red/stage1
检查项：
  ① 日志里的崩/重启签名（Traceback / panicked / 子进程异常退出 / model_config 不一致）
  ② metrics 里的 NaN / Inf（学习率炸了、值头炸了都会这样）
  ③ 环境兜底计数 env_panics（Rust panic 被吞掉的次数）
  ④ KL 有没有持续顶过早停阈值（= 有一堆 update 被整轮丢掉）
  ⑤ 检查点是否在按 save-every 正常更新（latest.pt 的年龄）
  ⑥ 熵有没有塌（ent_tac / ent_mac 低于警戒线）
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

BAD_WORDS = [
    "Traceback", "panicked", "子进程异常退出", "model_config 与当前参数不一致",
    "CUDA out of memory", "Killed", "Segmentation", "RuntimeError",
]
WARN_WORDS = ["[guard]", "早停", "丢弃", "找不到可用的检查点"]


def main() -> int:
    rel = sys.argv[1] if len(sys.argv) > 1 else "runs/v32/b_red/stage1"
    run_dir = ROOT / rel
    stage = run_dir.name
    # ⚠️ 别用 `sorted(...)[-1]` 选日志：`v3_b_red_stage1.log` 会排到 `v32_b_red_stage1.log`
    #    后面（'2' < '_'）⇒ 体检会去看**旧 v3** 的日志。按 mtime 取最新那份。
    log_candidates = sorted(ROOT.glob(f"logs/*{stage}.log"), key=lambda p: p.stat().st_mtime)
    log = log_candidates[-1] if log_candidates else None

    print(f"== 体检对象: {run_dir} ==")
    if log is None:
        print("  ⚠️ 找不到对应日志文件")
    else:
        text = log.read_text(encoding="utf-8", errors="replace")
        print(f"  日志: {log.name}（{len(text.splitlines())} 行，{log.stat().st_size / 1024:.0f} KB）")
        for w in BAD_WORDS:
            n = text.count(w)
            flag = "❌" if n else "✅"
            print(f"    {flag} {w:<28} {n}")
        for w in WARN_WORDS:
            n = text.count(w)
            print(f"    {'⚠️' if n else '✅'} {w:<28} {n}")
        nres = text.count("[resume]")
        print(f"    ℹ️ 重启次数（[resume] 行数）        {nres}")

    mfile = run_dir / "metrics.jsonl"
    if not mfile.exists():
        print("  ⚠️ 还没有 metrics.jsonl")
        return 0
    rows = [json.loads(ln) for ln in mfile.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not rows:
        print("  ⚠️ metrics.jsonl 是空的")
        return 0
    last = rows[-1]
    print(f"  metrics: {len(rows)} 行；最新 step={int(last.get('step', 0)):,}  "
          f"upd={last.get('upd', '?')}")

    # ② NaN / Inf
    num_keys = [k for k, v in last.items() if isinstance(v, (int, float))]
    bad = []
    for r in rows[-50:]:
        for k in num_keys:
            v = r.get(k)
            if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                bad.append((k, r.get("step")))
    print(f"    {'❌' if bad else '✅'} 最近 50 行有 NaN/Inf 的字段: "
          f"{sorted({k for k, _ in bad}) if bad else '无'}")

    # ③ env_panics
    pan = sum(float(r.get("env_panics", 0.0) or 0.0) for r in rows[-100:])
    print(f"    {'❌' if pan else '✅'} 最近 100 行 env_panics 合计: {pan:.0f}")

    # ④ KL
    kls = [float(r.get("approx_kl", 0.0) or 0.0) for r in rows[-100:]]
    hi = sum(1 for k in kls if k > 0.02)
    print(f"    {'⚠️' if hi else '✅'} 最近 100 行里 approx_kl > 0.02 的: {hi}  "
          f"（均值 {sum(kls) / max(1, len(kls)):.4f}，最大 {max(kls):.4f}）")

    # ⑥ 熵
    et = float(last.get("ent_tac", 0.0) or 0.0)
    em = float(last.get("ent_mac", 0.0) or 0.0)
    warn = "⚠️" if (em and em < 0.25) else "✅"
    print(f"    {warn} 熵 ent_tac={et:.2f} ent_mac={em:.2f}"
          f"（macro < 0.25 视为塌陷；v3 S1 起点约 0.8，S4/S5 正常约 0.4–0.55）")

    # ⑤ 检查点年龄
    for f in ("latest.pt", "best.pt"):
        p = run_dir / f
        if p.exists():
            age = time.time() - p.stat().st_mtime
            print(f"    {'✅' if age < 3600 else '⚠️'} {f:<10} 最后写入 {age / 60:.1f} 分钟前 "
                  f"（{p.stat().st_size / 1e6:.0f} MB）")
        else:
            print(f"    ❌ {f} 不存在")

    # 一行摘要
    pg = float(last.get("pg_loss", 0.0) or 0.0)
    vf = float(last.get("v_loss", 0.0) or 0.0)
    ante = float(last.get("train_mean_ante", 0.0) or 0.0)
    print(f"  摘要: ante={ante:.2f} pg={pg:+.4f} vf={vf:.3f} "
          f"kl={float(last.get('approx_kl', 0.0) or 0.0):.4f} "
          f"env_panics={float(last.get('env_panics', 0.0) or 0.0):.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
