"""[只读] 链上最新 stage 的「踩坑清单」体检（配合 scratch_v4/health_v40_stage.py）。

检查：日志里的崩/重启签名、metrics 的 NaN/Inf、env_panics、KL 顶阈值次数、熵、检查点年龄。
用法： python src/_remote_run.py scratch_probe/remote_v4_health.py
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

CHAIN = Path("/root/balatro-rl/runs/v4/v40_unfrozen_lowlr_chain_new1p3b")
BAD_WORDS = [
    "Traceback", "panicked", "子进程异常退出", "model_config 与当前参数不一致",
    "CUDA out of memory", "Killed", "Segmentation", "RuntimeError",
]
WARN_WORDS = ["[guard]", "早停", "丢弃", "找不到可用的检查点"]


def main() -> None:
    stages = sorted(CHAIN.glob("stage*"), key=lambda p: (p / "launch.log").stat().st_mtime
                    if (p / "launch.log").is_file() else p.stat().st_mtime)
    run_dir = stages[-1]
    print(f"== 体检对象: {run_dir.name} ==  ({time.strftime('%Y-%m-%d %H:%M:%S')})")

    log = run_dir / "launch.log"
    text = log.read_bytes().decode("utf-8", errors="replace")
    lines = text.splitlines()
    print(f"  日志 {log.name}: {len(lines)} 行, {log.stat().st_size / 1024:.0f} KB")
    for w in BAD_WORDS:
        n = text.count(w)
        print(f"    {'❌' if n else '✅'} {w:<30} {n}")
    for w in WARN_WORDS:
        n = text.count(w)
        print(f"    {'⚠️' if n else '✅'} {w:<30} {n}")
    print(f"    ℹ️ [resume] 重启次数                {text.count('[resume]')}")
    print(f"    ℹ️ 当前步数                         {lines[-1][:0] or ''}"
          + (next((l.split('step=')[1].split()[0] for l in reversed(lines) if 'step=' in l), "?")))

    mfile = run_dir / "metrics.jsonl"
    if not mfile.is_file():
        print("  ⚠️ 没有 metrics.jsonl")
        return
    rows = [json.loads(ln) for ln in mfile.read_bytes().decode("utf-8", errors="replace").splitlines()
            if ln.strip()]
    last = rows[-1]
    print(f"  metrics {len(rows)} 行；最新 step={int(last.get('step', 0)):,} upd={last.get('upd', '?')}")

    num_keys = [k for k, v in last.items() if isinstance(v, (int, float))]
    bad = []
    for r in rows[-50:]:
        for k in num_keys:
            v = r.get(k)
            if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                bad.append((k, r.get("step")))
    print(f"    {'❌' if bad else '✅'} 最近 50 行 NaN/Inf 字段: {sorted({k for k, _ in bad}) if bad else '无'}")

    pan = sum(float(r.get("env_panics", 0.0) or 0.0) for r in rows[-100:])
    print(f"    {'❌' if pan else '✅'} 最近 100 行 env_panics 合计: {pan:.0f}")

    kls = [float(r.get("approx_kl", 0.0) or 0.0) for r in rows[-100:]]
    hi = sum(1 for k in kls if k > 0.02)
    print(f"    {'⚠️' if hi else '✅'} 最近 100 行 approx_kl>0.02 的: {hi}"
          f"（均值 {sum(kls) / max(1, len(kls)):.4f} 最大 {max(kls):.4f}）")

    et = float(last.get("ent_tac", 0.0) or 0.0)
    em = float(last.get("ent_mac", 0.0) or 0.0)
    print(f"    {'⚠️' if (em and em < 0.25) else '✅'} 熵 ent_tac={et:.2f} ent_mac={em:.2f}")

    for f in ("latest.pt", "best.pt"):
        p = run_dir / f
        if p.is_file():
            age = (time.time() - p.stat().st_mtime) / 60
            print(f"    {'✅' if age < 60 else '⚠️'} {f:<10} {age:.1f} 分钟前写入（{p.stat().st_size / 1e6:.0f} MB）")
        else:
            print(f"    ❌ {f} 不存在")

    print(f"  摘要: ante={float(last.get('train_mean_ante', 0.0) or 0.0):.2f} "
          f"pg={float(last.get('pg_loss', 0.0) or 0.0):+.4f} "
          f"vf={float(last.get('v_loss', 0.0) or 0.0):.3f} "
          f"kl={float(last.get('approx_kl', 0.0) or 0.0):.4f}")


if __name__ == "__main__":
    main()
