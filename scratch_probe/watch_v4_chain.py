"""[只读·后台] 每 N 分钟看一次训练机 v4 链的最新 stage，写进 logs/v4_watch.log。

只在本地跑，每次都调 `src/_remote.py`（只读）。发现**新的最好 eval** 会在日志里标 `NEW BEST`。

用法：
    python scratch_probe/watch_v4_chain.py --interval 900          # 前台（Ctrl+C 停）
    # 后台：由 harness 的 background job 托管，日志看 logs/v4_watch.log
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
PY = sys.executable
LOG = ROOT / "logs" / "v4_watch.log"

CHAIN_REMOTE = "/root/balatro-rl/runs/v4/v40_unfrozen_lowlr_chain_new1p3b"
EVAL_RE = re.compile(r"win=([\d.]+)%\s*\(([\d.]+)%[–-]([\d.]+)%, (\d+)/200\)\s*mean_ante=([\d.]+)")
STAGE_RE = re.compile(r"stage[A-F]_[A-Za-z0-9_]+")


def say(line: str) -> None:
    stamp = time.strftime("%m-%d %H:%M:%S")
    text = f"[{stamp}] {line}"
    print(text, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(text + "\n")


def run_remote(cmd: str, timeout: int = 180) -> str:
    """跑一条远端只读命令，返回 stdout（用 src/_remote.py 走同一套凭据）。"""
    proc = subprocess.run(
        [PY, str(ROOT / "src" / "_remote.py"), "exec", cmd],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
    )
    return (proc.stdout or "") + (proc.stderr or "")


def snapshot() -> dict:
    """读一次：最新 stage、步数、最近一条 upd 行、该 stage 的全部 eval。"""
    out = run_remote(
        "cd " + CHAIN_REMOTE + " && ls -d stage* | tail -1 && "
        "S=$(ls -d stage* | tail -1) && "
        "grep 'upd=' $S/launch.log | tail -1 && "
        "grep 'EVAL EMA' $S/launch.log | tail -40"
    )
    lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
    stage = next((ln for ln in lines if STAGE_RE.fullmatch(ln)), "?")
    upd_match = next((re.search(r"upd=\d+ step=[\d,]+", ln) for ln in lines if "upd=" in ln), None)
    upd = upd_match.group(0) if upd_match else "upd=? step=?"
    evals = [EVAL_RE.search(ln) for ln in lines if "EVAL EMA" in ln]
    evals = [m for m in evals if m]
    wins = [float(m.group(1)) for m in evals]
    return {
        "stage": stage,
        "upd": upd,
        "n_eval": len(wins),
        "max": max(wins) if wins else 0.0,
        "last": wins[-1] if wins else 0.0,
        "mean": sum(wins) / len(wins) if wins else 0.0,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=int, default=900, help="每多少秒看一次（默认 900 = 15 分钟）")
    ap.add_argument("--rounds", type=int, default=0, help="看多少轮后退出（0 = 一直看）")
    args = ap.parse_args()

    best_seen: dict[str, float] = {}
    n = 0
    say(f"开始盯 v4 链（每 {args.interval}s 一次，只读）；日志：{LOG}")
    while True:
        try:
            s = snapshot()
            tail = f"{s['stage']} {s['upd']} | eval {s['n_eval']} 次 均值 {s['mean']:.1f}% "
            tail += f"最近 {s['last']:.1f}% 最高 {s['max']:.1f}%"
            prev = best_seen.get(s["stage"], 0.0)
            if s["max"] > prev:
                best_seen[s["stage"]] = s["max"]
                tail += f"  ⬆ NEW BEST {prev:.1f}% → {s['max']:.1f}%"
            say(tail)
        except Exception as exc:  # noqa: BLE001
            say(f"（这轮没读到：{type(exc).__name__}: {exc}）")
        n += 1
        if args.rounds and n >= args.rounds:
            break
        time.sleep(max(60, args.interval))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
