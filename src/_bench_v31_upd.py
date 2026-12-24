"""本地 A/B：v3.1 的 update 时间多花的 ~2.2s 是不是 SIL/ante-aux 造成的。

用 v3 的 S5 ckpt 在白注跑（胜率高 ⇒ SIL 每个 update 都会触发），
A = 开 sil+ante，B = 关掉，比最后 3 个 update 的 t_upd 中位数。
"""
from __future__ import annotations

import json
import shutil
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = ROOT / "external" / "PRNT" / ".venv" / "Scripts" / "python.exe"
PRNT = ROOT / "external" / "PRNT"
CKPT = ROOT / "logs" / "ckpt_v3_s5_latest.pt"

COMMON = [
    "--num-envs", "512", "--num-threads", "16", "--rollout-steps", "128", "--ppo-epochs", "1",
    "--minibatch-size", "4096", "--microbatch-size", "1024", "--d-model", "256", "--n-layers", "4",
    "--compile", "--save-every", "0", "--eval-every", "0", "--ema-decay", "0.9994",
    "--aux-coef", "0.25", "--future-coef", "0.05", "--money-coef", "0.1", "--growth-shaping", "0.03",
    "--reward-mode", "milestone_ante", "--backs", "b_red", "--stakes", "1",
    # ⚠️ 必须 > 续训起点（ckpt step=140,902,400），否则训练循环立刻退出、一个 update 都不跑
    "--total-steps", "141295616", "--lr-muon", "1e-3", "--lr-adam", "5e-4",
    "--ent-tac", "0.003", "--ent-mac", "0.005", "--early-stop-kl-mult", "3.0",
    "--score-margin-coef", "0.05", "--purchase-novelty-bonus", "0.02",
    "--resume", str(CKPT),
]


def run(tag: str, extra: list[str]) -> None:
    run_dir = ROOT / "logs" / f"_ab_{tag}"
    if run_dir.exists():
        shutil.rmtree(run_dir)
    cmd = [str(PY), "-m", "prnt.train", *COMMON, *extra, "--run-dir", str(run_dir)]
    t0 = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=str(PRNT))
    out = p.stdout + p.stderr
    (run_dir / "stdout.log").write_text(out[-200_000:], encoding="utf-8")
    if not (run_dir / "metrics.jsonl").exists():
        print(f"[{tag}] 没跑起来：{out[-600:]}")
        return
    rows = [json.loads(l) for l in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    tail = rows[-4:]
    ups = [r["t_upd"] for r in tail]
    ros = [r["t_roll"] for r in tail]
    print(f"[{tag}] 用时 {(time.perf_counter() - t0) / 60:.1f} min  updates={len(rows)}  "
          f"t_upd 中位 {st.median(ups):.2f}s  均值 {st.mean(ups):.2f}s  "
          f"t_roll 中位 {st.median(ros):.2f}s  sil_loss 非零 "
          f"{sum(1 for r in rows if r.get('sil_loss', 0) > 0)}/{len(rows)}")


if __name__ == "__main__":
    run("on", ["--sil-coef", "0.02", "--sil-rarity-boost", "1.0", "--ante-aux-coef", "0.05"])
    run("off", ["--sil-coef", "0.0", "--sil-rarity-boost", "0.0", "--ante-aux-coef", "0.0"])
