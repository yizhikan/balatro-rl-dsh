"""[诊断] 短 A/B：`--async-rollout` 开 vs 关，同样 40 次更新（2.62M 步），看 stage1 起速差别。

v3 的新跑（mb 4096）在 upd 36 只有 ante 2.19，而 v1/v2 是 3.5–3.6；KL 高 5–10 倍。
这里把唯一还没排掉的嫌疑（异步 rollout 的 1-update 滞后）单独拉出来测。
"""
from __future__ import annotations

import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = ROOT / "external" / "PRNT" / ".venv" / "Scripts" / "python.exe"
PRNT = ROOT / "external" / "PRNT"


def main() -> int:
    sys.path.insert(0, str(ROOT / "src"))
    from train_stages import V3_EXPERT_KEYS  # noqa: PLC0415

    common = [
        "--num-envs", "512", "--num-threads", "16", "--rollout-steps", "128",
        "--ppo-epochs", "1", "--minibatch-size", "4096", "--microbatch-size", "1024",
        "--n-layers", "4", "--d-model", "256", "--compile",
        "--ema-decay", "0.9994", "--aux-coef", "0.25", "--future-coef", "0.05",
        "--money-coef", "0.1", "--growth-shaping", "0.03",
        "--reward-mode", "milestone_ante", "--backs", "b_red", "--stakes", "1",
        "--lr-muon", "1e-3", "--lr-adam", "5e-4", "--ent-tac", "0.003", "--ent-mac", "0.005",
        "--total-steps", "2621440", "--eval-every", "0", "--save-every", "0",
        "--expert-keys", ",".join(V3_EXPERT_KEYS),
        "--expert-bc-coef", "0.05", "--expert-bc-steps", "50000000",
        "--combo-file", str(ROOT / "logs" / "combos_verified.json"),
        "--early-stop-kl-mult", "3.0",
    ]

    for mode, extra in (("async", ["--async-rollout"]), ("sync", [])):
        run_dir = ROOT / "logs" / f"ablation_{mode}"
        if run_dir.exists():
            for f in run_dir.glob("*"):
                f.unlink()
        cmd = [str(PY), "-m", "prnt.train", *common, *extra, "--run-dir", str(run_dir)]
        t0 = time.perf_counter()
        p = subprocess.run(cmd, capture_output=True, text=True, cwd=str(PRNT))
        wall = time.perf_counter() - t0
        out = p.stdout + p.stderr
        lines = [ln for ln in out.splitlines() if ln.startswith("upd=")]
        if not lines:
            print(f"[{mode}] 没跑起来：{out[-500:]}")
            continue
        last = lines[-1]
        m = re.search(r"upd=\s*(\d+) step=\s*([\d,]+).*ante=([\d.]+) rnd=([\d.]+) win=([\d.]+)%", last)
        m30 = next((ln for ln in lines if re.match(r"upd=\s*30 ", ln)), None)
        print(f"[{mode}] 用时 {wall / 60:.1f} 分钟  最后更新: {last[:120]}")
        if m:
            print(f"       upd={m.group(1)} step={m.group(2)} ante={m.group(3)} rnd={m.group(4)} win={m.group(5)}%")
        if m30:
            print(f"       upd=30: {m30[:120]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
