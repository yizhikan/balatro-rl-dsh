"""[诊断] v3 stage1 比 v1/v2 慢的归因消融：把 v3 独有的「目标函数改动」一项项关掉。

对比结论（`src/_compare_s1_v123.py`）：
  - ante 曲线三版几乎同步（到 ante 6：v1/v2/v3 = 102/109/116 update）；
  - 但「把 ante≈6 变成赢」这一步 v3 慢得多（win≥0.4：v1/v2=126/125 vs v3=209）。

v3 独有的目标改动 = expert-BC(0.05)+组合标签 / growth-shaping(0.03) / money-coef(0.1) /
reward-mode=milestone_ante。这里 4 臂各跑 8M 步（upd 122）本地对比，看是哪一项拖的：

  base      全部开着（对照）
  nobc      只关 expert-BC（含组合标签，因为标签只喂 BC）
  noshape   关 growth-shaping + money-coef + 退回 milestone 奖励
  obj_clean 三样全关（= v1/v2 的目标函数 + v3 的特征/结构）

用法: python src/_ablation_s1_gap.py [--steps 8000000] [--threads 24] [--arms base,nobc,noshape,obj_clean]
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = ROOT / "external" / "PRNT" / ".venv" / "Scripts" / "python.exe"
PRNT = ROOT / "external" / "PRNT"


def arms() -> dict[str, list[str]]:
    """common 里全是「全开」的默认值；每个臂只写要覆盖的那几个参数（argparse 取最后一个）。"""
    shape_off = ["--growth-shaping", "0.0", "--money-coef", "0.0", "--reward-mode", "milestone"]
    bc_off = ["--expert-bc-coef", "0.0"]
    return {
        "base": [],
        "nobc": bc_off,
        "noshape": shape_off,
        "obj_clean": bc_off + shape_off,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=8_000_000)
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--arms", default="base,nobc,noshape,obj_clean")
    args = ap.parse_args()
    sys.path.insert(0, str(ROOT / "src"))
    from train_stages import V3_EXPERT_KEYS  # noqa: PLC0415

    common = [
        "--num-envs", "512", "--num-threads", str(args.threads), "--rollout-steps", "128",
        "--ppo-epochs", "1", "--minibatch-size", "4096", "--microbatch-size", "1024",
        "--n-layers", "4", "--d-model", "256", "--compile",
        "--ema-decay", "0.9994", "--aux-coef", "0.25", "--future-coef", "0.05",
        "--backs", "b_red", "--stakes", "1", "--seed", "42",
        "--lr-muon", "1e-3", "--lr-adam", "5e-4", "--ent-tac", "0.003", "--ent-mac", "0.005",
        "--total-steps", str(args.steps), "--eval-every", "0", "--save-every", "0",
        "--early-stop-kl-mult", "3.0", "--reward-mode", "milestone_ante", "--growth-shaping", "0.03",
        "--money-coef", "0.1", "--expert-bc-coef", "0.05", "--expert-bc-steps", "50000000",
        "--expert-keys", ",".join(V3_EXPERT_KEYS),
        "--combo-file", str(ROOT / "logs" / "combos_verified.json"),
    ]
    plan = arms()
    picks = [a.strip() for a in args.arms.split(",") if a.strip()]
    summary: dict[str, dict] = {}

    for name in picks:
        extra = plan[name]
        run_dir = ROOT / "logs" / f"ablation_s1_{name}"
        if run_dir.exists():
            shutil.rmtree(run_dir)
        run_dir.mkdir(parents=True)
        cmd = [str(PY), "-m", "prnt.train", *common, *extra, "--run-dir", str(run_dir)]
        print(f"\n===== 臂 {name} =====", flush=True)
        print("  extra:", " ".join(extra), flush=True)
        t0 = time.perf_counter()
        p = subprocess.run(cmd, capture_output=True, text=True, cwd=str(PRNT))
        wall = time.perf_counter() - t0
        out = p.stdout + p.stderr
        (run_dir / "stdout.log").write_text(out[-200_000:], encoding="utf-8")
        lines = [ln for ln in out.splitlines() if ln.startswith("upd=")]
        if not lines:
            print(f"[{name}] 没跑起来：{out[-800:]}", flush=True)
            continue
        marks = {}
        for u in (40, 60, 80, 100, 120):
            hit = next((ln for ln in lines if re.match(rf"upd=\s*{u} ", ln)), None)
            if hit:
                m = re.search(r"ante=([\d.]+) rnd=([\d.]+) win=([\d.]+)%", hit)
                if m:
                    marks[u] = (float(m.group(1)), float(m.group(3)))
        summary[name] = {"wall_min": round(wall / 60, 1), "marks": marks, "last": lines[-1][:160]}
        print(f"[{name}] {wall / 60:.1f} 分钟  里程碑: "
              + "  ".join(f"upd{u}: ante={v[0]:.2f} win={v[1]:.1f}%" for u, v in marks.items()),
              flush=True)

    out_path = ROOT / "logs" / "ablation_s1_gap.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n== 汇总 ==", flush=True)
    print("%-10s %s" % ("臂", "  ".join(f"upd{u:<3d} ante/win" for u in (40, 60, 80, 100, 120))), flush=True)
    for name, s in summary.items():
        cells = "  ".join(
            f"{s['marks'][u][0]:.2f}/{s['marks'][u][1]:4.1f}%" if u in s["marks"] else "      —    "
            for u in (40, 60, 80, 100, 120)
        )
        print(f"{name:<10s} {cells}", flush=True)
    print(f"→ {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
