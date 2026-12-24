"""[诊断] 「重掷 Boss 可达性」的 reroll-practice 机制到底能不能触发？

训练日志里 `reroll_practice` 全程 = 0（S2–S5）。这里**复刻 train.py 的那套记账**
（run_snap / ante_snap / last_ante / construct_reroll_snapshot 的判据），用真 ckpt 驱动的
环境跑一段，看卡在哪一个条件上。

    python src/_probe_reroll_practice_block.py [--ckpt logs/ckpt_v3_s5_latest.pt] [--stake 8] [--steps 2500]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PRNT_SRC = ROOT / "external" / "PRNT" / "src"
if str(PRNT_SRC) not in sys.path:
    sys.path.insert(0, str(PRNT_SRC))
_VENV_PY = ROOT / "external" / "PRNT" / ".venv" / "Scripts" / "python.exe"
if _VENV_PY.exists() and Path(sys.executable).resolve() != _VENV_PY.resolve():
    raise SystemExit(subprocess.call([str(_VENV_PY), str(Path(__file__).resolve()), *sys.argv[1:]]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from prnt.env import FastBalatroVecEnv  # noqa: E402
from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat  # noqa: E402
from prnt.train import construct_reroll_snapshot  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=ROOT / "logs" / "ckpt_v3_s5_latest.pt")
    ap.add_argument("--stake", type=int, default=8)
    ap.add_argument("--envs", type=int, default=16)
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--min-ante", type=int, default=4)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = BalatroEntityNet(ModelConfig(**ck["model_config"]))
    load_state_dict_compat(
        model, {k.removeprefix("_orig_mod."): v for k, v in ck["model"].items()}
    )
    model.to(device).eval()

    n = args.envs
    env = FastBalatroVecEnv(
        num_envs=n, back_keys=["b_red"], stakes=[args.stake],
        num_threads=min(8, n), auto_reset=True,
    )
    batch = env.reset()

    run_snap: list[str | None] = [None] * n
    ante_snap: list[str | None] = [None] * n
    last_ante = np.zeros(n, dtype=np.int32)
    for i in range(n):
        last_ante[i] = int(round(float(batch.global_feats[i, 8]) * 8.0)) or 1
        run_snap[i] = env.snapshot_env(i)

    snap_phase_at_ante = Counter()
    run_ends = 0
    ends_ante_ok = 0
    ends_snap_src_absent = 0
    ends_construct_none = 0
    ends_would_fire = 0
    src_kind = Counter()
    phase_at_ante_increment = Counter()

    for _ in range(args.steps):
        with torch.inference_mode():
            logits = model(
                torch.from_numpy(batch.global_feats).to(device),
                torch.from_numpy(batch.tok_valid).to(device),
                torch.from_numpy(batch.tok_kind).to(device),
                torch.from_numpy(batch.tok_center).to(device),
                torch.from_numpy(batch.tok_slot).to(device),
                torch.from_numpy(batch.tok_feats).to(device),
                torch.from_numpy(batch.play_previews).to(device),
                torch.from_numpy(batch.action_mask).to(device),
                None,
            )[0]
        acts = logits.argmax(dim=-1).cpu().numpy().astype(np.int64)
        batch = env.step(acts)
        done = batch.terminated | batch.truncated

        for i in np.flatnonzero(done):
            i = int(i)
            run_ends += 1
            ok_ante = int(last_ante[i]) >= args.min_ante
            src = "ante_snap" if ante_snap[i] is not None else ("run_snap" if run_snap[i] else None)
            if ok_ante:
                ends_ante_ok += 1
            if src is None:
                ends_snap_src_absent += 1
                continue
            src_kind[src] += 1
            snap = ante_snap[i] if ante_snap[i] is not None else run_snap[i]
            out = construct_reroll_snapshot(snap, "bl_wall", money=10.0)
            if out is None:
                ends_construct_none += 1
            elif ok_ante:
                ends_would_fire += 1

        # 复刻 train.py 的快照采集
        antes_cur = np.rint(batch.global_feats[:, 8] * 8.0).astype(np.int32)
        phases = np.argmax(batch.global_feats[:, :7], axis=1)
        new_ante = (~done) & (antes_cur > last_ante)
        for i in np.flatnonzero(new_ante):
            i = int(i)
            phase_at_ante_increment[int(phases[i])] += 1
            ante_snap[i] = env.snapshot_env(i)
            snap_phase_at_ante[json.loads(ante_snap[i]).get("phase")] += 1
            last_ante[i] = int(antes_cur[i])
        for i in np.flatnonzero(done):
            i = int(i)
            run_snap[i] = env.snapshot_env(i)
            ante_snap[i] = run_snap[i]
            last_ante[i] = max(1, int(round(float(batch.global_feats[i, 8]) * 8.0)))

    print(f"ckpt={args.ckpt.name}  stake={args.stake}  envs={n}  steps={args.steps}")
    print(f"跑完的局数: {run_ends}")
    print(f"  其中「死时 ante ≥ {args.min_ante}」(这一档才有资格触发): {ends_ante_ok}"
          f" ({100 * ends_ante_ok / max(1, run_ends):.1f}%)")
    print(f"  snap_src 取到的是: {dict(src_kind)}   （都取不到: {ends_snap_src_absent}）")
    print(f"  construct_reroll_snapshot 返回 None 的次数: {ends_construct_none}"
          f"  ⇒ phase 不是 blind_select 被挡掉")
    print(f"  **真正会触发的次数**: {ends_would_fire}")
    print(f"\nante 变化那一刻的 phase 索引分布: {dict(phase_at_ante_increment)}"
          f"  (1=盲注选择? 见下)")
    print(f"ante_snap 里的 phase 字段: {dict(snap_phase_at_ante)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
