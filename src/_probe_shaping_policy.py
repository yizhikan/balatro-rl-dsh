"""[诊断] 用**训练过的策略**量 `--growth-shaping 0.03` 的实际量级。

两份完全相同的 env（同种子），一份 k=0.03 一份 k=0，喂**同一串动作**（由 k=0.03 那侧贪心选出），
逐局对比 reward：差值就是 PBRS shaping。看它相对「过盲注 +0.10」有多大。"""
from __future__ import annotations

import subprocess
import sys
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
from prnt.seeds import SPLIT_MAP  # noqa: E402


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=ROOT / "runs" / "v2" / "b_red" / "stage6" / "best.pt")
    ap.add_argument("--seeds", type=int, default=16)
    ap.add_argument("--stake", type=int, default=8)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--k", type=float, default=0.03)
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = BalatroEntityNet(ModelConfig(**ck["model_config"]))
    load_state_dict_compat(model, {k.removeprefix("_orig_mod."): v for k, v in ck["model"].items()})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    seeds = list(SPLIT_MAP["FINAL-3000"])[: args.seeds]
    n = len(seeds)

    def make(k: float):
        e = FastBalatroVecEnv(n, back_keys=["b_red"], stakes=[args.stake], seed=7, num_threads=4,
                              auto_reset=True, growth_shaping=k, reward_mode="milestone_ante")
        return e, e.reset(seeds=seeds)

    e_s, b_s = make(args.k)
    e_p, b_p = make(0.0)

    tot_s = np.zeros(n)
    tot_p = np.zeros(n)
    ep_s: list[float] = []
    ep_p: list[float] = []
    cur_s = np.zeros(n)
    cur_p = np.zeros(n)
    abs_steps: list[float] = []

    for _ in range(args.steps):
        with torch.inference_mode():
            logits = model(
                torch.from_numpy(b_s.global_feats).to(device),
                torch.from_numpy(b_s.tok_valid).to(device),
                torch.from_numpy(b_s.tok_kind).to(device),
                torch.from_numpy(b_s.tok_center).to(device),
                torch.from_numpy(b_s.tok_slot).to(device),
                torch.from_numpy(b_s.tok_feats).to(device),
                torch.from_numpy(b_s.play_previews).to(device),
                torch.from_numpy(b_s.action_mask).to(device),
                None,
            )[0]
        acts = logits.argmax(dim=-1).cpu().numpy()
        b_s = e_s.step(acts)
        b_p = e_p.step(acts)
        rs, rp = b_s.rewards.astype(np.float64), b_p.rewards.astype(np.float64)
        tot_s += rs
        tot_p += rp
        cur_s += rs
        cur_p += rp
        abs_steps.append(float(np.abs(rs - rp).mean()))
        done = b_s.terminated | b_s.truncated
        for i in np.flatnonzero(done):
            ep_s.append(float(cur_s[i]))
            ep_p.append(float(cur_p[i]))
            cur_s[i] = 0.0
            cur_p[i] = 0.0

    sh = tot_s - tot_p
    print(f"策略 = {args.ckpt}    金注 / {n} 局 / {args.steps} 步")
    print(f"  总回报  shaped={tot_s.mean():+.3f}  plain={tot_p.mean():+.3f}")
    print(f"  shaping 净额 mean={sh.mean():+.4f}（理论应≈0，逐局归零）")
    print(f"  每步 |shaping| 均值 = {np.mean(abs_steps):.4f}"
          f"（对比：过一次盲注 +0.10，Boss +0.25，通关 +4.0）")
    if ep_s:
        import statistics as st
        print(f"  完成的 {len(ep_s)} 局里，整局 shaping 的标准差 = {st.pstdev([a - b for a, b in zip(ep_s, ep_p)]):.4f}")
        print(f"  单局 shaping 绝对值 均值 = {np.mean([abs(a - b) for a, b in zip(ep_s, ep_p)]):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
