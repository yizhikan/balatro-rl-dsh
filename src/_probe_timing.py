"""[诊断] 吞吐花在哪：env 步进（CPU/Rayon）vs 策略前向（GPU）vs 采样/搬运。

用法： python src/_probe_timing.py [env数=512] [线程=16] [迭代=30]
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PRNT_SRC = ROOT / "external" / "PRNT" / "src"
if str(PRNT_SRC) not in sys.path:
    sys.path.insert(0, str(PRNT_SRC))
_VENV_PY = ROOT / "external" / "PRNT" / ".venv" / "Scripts" / "python.exe"
if _VENV_PY.exists() and Path(_VENV_PY).resolve() != Path(sys.executable).resolve():
    raise SystemExit(subprocess.call([str(_VENV_PY), str(Path(__file__).resolve()), *sys.argv[1:]]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from prnt.env import FastBalatroVecEnv  # noqa: E402
from prnt.model import BalatroEntityNet, ModelConfig  # noqa: E402


def main() -> int:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 512
    th = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    iters = int(sys.argv[3]) if len(sys.argv) > 3 else 30
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = FastBalatroVecEnv(n, back_keys=["b_red"], stakes=[6, 7, 8, 8], num_threads=th)
    b = env.reset()
    m = BalatroEntityNet(ModelConfig(d_model=256, n_layers=4, n_heads=8, d_ff=1024, d_subset=64,
                                     value_min=-0.5, value_max=9.0)).to(dev).eval()

    acts = np.zeros(n, dtype=np.int64)
    t_env = t_fwd = t_samp = t_book = 0.0
    with torch.inference_mode():
        for i in range(iters):
            t0 = time.perf_counter()
            b = env.step(acts)
            t1 = time.perf_counter()
            g = torch.from_numpy(b.global_feats).to(dev, non_blocking=True)
            tv = torch.from_numpy(b.tok_valid).to(dev, non_blocking=True)
            tk = torch.from_numpy(b.tok_kind).to(dev, non_blocking=True)
            tc = torch.from_numpy(b.tok_center).to(dev, non_blocking=True)
            ts = torch.from_numpy(b.tok_slot).to(dev, non_blocking=True)
            tf = torch.from_numpy(b.tok_feats).to(dev, non_blocking=True)
            pr = torch.from_numpy(b.play_previews).to(dev, non_blocking=True)
            mk = torch.from_numpy(b.action_mask).to(dev, non_blocking=True)
            logits = m(g, tv, tk, tc, ts, tf, pr, mk, None)[0]
            t2 = time.perf_counter()
            lp = torch.log_softmax(logits, dim=-1)
            acts_t = torch.multinomial(lp.exp(), 1).squeeze(-1)
            al = lp.gather(-1, acts_t.unsqueeze(-1)).squeeze(-1)
            acts = acts_t.cpu().numpy().astype(np.int64)
            _ = al.cpu()
            t3 = time.perf_counter()
            t_env += t1 - t0
            t_fwd += t2 - t1
            t_samp += t3 - t2
            if i == 3:  # 跳过 warmup
                t_env = t_fwd = t_samp = t_book = 0.0
                t_base = time.perf_counter()

    tot = time.perf_counter() - t_base
    per = tot / max(1, iters - 4)
    print(f"env={n} threads={th} 迭代 {iters}（前 4 次 warmup 已剔除）")
    print(f"  每次 step 合计 {1000 * per:6.1f} ms  ⇒ 理论 {int(n * 128 / per):,} sps/update")
    print(f"    env.step（CPU/Rayon） {1000 * t_env / (iters - 4):6.1f} ms  {100 * t_env / (t_env + t_fwd + t_samp):4.1f}%")
    print(f"    forward（GPU，含 H2D）{1000 * t_fwd / (iters - 4):6.1f} ms  {100 * t_fwd / (t_env + t_fwd + t_samp):4.1f}%")
    print(f"    采样+logp+D2H        {1000 * t_samp / (iters - 4):6.1f} ms  {100 * t_samp / (t_env + t_fwd + t_samp):4.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
