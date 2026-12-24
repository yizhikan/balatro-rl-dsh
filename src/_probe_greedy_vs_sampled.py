"""[诊断 · v3.2] 训练里 `train_win_rate≈11%`，eval 却是 4.5% —— 到底差在哪一环？

两种差异：① 权重（online vs EMA，已测：5.0% vs 4.5%，不是它）
          ② 动作选择（训练是采样、eval 是贪心）
这里在**同一批 DEV-500 种子上**，用同一个权重跑两遍：贪心 vs 采样。

- 若 采样 ≫ 贪心：策略的「众数动作」比「平均动作」差（分布多峰 / 头有偏），
  eval 用的是贪心 ⇒ 评估口径偏保守，但**真实可玩性也是贪心**（人不会按概率乱点）。
- 若 采样 ≈ 贪心：那训练 11% 与 eval 4.5% 的差来自**种子集**（TRAIN vs DEV）
  ⇒ 泛化差距，得看是不是在 TRAIN 上过拟合。

用法： python src/_probe_greedy_vs_sampled.py <ckpt> [局数]
"""
from __future__ import annotations

import subprocess
import sys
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
from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat  # noqa: E402
from prnt.seeds import SPLIT_MAP  # noqa: E402


def build(cfg: dict, weights: dict, device):
    m = BalatroEntityNet(ModelConfig(**cfg))
    load_state_dict_compat(m, {k.removeprefix("_orig_mod."): v for k, v in weights.items()})
    return m.to(device).eval()


def run(model, device, seeds: list[str], *, greedy: bool, stake: int = 8) -> tuple[float, float]:
    """照抄 `prnt.evaluate.evaluate_model` 的跑法（auto_reset=False、跑到全结束），
    只把 argmax 换成 multinomial —— 否则环境设置不一致，量出来的东西没法比。
    """
    n = len(seeds)
    env = FastBalatroVecEnv(n, back_keys=["b_red"], stakes=[stake], num_threads=8,
                            auto_reset=False)
    b = env.reset(seeds=seeds)
    finished = np.zeros(n, dtype=bool)
    won = np.zeros(n, dtype=bool)
    ante = np.ones(n, dtype=np.float32)
    guard = 0
    while not bool(finished.all()):
        guard += 1
        if guard > 5000:
            break
        act = np.zeros(n, dtype=np.int64)
        idx = np.flatnonzero(~finished)
        with torch.inference_mode():
            lg = model(
                torch.from_numpy(b.global_feats[idx]).to(device),
                torch.from_numpy(b.tok_valid[idx]).to(device),
                torch.from_numpy(b.tok_kind[idx]).to(device),
                torch.from_numpy(b.tok_center[idx]).to(device),
                torch.from_numpy(b.tok_slot[idx]).to(device),
                torch.from_numpy(b.tok_feats[idx]).to(device),
                torch.from_numpy(b.play_previews[idx]).to(device),
                torch.from_numpy(b.action_mask[idx]).to(device),
            )[0].float()
        if greedy:
            pick = lg.argmax(dim=-1).cpu().numpy()
        else:
            pick = torch.multinomial(torch.softmax(lg, dim=-1), 1).squeeze(-1).cpu().numpy()
        act[idx] = pick
        b = env.step(act)
        newly = (~finished) & (b.terminated | b.truncated)
        if bool(newly.any()):
            won[newly] = b.ep_won[newly]
            ante[newly] = b.ep_ante[newly]
            finished |= newly
    return float(won.mean()), float(ante.mean())


def main() -> int:
    ck = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "logs" / "ckpt_v31_s3.pt"
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    c = torch.load(ck, map_location="cpu", weights_only=False)
    m = build(c["model_config"], c["model"], device)
    print(f"检查点 {ck} step={int(c.get('global_step', -1)):,} update={c.get('update_idx')}")
    seeds = list(SPLIT_MAP["DEV-500"])[:limit]
    wg, ag = run(m, device, seeds, greedy=True)
    ws, as_ = run(m, device, seeds, greedy=False)
    print(f"  DEV-500 n={limit} 贪心:  win={100 * wg:5.2f}%  ante={ag:.2f}")
    print(f"  DEV-500 n={limit} 采样:  win={100 * ws:5.2f}%  ante={as_:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
