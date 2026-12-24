"""[诊断] 高分余量奖励把「整局总回报」抬了多少？会不会顶爆 HL-Gauss 的值域 v_max=9.0。

用 v3 的 S5 ckpt 在金注跑，同一套动作分布下比较 `--score-margin-coef 0` 与 `0.05` 的整局总回报。
"""
from __future__ import annotations

import sys
import subprocess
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


def run(coef: float, model, device, seeds) -> tuple[float, float, int]:
    env = FastBalatroVecEnv(32, back_keys=["b_red"], stakes=[8], seed=7, num_threads=8,
                            auto_reset=True, reward_mode="milestone_ante",
                            score_margin_coef=coef)
    b = env.reset(seeds=seeds[:32])
    tot = np.zeros(32, dtype=np.float64)
    rets = []
    wins = 0
    for _ in range(1500):
        with torch.inference_mode():
            logits = model(
                torch.from_numpy(b.global_feats).to(device),
                torch.from_numpy(b.tok_valid).to(device),
                torch.from_numpy(b.tok_kind).to(device),
                torch.from_numpy(b.tok_center).to(device),
                torch.from_numpy(b.tok_slot).to(device),
                torch.from_numpy(b.tok_feats).to(device),
                torch.from_numpy(b.play_previews).to(device),
                torch.from_numpy(b.action_mask).to(device),
                None,
            )[0]
        acts = logits.argmax(dim=-1).cpu().numpy().astype(np.int64)
        b = env.step(acts)
        tot += b.rewards.astype(np.float64)
        done = b.terminated | b.truncated
        for i in np.flatnonzero(done):
            rets.append(tot[int(i)])
            if bool(b.ep_won[int(i)]):
                wins += 1
            tot[int(i)] = 0.0
        if len(rets) >= 240:
            break
    return float(np.mean(rets)), float(np.max(rets)), wins


def main() -> int:
    ck = torch.load(ROOT / "logs" / "ckpt_v3_s5_latest.pt", map_location="cpu", weights_only=False)
    model = BalatroEntityNet(ModelConfig(**ck["model_config"]))
    load_state_dict_compat(model, {k.removeprefix("_orig_mod."): v for k, v in ck["model"].items()})
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    seeds = list(SPLIT_MAP["FINAL-3000"])[:64]
    for coef in (0.0, 0.05):
        mean, mx, wins = run(coef, model, device, seeds)
        print(f"score_margin_coef={coef}: 整局总回报 均值 {mean:.2f}  最大 {mx:.2f}  胜局 {wins}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
