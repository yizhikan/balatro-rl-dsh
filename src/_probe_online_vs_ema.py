"""[诊断 · v3.2] 训练里的「win 11%」和 eval 的「4.4%」对不上，是 EMA lag 吗？

训练里的 `train_win_rate` 是**在线权重 + 采样动作**；eval 是 **EMA 权重 + 贪心**。
把这两种差异拆开量：
  ① online + greedy
  ② ema    + greedy   （= 训练里打印的 EVAL 那条）
如果 ① 明显 ≫ ②，就是 EMA 跟不上在线策略（那要把 eval 改成看两者，或把 ema-decay 减小）。

用法： python src/_probe_online_vs_ema.py <ckpt> [eval局数]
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

import torch  # noqa: E402

from prnt.evaluate import evaluate_model  # noqa: E402
from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat  # noqa: E402


def build(cfg: dict, weights: dict) -> BalatroEntityNet:
    m = BalatroEntityNet(ModelConfig(**cfg))
    load_state_dict_compat(m, {k.removeprefix("_orig_mod."): v for k, v in weights.items()})
    return m


def main() -> int:
    ck = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "logs" / "ckpt_v31_s3.pt"
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    c = torch.load(ck, map_location="cpu", weights_only=False)
    cfg = c["model_config"]
    print(f"检查点 {ck.name}: step={int(c.get('global_step', -1)):,} update={c.get('update_idx')} "
          f"best_wr={c.get('best_win_rate')}")

    for tag in ("model", "ema"):
        w = c.get(tag)
        if not isinstance(w, dict):
            print(f"  {tag}: 检查点里没有这份权重")
            continue
        m = build(cfg, w).to(device).eval()
        r = evaluate_model(m, split="DEV-500", limit=limit, back="b_red", stake=8,
                           batch_envs=32, num_threads=8, device=device)
        print(f"  {tag:<6} greedy  DEV-500 n={r.n_seeds} "
              f"win={r.win_ci.format_pct()} mean_ante={r.mean_ante:.2f} "
              f"rounds={r.mean_rounds:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
