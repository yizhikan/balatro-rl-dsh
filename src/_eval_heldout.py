"""[评测] 在**留出种子集**上量一个检查点：贪心 + EMA 权重（和训练里打印的 EVAL 同口径）。

用法： python src/_eval_heldout.py <ckpt> [split=FINAL-3000] [局数=400] [权重=ema|model]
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


def main() -> int:
    ck = Path(sys.argv[1])
    split = sys.argv[2] if len(sys.argv) > 2 else "FINAL-3000"
    limit = int(sys.argv[3]) if len(sys.argv) > 3 else 400
    which = sys.argv[4] if len(sys.argv) > 4 else "ema"
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    c = torch.load(ck, map_location="cpu", weights_only=False)
    w = c.get(which) or c.get("model")
    m = BalatroEntityNet(ModelConfig(**c["model_config"]))
    load_state_dict_compat(m, {k.removeprefix("_orig_mod."): v for k, v in w.items()})
    m.to(dev).eval()
    r = evaluate_model(m, split=split, limit=limit, back="b_red", stake=8,
                       batch_envs=64, num_threads=12, device=dev)
    print(f"{ck}  权重={which}  step={int(c.get('global_step', -1)):,} "
          f"update={c.get('update_idx')}")
    print(f"  {split} 金注 n={r.n_seeds}  胜率 {r.win_ci.format_pct()}  "
          f"mean_ante={r.mean_ante:.2f}  max_ante={r.max_ante}  rounds={r.mean_rounds:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
