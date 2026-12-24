"""[评测] 在**本地**跑 PRNT 同协议的「全 15 牌组 × 金注」评测（FINAL-3000，每牌组 200 局）。

模型只训过 b_red ⇒ 其余 14 个牌组是**零样本迁移**，正好看看它能不能跨牌组用。

用法： python src/_eval_all_decks.py [ckpt] [每牌组局数=200] [权重=ema|model] [局数上限=0 全部]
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

import torch  # noqa: E402

from prnt.evaluate import evaluate_model  # noqa: E402
from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat  # noqa: E402

DECKS = ["b_red", "b_blue", "b_yellow", "b_green", "b_black", "b_magic", "b_nebula",
         "b_ghost", "b_abandoned", "b_checkered", "b_zodiac", "b_painted", "b_anaglyph",
         "b_plasma", "b_erratic"]
# PRNT README 公布的金注逐牌组（对照）
PRNT_GOLD = {"b_yellow": 32.0, "b_blue": 29.0, "b_ghost": 25.0, "b_zodiac": 24.5,
             "b_green": 23.5, "b_magic": 20.5, "b_abandoned": 19.5, "b_checkered": 17.0,
             "b_nebula": 14.5, "b_red": 14.0, "b_erratic": 14.0, "b_anaglyph": 10.5,
             "b_painted": 9.0, "b_plasma": 7.0, "b_black": 5.0}


def main() -> int:
    ck = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "logs" / "ckpt_v32_s6_best.pt"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    which = sys.argv[3] if len(sys.argv) > 3 else "ema"
    decks = sys.argv[4].split(",") if len(sys.argv) > 4 else DECKS
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    c = torch.load(ck, map_location="cpu", weights_only=False)
    w = c.get(which) or c.get("model")
    m = BalatroEntityNet(ModelConfig(**c["model_config"]))
    load_state_dict_compat(m, {k.removeprefix("_orig_mod."): v for k, v in w.items()})
    m.to(dev).eval()
    print(f"ckpt={ck.name}  权重={which}  step={int(c.get('global_step', -1)):,}  "
          f"update={c.get('update_idx')}  device={dev}")
    print(f"协议：FINAL-3000 前 {n} 个种子 × 金注(S8) × 贪心；共 {len(decks)} 个牌组")
    print(f"{'牌组':<14}{'本模型':>10}{'PRNT':>8}   对比")
    t0 = time.perf_counter()
    acc: list[float] = []
    for d in decks:
        r = evaluate_model(m, split="FINAL-3000", limit=n, back=d, stake=8,
                           batch_envs=32, num_threads=8, device=dev)
        w_pct = 100.0 * r.win_ci.rate
        acc.append(w_pct)
        ref = PRNT_GOLD.get(d)
        diff = f"{w_pct - ref:+6.1f}pp" if ref is not None else "   —"
        print(f"{d:<14}{w_pct:>9.1f}%{ref if ref is not None else float('nan'):>8.1f}   {diff}"
              f"   (CI {100 * r.win_ci.low:.1f}–{100 * r.win_ci.high:.1f}, ante {r.mean_ante:.2f})",
              flush=True)
    print(f"\n{'平均':<14}{sum(acc) / len(acc):>9.1f}%{sum(PRNT_GOLD.values()) / 15:>8.1f}"
          f"   （15 牌组均值）")
    print(f"用时 {time.perf_counter() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
