"""把若干检查点放在**同一套冻结评测**下对比（v1 vs v2 同期效果）。

用 PRNT 的 `evaluate_model`（贪心、无搜索），固定 seed split、固定种子数，
这样不同阶段 / 不同版本之间的数字才可比。

用法（用 PRNT 的 venv python）:
  python src/compare_runs.py --split FINAL-3000 --seeds 200 --stakes 1,8 \
      --ckpt v1-S1=runs/stage1/latest.pt --ckpt v2-S1=runs/v2/b_red/stage1/latest.pt ...
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PRNT_SRC = ROOT / "external" / "PRNT" / "src"
if str(PRNT_SRC) not in sys.path:
    sys.path.insert(0, str(PRNT_SRC))

# torch / jackdaw 只装在 PRNT 的 venv 里 → 用错解释器就自动换过去
_VENV_PY = ROOT / "external" / "PRNT" / ".venv" / "Scripts" / "python.exe"
if _VENV_PY.exists() and Path(sys.executable).resolve() != _VENV_PY.resolve():
    raise SystemExit(subprocess.call([str(_VENV_PY), str(Path(__file__).resolve()), *sys.argv[1:]]))

import torch  # noqa: E402

from prnt.evaluate import evaluate_model  # noqa: E402
from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat  # noqa: E402


def load_model(path: Path, *, use_ema: bool, device: torch.device) -> BalatroEntityNet:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = BalatroEntityNet(ModelConfig(**ck["model_config"]))
    state = ck["ema"] if (use_ema and "ema" in ck) else ck["model"]
    cleaned = {k.removeprefix("_orig_mod."): v for k, v in state.items()}
    load_state_dict_compat(model, cleaned)
    return model.to(device).eval()


def main() -> int:
    ap = argparse.ArgumentParser(description="同协议冻结评测对比多个检查点")
    ap.add_argument("--ckpt", action="append", required=True, help="标签=路径")
    ap.add_argument("--split", default="FINAL-3000")
    ap.add_argument("--seeds", type=int, default=200)
    ap.add_argument("--stakes", default="1,8")
    ap.add_argument("--back", default="b_red")
    ap.add_argument("--batch-envs", type=int, default=128)
    ap.add_argument("--num-threads", type=int, default=12)
    ap.add_argument("--ema", action="store_true", help="用 EMA 权重（默认用原始 model 权重）")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stakes = [int(s) for s in args.stakes.split(",") if s.strip()]
    rows: list[dict] = []

    print(
        f"评测协议: split={args.split} decks={args.back} stakes={stakes} "
        f"seeds={args.seeds} weights={'ema' if args.ema else 'model'} 贪心无搜索",
        flush=True,
    )
    print(f"{'检查点':<12} {'step':>12}  " + "  ".join(f"S{s} 胜率      均值底注" for s in stakes), flush=True)

    for spec in args.ckpt:
        label, _, path_s = spec.partition("=")
        path = Path(path_s)
        if not path.exists():
            print(f"{label:<12} 缺失: {path}", flush=True)
            continue
        ck = torch.load(path, map_location="cpu", weights_only=False)
        step = int(ck.get("global_step", 0))
        model = load_model(path, use_ema=args.ema, device=device)
        cells = []
        for stake in stakes:
            t0 = time.perf_counter()
            res = evaluate_model(
                model,
                split=args.split,
                limit=args.seeds,
                back=args.back,
                stake=stake,
                batch_envs=min(args.batch_envs, args.seeds),
                num_threads=args.num_threads,
                device=device,
            )
            cells.append(
                f"{100 * res.win_ci.rate:5.1f}% ({res.win_ci.wins}/{res.n_seeds}) "
                f"ante={res.mean_ante:.2f} [{time.perf_counter() - t0:.0f}s]"
            )
            rows.append(
                {
                    "label": label,
                    "path": str(path),
                    "step": step,
                    "stake": stake,
                    "wins": res.win_ci.wins,
                    "n": res.n_seeds,
                    "win_rate": res.win_ci.rate,
                    "ci_low": res.win_ci.low,
                    "ci_high": res.win_ci.high,
                    "mean_ante": res.mean_ante,
                    "mean_rounds": res.mean_rounds,
                }
            )
        print(f"{label:<12} {step:>12,}  " + "  ".join(cells), flush=True)

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n写入 {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
