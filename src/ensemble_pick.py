"""[v3] 集成挑最好：评测多个检查点（同协议同种子），按金注胜率挑最好的那个。

用法：
  python src/ensemble_pick.py --ckpt "v3/b_red/seed42/stage6/latest.pt" \
      --ckpt "v3/b_red/seed43/stage6/latest.pt" --ckpt "v3/b_red/seed44/stage6/latest.pt" \
      --seeds 400 --stake 8 --stakes 1,8 --out logs/ensemble_pick.json
或直接给 glob：
  python src/ensemble_pick.py --glob "runs/v3/b_red/seed*/stage6/latest.pt"
"""

from __future__ import annotations

import argparse
import glob
import json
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


def eval_model(path: Path, seeds: list[str], *, back: str, stake: int,
               device: torch.device, threads: int):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = BalatroEntityNet(ModelConfig(**ck["model_config"]))
    load_state_dict_compat(model, {k.removeprefix("_orig_mod."): v for k, v in ck["model"].items()})
    model.to(device).eval()
    wins = 0
    ante_sum = 0.0
    for off in range(0, len(seeds), 64):
        chunk = seeds[off : off + 64]
        k = len(chunk)
        env = FastBalatroVecEnv(num_envs=k, back_keys=[back], stakes=[stake],
                                num_threads=min(threads, k), auto_reset=False)
        batch = env.reset(seeds=chunk)
        fin = np.zeros(k, dtype=np.bool_)
        while not bool(fin.all()):
            act = np.flatnonzero(~fin)
            with torch.inference_mode():
                logits = model(
                    torch.from_numpy(batch.global_feats[act]).to(device),
                    torch.from_numpy(batch.tok_valid[act]).to(device),
                    torch.from_numpy(batch.tok_kind[act]).to(device),
                    torch.from_numpy(batch.tok_center[act]).to(device),
                    torch.from_numpy(batch.tok_slot[act]).to(device),
                    torch.from_numpy(batch.tok_feats[act]).to(device),
                    torch.from_numpy(batch.play_previews[act]).to(device),
                    torch.from_numpy(batch.action_mask[act]).to(device),
                    None,
                )[0]
            acts = np.zeros(k, dtype=np.int64)
            acts[act] = logits.argmax(dim=-1).cpu().numpy()
            batch = env.step(acts)
            newly = (~fin) & (batch.terminated | batch.truncated)
            if bool(newly.any()):
                wins += int(bool(batch.ep_won[newly].sum()))
                ante_sum += float(batch.ep_ante[newly].sum())
                fin |= newly
    n = len(seeds)
    return wins / max(1, n), ante_sum / max(1, n), int(ck.get("global_step", 0))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", action="append", default=[])
    ap.add_argument("--glob", default="")
    ap.add_argument("--split", default="FINAL-3000")
    ap.add_argument("--seeds", type=int, default=400)
    ap.add_argument("--back", default="b_red")
    ap.add_argument("--stake", type=int, default=8)
    ap.add_argument("--num-threads", type=int, default=12)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    paths = [Path(p) for p in args.ckpt]
    if args.glob:
        paths += [Path(p) for p in sorted(glob.glob(args.glob))]
    paths = [p for p in paths if p.exists()]
    if not paths:
        print("没有可评测的检查点")
        return 2

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = list(SPLIT_MAP[args.split])[: args.seeds]
    rows = []
    for p in paths:
        wr, ante, step = eval_model(p, seeds, back=args.back, stake=args.stake,
                                    device=device, threads=args.num_threads)
        rows.append({"path": str(p), "win_rate": wr, "mean_ante": ante, "step": step})
        print(f"  {p}  step={step:,}  金注胜率 {100 * wr:5.2f}%  ante {ante:.2f}", flush=True)

    best = max(rows, key=lambda r: (r["win_rate"], r["mean_ante"]))
    print(f"\n最好: {best['path']}  ({100 * best['win_rate']:.2f}%, ante {best['mean_ante']:.2f})")
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"rows": rows, "best": best}, indent=2), encoding="utf-8")
        print(f"写入 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
