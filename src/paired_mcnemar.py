"""[诊断] 两个检查点在**同一批种子**上的配对比较（McNemar）：v1 vs v2 最终版。

用法： python src/paired_mcnemar.py --a runs/stage6/latest.pt --b runs/v2/b_red/stage6/latest.pt
"""

from __future__ import annotations

import argparse
import math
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


def _load(path: Path, device: torch.device) -> BalatroEntityNet:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = BalatroEntityNet(ModelConfig(**ck["model_config"]))
    load_state_dict_compat(m, {k.removeprefix("_orig_mod."): v for k, v in ck["model"].items()})
    return m.to(device).eval()


def _outcomes(model: BalatroEntityNet, seeds: list[str], *, back: str, stake: int,
              device: torch.device, num_threads: int) -> np.ndarray:
    out = np.zeros(len(seeds), dtype=np.int8)
    for off in range(0, len(seeds), 64):
        chunk = seeds[off : off + 64]
        k = len(chunk)
        env = FastBalatroVecEnv(num_envs=k, back_keys=[back], stakes=[stake],
                                num_threads=min(num_threads, k), auto_reset=False)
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
            for e in np.flatnonzero(newly):
                out[off + int(e)] = int(bool(batch.ep_won[e]))
            fin |= newly
    return out


def mcnemar_p(b_only: int, c_only: int) -> float:
    n = b_only + c_only
    if n == 0:
        return 1.0
    k = min(b_only, c_only)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", type=Path, required=True)
    ap.add_argument("--b", type=Path, required=True)
    ap.add_argument("--split", default="FINAL-3000")
    ap.add_argument("--seeds", type=int, default=400)
    ap.add_argument("--back", default="b_red")
    ap.add_argument("--stakes", default="1,8")
    ap.add_argument("--num-threads", type=int, default=12)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = list(SPLIT_MAP[args.split])[: args.seeds]
    ma = _load(args.a, device)
    mb = _load(args.b, device)
    for stake in [int(s) for s in args.stakes.split(",") if s.strip()]:
        oa = _outcomes(ma, seeds, back=args.back, stake=stake, device=device,
                       num_threads=args.num_threads)
        ob = _outcomes(mb, seeds, back=args.back, stake=stake, device=device,
                       num_threads=args.num_threads)
        b_only = int(((ob == 1) & (oa == 0)).sum())  # a 输 b 赢
        a_only = int(((oa == 1) & (ob == 0)).sum())
        p = mcnemar_p(b_only, a_only)
        print(f"S{stake}: A={100*oa.mean():5.2f}% ({int(oa.sum())}/{len(seeds)})  "
              f"B={100*ob.mean():5.2f}% ({int(ob.sum())}/{len(seeds)})  "
              f"delta={100*(ob.mean()-oa.mean()):+5.2f}pp  b={b_only} c={a_only}  p={p:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
