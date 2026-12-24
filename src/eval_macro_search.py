"""[评测] greedy vs greedy + macro 1 步前瞻（同种子配对 McNemar）。

用法：
  python src/eval_macro_search.py --ckpt runs/v2/b_red/stage6/best.pt --seeds 400 \
      --stake 8 --out logs/macro_search_eval.json
"""

from __future__ import annotations

import argparse
import json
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
from prnt.macro_search import MacroLookaheadAgent  # noqa: E402
from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat  # noqa: E402
from prnt.seeds import SPLIT_MAP  # noqa: E402


def _mcnemar(b_only: int, c_only: int) -> float:
    n = b_only + c_only
    if n == 0:
        return 1.0
    k = min(b_only, c_only)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def run_eval(model, seeds, *, back, stake, device, use_macro, threads, phases, min_ante,
             max_cands):
    agent = MacroLookaheadAgent(
        model, device=device, phases=tuple(phases), min_ante=min_ante,
        max_candidates=max_cands,
    ) if use_macro else None
    out = np.zeros(len(seeds), dtype=np.int8)
    ante_sum = 0.0
    rounds_sum = 0.0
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
            greedy = logits.argmax(dim=-1).cpu().numpy()
            acts = np.zeros(k, dtype=np.int64)
            acts[act] = greedy
            if agent is not None:
                probs_all = torch.softmax(logits, dim=-1).cpu().numpy()
                for local, ei in enumerate(act):
                    ei = int(ei)
                    acts[ei] = agent.select_action(
                        env, batch, ei, int(greedy[local]), probs_all[local]
                    )
            batch = env.step(acts)
            newly = (~fin) & (batch.terminated | batch.truncated)
            if bool(newly.any()):
                for e in np.flatnonzero(newly):
                    out[off + int(e)] = int(bool(batch.ep_won[e]))
                    ante_sum += float(batch.ep_ante[e])
                    rounds_sum += float(batch.ep_rounds[e])
                fin |= newly
    extra = {}
    if agent is not None:
        extra = {"searches": agent.searches, "overrides": agent.overrides}
    return out, ante_sum / len(seeds), rounds_sum / len(seeds), extra


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--split", default="FINAL-3000")
    ap.add_argument("--seeds", type=int, default=400)
    ap.add_argument("--back", default="b_red")
    ap.add_argument("--stake", type=int, default=8)
    ap.add_argument("--phases", default="0,3,4")
    ap.add_argument("--min-ante", type=int, default=1)
    ap.add_argument("--max-candidates", type=int, default=12)
    ap.add_argument("--num-threads", type=int, default=12)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = BalatroEntityNet(ModelConfig(**ck["model_config"]))
    load_state_dict_compat(model, {k.removeprefix("_orig_mod."): v for k, v in ck["model"].items()})
    model.to(device).eval()

    seeds = list(SPLIT_MAP[args.split])[: args.seeds]
    phases = tuple(int(x) for x in args.phases.split(",") if x.strip())

    g_o, g_ante, g_rounds, _ = run_eval(
        model, seeds, back=args.back, stake=args.stake, device=device, use_macro=False,
        threads=args.num_threads, phases=phases, min_ante=args.min_ante,
        max_cands=args.max_candidates,
    )
    print(f"greedy           : {100 * g_o.mean():5.2f}% ({int(g_o.sum())}/{len(seeds)})  "
          f"ante={g_ante:.2f} rounds={g_rounds:.2f}", flush=True)
    m_o, m_ante, m_rounds, extra = run_eval(
        model, seeds, back=args.back, stake=args.stake, device=device, use_macro=True,
        threads=args.num_threads, phases=phases, min_ante=args.min_ante,
        max_cands=args.max_candidates,
    )
    print(f"macro-lookahead  : {100 * m_o.mean():5.2f}% ({int(m_o.sum())}/{len(seeds)})  "
          f"ante={m_ante:.2f} rounds={m_rounds:.2f}  {extra}", flush=True)
    b_only = int(((m_o == 1) & (g_o == 0)).sum())
    c_only = int(((g_o == 1) & (m_o == 0)).sum())
    p = _mcnemar(b_only, c_only)
    print(f"paired McNemar: delta={100 * (m_o.mean() - g_o.mean()):+.2f}pp  "
          f"b={b_only} c={c_only}  p={p:.4f}", flush=True)

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({
            "ckpt": str(args.ckpt), "split": args.split, "seeds": len(seeds),
            "stake": args.stake, "phases": phases, "min_ante": args.min_ante,
            "greedy": {"wins": int(g_o.sum()), "rate": float(g_o.mean())},
            "macro": {"wins": int(m_o.sum()), "rate": float(m_o.mean()), **extra},
            "mcnemar": {"b": b_only, "c": c_only, "p": p},
        }, indent=2), encoding="utf-8")
        print(f"写入 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
