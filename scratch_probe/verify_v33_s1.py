"""[验证] 本地重跑一次「训练里那条 eval」：DEV-500 前 200 种子 × stake 1 × 贪心 × EMA，
看能不能复现日志里的 24.5%（49/200）。用法：python verify_v33_s1.py <ckpt> [stake] [n]"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "external" / "PRNT" / "src"))

import torch  # noqa: E402

from prnt.evaluate import evaluate_model  # noqa: E402
from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat  # noqa: E402


def main() -> int:
    ckpt = Path(sys.argv[1])
    stake = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 200
    batch_envs = int(sys.argv[4]) if len(sys.argv) > 4 else 32
    threads = int(sys.argv[5]) if len(sys.argv) > 5 else 8
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    print(f"ckpt={ckpt}  step={int(ck.get('global_step', -1)):,}  update={ck.get('update_idx')}")
    print(f"  model_config={{k: ck[k] for k in ('pool_max','sub_attn') if k in ck}}: "
          f"{ {k: ck[k] for k in ('pool_max', 'sub_attn') if k in ck} }")
    cfg = ModelConfig(**ck["model_config"])
    w = ck.get("ema") or ck.get("model")
    m = BalatroEntityNet(cfg)
    patched = load_state_dict_compat(m, {k.removeprefix("_orig_mod."): v for k, v in w.items()})
    m.to(dev).eval()
    if patched:
        print(f"  load_state_dict_compat 补了 {len(patched)} 个键")
    r = evaluate_model(m, split="DEV-500", limit=n, back="b_red", stake=stake,
                       batch_envs=batch_envs, num_threads=threads, device=dev)
    wins = sum(1 for x in r.outcomes if x)
    print(f"  DEV-500 n={r.n_seeds}  stake={stake}  greedy+EMA  "
          f"win={r.win_ci.format_pct()}  ({wins}/{r.n_seeds})  "
          f"mean_ante={r.mean_ante:.2f}  max_ante={r.max_ante}  rounds={r.mean_rounds:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
