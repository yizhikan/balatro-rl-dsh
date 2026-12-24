"""[诊断] 同一个 checkpoint 的 **EMA 权重** vs **在线权重**，在同样种子上各评一遍。

为什么要看这个：v3.3d 是「从随机初始化 + 蒸馏」的短跑，策略在飞快变化，
而 `--ema-decay 0.9994`（每个 minibatch 一次）意味着 EMA 的有效窗口 ≈ 1155 个
优化器步 ≈ 72 个 update ≈ 4.7M 步 —— **训练内那个 eval 用的是严重滞后的权重**，
可能低估了当前策略的真实水平。这个脚本量一下差距到底多大。

用法： python scratch_probe/compare_ema_vs_online.py <ckpt> [stake=8] [n=100] [batch=4] [threads=4]
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "external" / "PRNT" / "src"))

import torch  # noqa: E402

from prnt.evaluate import evaluate_model  # noqa: E402
from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat  # noqa: E402


def run(ck: dict, which: str, *, stake: int, n: int, batch: int, threads: int, dev) -> None:
    cfg = ModelConfig(**ck["model_config"])
    w = ck.get(which)
    if not w:
        print(f"  [{which}] checkpoint 里没有这份权重")
        return
    m = BalatroEntityNet(cfg)
    load_state_dict_compat(m, {k.removeprefix("_orig_mod."): v for k, v in w.items()})
    m.to(dev).eval()
    r = evaluate_model(m, split="DEV-500", limit=n, back="b_red", stake=stake,
                       batch_envs=batch, num_threads=threads, device=dev)
    wins = sum(1 for x in r.outcomes if x)
    print(f"  [{which:5}] win={r.win_ci.format_pct()} ({wins}/{r.n_seeds}) "
          f"mean_ante={r.mean_ante:.2f} max_ante={r.max_ante} rounds={r.mean_rounds:.2f}",
          flush=True)
    del m
    torch.cuda.empty_cache()


def main() -> int:
    ckpt = Path(sys.argv[1])
    stake = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 100
    batch = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    threads = int(sys.argv[5]) if len(sys.argv) > 5 else 4
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    print(f"ckpt={ckpt.name}  step={int(ck.get('global_step', -1)):,}  upd={ck.get('update_idx')}  "
          f"stake={stake}  n={n}  batch={batch}")
    for which in ("ema", "model"):
        run(ck, which, stake=stake, n=n, batch=batch, threads=threads, dev=dev)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
