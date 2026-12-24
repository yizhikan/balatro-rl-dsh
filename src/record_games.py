"""Phase 0 · 记录每局（seed + 动作序列 + 结果），用于失败复盘与「同种子重走」。

用法（在 balatro-rl 目录、用 PRNT 的 venv python）:
    python src\\record_games.py <checkpoint> --split dev --limit 32 --back b_red --stake 1 \
        --out runs\\records\\<name>.jsonl

输出一行一局：
    {"idx":0,"seed":"7AMAID6H","back":"b_red","stake":1,"won":false,
     "final_ante":5.0,"rounds":13.2,"n_steps":421,"actions":[1274,342,...]}
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from prnt.env import FastBalatroVecEnv
from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat
from prnt.seeds import SPLIT_ALIASES, SPLIT_MAP


def load_model(ckpt_path: Path, device: torch.device, use_ema: bool = True) -> BalatroEntityNet:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ckpt["model_config"])
    model = BalatroEntityNet(cfg).to(device)
    state = ckpt["ema"] if (use_ema and "ema" in ckpt) else ckpt["model"]
    load_state_dict_compat(model, {k.removeprefix("_orig_mod."): v for k, v in state.items()})
    model.eval()
    return model


@torch.inference_mode()
def main() -> None:
    p = argparse.ArgumentParser(description="记录评估局的 seed + 动作序列（复盘用）")
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--split", default="dev")
    p.add_argument("--limit", type=int, default=32)
    p.add_argument("--back", default="b_red")
    p.add_argument("--stake", type=int, default=1)
    p.add_argument("--batch-envs", type=int, default=32)
    p.add_argument("--num-threads", type=int, default=8)
    p.add_argument("--no-ema", action="store_true")
    p.add_argument("--device", default=None)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    split = SPLIT_ALIASES.get(args.split, args.split)
    seeds = list(SPLIT_MAP[split][: args.limit])
    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = load_model(args.checkpoint, dev, use_ema=not args.no_ema)
    total = len(seeds)
    out_path = args.out or (args.checkpoint.parent / "records" / f"{Path(args.checkpoint).stem}.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    wins = 0
    with out_path.open("w", encoding="utf-8") as fh:
        offset = 0
        while offset < total:
            chunk = seeds[offset : offset + args.batch_envs]
            k = len(chunk)
            env = FastBalatroVecEnv(
                num_envs=k, back_keys=[args.back], stakes=[args.stake],
                num_threads=min(args.num_threads, k), auto_reset=False,
            )
            batch = env.reset(seeds=chunk)
            acts: list[list[int]] = [[] for _ in range(k)]
            finished = np.zeros(k, dtype=np.bool_)
            won = np.zeros(k, dtype=np.bool_)
            ante = np.ones(k, dtype=np.float32)
            rounds = np.zeros(k, dtype=np.float32)

            while not bool(finished.all()):
                active = np.flatnonzero(~finished)
                g = torch.from_numpy(batch.global_feats[active]).to(dev, non_blocking=True)
                tv = torch.from_numpy(batch.tok_valid[active]).to(dev, non_blocking=True)
                tk = torch.from_numpy(batch.tok_kind[active]).to(dev, non_blocking=True)
                tc = torch.from_numpy(batch.tok_center[active]).to(dev, non_blocking=True)
                ts = torch.from_numpy(batch.tok_slot[active]).to(dev, non_blocking=True)
                tf = torch.from_numpy(batch.tok_feats[active]).to(dev, non_blocking=True)
                pr = torch.from_numpy(batch.play_previews[active]).to(dev, non_blocking=True)
                mk = torch.from_numpy(batch.action_mask[active]).to(dev, non_blocking=True)
                logits, *_ = model(g, tv, tk, tc, ts, tf, pr, mk)
                greedy = logits.argmax(dim=-1).cpu().numpy()
                actions = np.zeros(k, dtype=np.int64)
                actions[active] = greedy
                for i in active:
                    acts[int(i)].append(int(actions[i]))
                batch = env.step(actions)
                newly = (~finished) & (batch.terminated | batch.truncated)
                if bool(newly.any()):
                    won[newly] = batch.ep_won[newly]
                    ante[newly] = batch.ep_ante[newly]
                    rounds[newly] = batch.ep_rounds[newly]
                    finished |= newly

            for i in range(k):
                rec = {
                    "idx": offset + i,
                    "seed": chunk[i],
                    "back": args.back,
                    "stake": args.stake,
                    "won": bool(won[i]),
                    "final_ante": float(ante[i]),
                    "rounds": float(rounds[i]),
                    "n_steps": len(acts[i]),
                    "actions": acts[i],
                }
                fh.write(json.dumps(rec) + "\n")
                wins += int(bool(won[i]))
            offset += k
            print(f"  {offset}/{total} 局  已赢 {wins}  ({time.perf_counter()-t0:.0f}s)", flush=True)

    dt = time.perf_counter() - t0
    print(f"\n记录完成: {total} 局, 赢 {wins} ({100*wins/total:.1f}%), 用时 {dt:.0f}s")
    print(f"文件: {out_path}")


if __name__ == "__main__":
    main()
