"""Phase 0 · 复盘与「同种子重走」工具。

用法（在 balatro-rl 目录、用 PRNT 的 venv python）:
  # 1) 回放一条记录（看清它每一步做了什么）
  python src\\replay_game.py <records.jsonl> --index 0 --checkpoint runs\\stage6\\latest.pt

  # 2) 同种子重走：在第 T 步换成一个替代动作，然后模型贪心续走到底
  python src\\replay_game.py <records.jsonl> --index 0 --checkpoint runs\\stage6\\latest.pt \
      --branch 120 --topk 5          # 在该步试 top-5 候选（排除原动作）

  # 3) 或指定替代动作
  python src\\replay_game.py <records.jsonl> --index 0 --branch 120 --alt 342 --alt 987
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from prnt.env import FastBalatroVecEnv
from prnt.model import BalatroEntityNet, ModelConfig, load_state_dict_compat
from prnt.replay import describe_action
from prnt.seeds import SPLIT_ALIASES, SPLIT_MAP


def load_model(ckpt: Path, device: torch.device, use_ema: bool = True) -> BalatroEntityNet:
    c = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**c["model_config"])
    m = BalatroEntityNet(cfg).to(device)
    st = c["ema"] if (use_ema and "ema" in c) else c["model"]
    load_state_dict_compat(m, {k.removeprefix("_orig_mod."): v for k, v in st.items()})
    m.eval()
    return m


def make_env(back: str, stake: int) -> FastBalatroVecEnv:
    return FastBalatroVecEnv(
        num_envs=1, back_keys=[back], stakes=[stake], num_threads=1, auto_reset=False
    )


def pick_logits(model, batch, dev):
    g = torch.from_numpy(batch.global_feats).to(dev)
    tv = torch.from_numpy(batch.tok_valid).to(dev)
    tk = torch.from_numpy(batch.tok_kind).to(dev)
    tc = torch.from_numpy(batch.tok_center).to(dev)
    ts = torch.from_numpy(batch.tok_slot).to(dev)
    tf = torch.from_numpy(batch.tok_feats).to(dev)
    pr = torch.from_numpy(batch.play_previews).to(dev)
    mk = torch.from_numpy(batch.action_mask).to(dev)
    return model(g, tv, tk, tc, ts, tf, pr, mk)[0][0]


def phase_name(batch) -> str:
    g = batch.global_feats[0]
    names = ["blind_select", "selecting_hand", "round_eval", "shop"]
    i = int(np.argmax(g[:4]))
    return names[i] if i < len(names) else "?"


def replay_record(rec: dict, checkpoint: Path | None) -> None:
    """逐步回放一条记录。"""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(checkpoint, dev) if checkpoint else None
    env = make_env(rec["back"], rec["stake"])
    batch = env.reset(seeds=[rec["seed"]])
    print(f"回放 seed={rec['seed']} ({rec['back']}, stake {rec['stake']}) "
          f"局数={rec['n_steps']} 步 结果: won={rec['won']} ante={rec['final_ante']}")
    for t, aid in enumerate(rec["actions"]):
        snap = json.loads(env.snapshot_env(0))
        d = describe_action(aid, snap, batch.play_previews[0])
        g = batch.global_feats[0]
        ante = g[8] * 8.0
        money = float(np.round(g[15], 1))
        print(f"  t={t:4d} [{phase_name(batch):13s}] ante={ante:.0f} money={money:5.1f} "
              f"action={aid:4d} {d.get('label','?')}")
        batch = env.step(np.array([aid]))
    print(f"结束: terminated={bool(batch.terminated[0])} won={bool(batch.ep_won[0])} "
          f"ante={float(batch.ep_ante[0]):.1f}")


def greedy_rollout(env, batch, model, dev, max_steps: int = 3000):
    """从当前状态贪心走到底，返回 (won, ante, steps)。"""
    n = 0
    while n < max_steps:
        if bool(batch.terminated[0]) or bool(batch.truncated[0]):
            break
        logits = pick_logits(model, batch, dev)
        aid = int(logits.argmax().item())
        batch = env.step(np.array([aid]))
        n += 1
    return bool(batch.ep_won[0]), float(batch.ep_ante[0]), n


NON_DECISION_KINDS = {"order", "cashout", "target"}


def branch(rec: dict, checkpoint: Path, step: int, alt_actions: list[int], topk: int,
           meaningful: bool = True) -> None:
    """同种子重走：重放到 `step`，换成替代动作，然后贪心续走到底。"""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(checkpoint, dev)
    base_won, base_ante, base_steps = rec["won"], rec["final_ante"], rec["n_steps"]
    print(f"原局: seed={rec['seed']} won={base_won} ante={base_ante} steps={base_steps}")
    if step >= len(rec["actions"]):
        raise SystemExit(f"--branch {step} 超出该局步数 {len(rec['actions'])}")

    # 先重放前缀，拿到该步的候选动作
    env = make_env(rec["back"], rec["stake"])
    batch = env.reset(seeds=[rec["seed"]])
    for k in range(step):
        batch = env.step(np.array([rec["actions"][k]]))
    snap = json.loads(env.snapshot_env(0))
    mask = batch.action_mask[0].copy()
    orig = rec["actions"][step]

    candidates = list(alt_actions)
    if not candidates and topk > 0:
        logits = pick_logits(model, batch, dev).detach().cpu().numpy()
        logits = np.where(mask, logits, -1e9)
        order = np.argsort(-logits)
        for aid in order:
            aid = int(aid)
            if aid == orig:
                continue
            if meaningful:
                k = describe_action(aid, snap, None).get("kind", "?")
                if k in NON_DECISION_KINDS:
                    continue
            candidates.append(aid)
            if len(candidates) >= topk:
                break
    if not candidates:
        raise SystemExit("没有可试的替代动作（--alt 或 --topk）")

    orig_desc = describe_action(orig, snap, batch.play_previews[0])
    print(f"第 {step} 步原动作={orig} [{orig_desc.get('kind')}] {orig_desc.get('label')}")
    print(f"试 {len(candidates)} 个替代动作：")
    for aid in candidates:
        env2 = make_env(rec["back"], rec["stake"])
        b2 = env2.reset(seeds=[rec["seed"]])
        for k in range(step):
            b2 = env2.step(np.array([rec["actions"][k]]))
        b2 = env2.step(np.array([aid]))
        won, ante, steps = greedy_rollout(env2, b2, model, dev)
        label = describe_action(aid, snap, None).get("label", "?")
        print(f"  alt={aid:4d} {str(label):44s} -> won={won} ante={ante:.1f} steps={steps}")


SCAN_KINDS = {"play", "discard", "shop", "pack", "blind"}


def scan(
    rec: dict,
    checkpoint: Path,
    *,
    topk: int = 2,
    max_points: int = 40,
    stride: int = 1,
    meaningful: bool = True,
) -> None:
    """固定种子自动多试：走一遍整局，在每个有意义的决策点试 top-k 替代动作，各重走到底。

    找出「哪一步换一下就能翻盘」—— 这就是失败复盘/同种子重走的自动化版本。
    """
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(checkpoint, dev)
    print(f"扫描 seed={rec['seed']}（原局 won={rec['won']} ante={rec['final_ante']} "
          f"steps={rec['n_steps']}）")

    env = make_env(rec["back"], rec["stake"])
    batch = env.reset(seeds=[rec["seed"]])
    plan: list[tuple[int, int, list[int]]] = []
    for t, aid in enumerate(rec["actions"]):
        snap = json.loads(env.snapshot_env(0))
        kind = describe_action(aid, snap, None).get("kind")
        if kind in SCAN_KINDS and (t % stride == 0) and len(plan) < max_points:
            logits = pick_logits(model, batch, dev).detach().cpu().numpy()
            mask = batch.action_mask[0]
            logits = np.where(mask, logits, -1e9)
            order = np.argsort(-logits)
            alts: list[int] = []
            for a in order:
                a = int(a)
                if a == aid:
                    continue
                if meaningful and describe_action(a, snap, None).get("kind") in NON_DECISION_KINDS:
                    continue
                alts.append(a)
                if len(alts) >= topk:
                    break
            if alts:
                plan.append((t, aid, alts))
        batch = env.step(np.array([aid]))
        if bool(batch.terminated[0]):
            break

    print(f"扫描 {len(plan)} 个决策点 × top-{topk}（共 {len(plan) * topk} 次替代尝试）")
    wins = 0
    tried = 0
    for t, orig, alts in plan:
        for alt in alts:
            tried += 1
            env2 = make_env(rec["back"], rec["stake"])
            b2 = env2.reset(seeds=[rec["seed"]])
            for k in range(t):
                b2 = env2.step(np.array([rec["actions"][k]]))
            snap2 = json.loads(env2.snapshot_env(0))
            b2 = env2.step(np.array([alt]))
            won, ante, steps = greedy_rollout(env2, b2, model, dev)
            if won:
                wins += 1
                label = describe_action(alt, snap2, None).get("label", "?")
                print(f"  ✅ t={t:4d} alt={alt:4d} {str(label):44s} -> won ante={ante:.1f} steps={steps}")
        if tried and tried % 10 == 0:
            print(f"    已试 {tried} 个替代，能翻盘 {wins}", flush=True)
    print(f"\n扫描完成: {tried} 个替代动作，{wins} 个能翻盘（同种子）")


def main() -> None:
    p = argparse.ArgumentParser(description="复盘 / 同种子重走")
    p.add_argument("records", type=Path)
    p.add_argument("--index", type=int, default=None)
    p.add_argument("--seed", default=None)
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--branch", type=int, default=None, help="在该步改成替代动作")
    p.add_argument("--alt", type=int, action="append", default=[], help="指定替代动作（可多次）")
    p.add_argument("--topk", type=int, default=0, help="用模型 top-k 候选作为替代动作")
    p.add_argument("--include-order", action="store_true",
                   help="top-k 里也包含排序/换位类自由动作（默认排除）")
    p.add_argument("--scan", action="store_true",
                   help="自动扫描整局的决策点，每个点试 top-k 个替代动作（同种子重走到底）")
    p.add_argument("--scan-topk", type=int, default=2, help="每个决策点试几个替代")
    p.add_argument("--scan-max", type=int, default=40, help="最多扫描多少个决策点")
    p.add_argument("--max-steps", type=int, default=3000)
    args = p.parse_args()

    records = [json.loads(l) for l in args.records.read_text(encoding="utf-8").splitlines() if l.strip()]
    rec = None
    if args.seed:
        rec = next((r for r in records if r["seed"] == args.seed), None)
    elif args.index is not None:
        rec = records[args.index] if 0 <= args.index < len(records) else None
    else:
        rec = records[0]
    if rec is None:
        raise SystemExit(f"在 {args.records} 里找不到指定记录（共 {len(records)} 条）")

    if args.scan:
        if not args.checkpoint:
            raise SystemExit("--scan 需要 --checkpoint")
        scan(rec, args.checkpoint, topk=args.scan_topk, max_points=args.scan_max,
             meaningful=not args.include_order)
    elif args.branch is not None:
        if not args.checkpoint:
            raise SystemExit("--branch 需要 --checkpoint")
        branch(rec, args.checkpoint, args.branch, args.alt, args.topk,
               meaningful=not args.include_order)
    else:
        replay_record(rec, args.checkpoint)


if __name__ == "__main__":
    main()
