"""[诊断] 模型会不会「按 Boss 机制调整打法」——拿 The Needle（只准出 1 手）当探针：

  Needle 关里正常打法是「把手里的弃牌全用来凑最强一手，再打出去」。
  这里量：遇到 Needle 时，**出牌前用了多少次弃牌**、有没有把弃牌用光、这关的通过率。

    python src/_probe_needle_boss.py --ckpt logs/ckpt_v3_s5_latest.pt --seeds 200
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import defaultdict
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

G_NEEDLE = 250  # bl_needle 规则 flag
ACT_DISCARD_START = 637
ACT_DISCARD_END = 1274
ACT_PLAY_END = 637


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--seeds", type=int, default=200)
    ap.add_argument("--stake", type=int, default=8)
    ap.add_argument("--batch-envs", type=int, default=48)
    ap.add_argument("--num-threads", type=int, default=12)
    ap.add_argument("--split", default="FINAL-3000")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = BalatroEntityNet(ModelConfig(**ck["model_config"]))
    load_state_dict_compat(model, {k.removeprefix("_orig_mod."): v for k, v in ck["model"].items()})
    model.to(device).eval()

    seeds = list(SPLIT_MAP[args.split])[: args.seeds]
    stat = defaultdict(float)
    rows: list[dict] = []

    for off in range(0, len(seeds), args.batch_envs):
        chunk = seeds[off : off + args.batch_envs]
        k = len(chunk)
        env = FastBalatroVecEnv(num_envs=k, back_keys=["b_red"], stakes=[args.stake],
                                num_threads=min(args.num_threads, k), auto_reset=False)
        batch = env.reset(seeds=chunk)
        fin = np.zeros(k, dtype=np.bool_)
        # 当前 This-needle blind 的记账
        in_needle = np.zeros(k, dtype=bool)
        disc_parent: list[int] = [0] * k
        disc_used: list[int] = [0] * k
        plays: list[int] = [0] * k
        disc_left0: list[float] = [0.0] * k

        while not bool(fin.all()):
            act_idx = np.flatnonzero(~fin)
            needle = batch.global_feats[:, G_NEEDLE] > 0.5
            with torch.inference_mode():
                logits = model(
                    torch.from_numpy(batch.global_feats[act_idx]).to(device),
                    torch.from_numpy(batch.tok_valid[act_idx]).to(device),
                    torch.from_numpy(batch.tok_kind[act_idx]).to(device),
                    torch.from_numpy(batch.tok_center[act_idx]).to(device),
                    torch.from_numpy(batch.tok_slot[act_idx]).to(device),
                    torch.from_numpy(batch.tok_feats[act_idx]).to(device),
                    torch.from_numpy(batch.play_previews[act_idx]).to(device),
                    torch.from_numpy(batch.action_mask[act_idx]).to(device),
                    None,
                )[0]
            acts = np.zeros(k, dtype=np.int64)
            acts[act_idx] = logits.argmax(dim=-1).cpu().numpy()

            for i in range(k):
                if fin[i]:
                    continue
                if needle[i] and not in_needle[i]:
                    in_needle[i] = True
                    disc_used[i] = 0
                    plays[i] = 0
                    disc_left0[i] = float(batch.global_feats[i, 19]) * 6.0
                if in_needle[i] and not needle[i]:
                    # 这一关结束了：记录
                    rows.append({
                        "discards_used": disc_used[i], "discards_avail": disc_left0[i],
                        "plays": plays[i],
                    })
                    in_needle[i] = False
                if in_needle[i]:
                    a = int(acts[i])
                    if ACT_DISCARD_START <= a < ACT_DISCARD_END:
                        disc_used[i] += 1
                    elif 0 <= a < ACT_PLAY_END:
                        plays[i] += 1

            batch = env.step(acts)
            fin |= batch.terminated | batch.truncated

    if not rows:
        print("没遇到 The Needle（换更大的 seeds 或 stake）")
        return 0
    used = np.array([r["discards_used"] for r in rows], dtype=float)
    avail = np.array([r["discards_avail"] for r in rows], dtype=float)
    full = float((used >= avail - 1e-6).mean()) if len(rows) else 0.0
    print(f"ckpt={args.ckpt.name}  stake={args.stake}  遇到 The Needle 的关数: {len(rows)}")
    print(f"  出牌前弃牌次数: 均值 {used.mean():.2f}  中位 {np.median(used):.1f}  "
          f"分布 {dict(zip(*np.unique(used.astype(int), return_counts=True)))}")
    print(f"  该关可弃牌数均值: {avail.mean():.2f}")
    print(f"  「把弃牌用到所剩 ≤1」的比例: {100 * full:.1f}%")
    print(f"  每关出牌次数均值: {np.mean([r['plays'] for r in rows]):.2f}（Needle 只能出 1 次）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
