"""[实验]「知道 Boss 坏并能处理掉」的上限价值：oracle 重掷 Boss。

做法：固定种子、贪心走整局；每当**新底注开始**（blind_select 阶段，Boss 已可见）时，
若当前 Boss 属于「致死 Top-10」就把它换成随机一个「非致死」Boss，然后继续打。

两种模式：
  --mode free   免费重掷（不需要券、不花钱）→ 纯上限
  --mode paid   需要 Director's Cut + $10（钱不够就不掷）→ 现实版上限

用法：
  python src/reroll_oracle.py --ckpt runs/v2/b_red/stage6/best.pt --seeds 400 --mode free
  python src/reroll_oracle.py --ckpt runs/v2/b_red/stage6/best.pt --seeds 400 --mode paid
"""

from __future__ import annotations

import argparse
import collections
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

# 死亡表 Top-10（400 局金注实测）：这些算「已知致死」
KILLER_IDS = {5, 20, 12, 16, 8, 15, 7, 6, 23, 9}  # wall needle water mouth club eye arm wheel flint fish
EXTRA_AMOUNT = [10.0]  # --extra-amount 写在这里，供 reroll_snapshot 读
KILLER_KEYS = (
    "bl_wall", "bl_needle", "bl_water", "bl_mouth", "bl_club",
    "bl_eye", "bl_arm", "bl_wheel", "bl_flint", "bl_fish",
)
# 非致死后备（普通 Boss，不含 25..29 的终局 Boss）
SAFE_KEYS = (
    "bl_hook", "bl_ox", "bl_house", "bl_psychic", "bl_goad", "bl_window", "bl_manacle",
    "bl_plant", "bl_serpent", "bl_pillar", "bl_head", "bl_tooth", "bl_mark",
)


def reroll_snapshot(snap_json: str, new_boss_key: str | None, *, mode: str) -> str | None:
    """把盲注选择快照里的本底注 Boss 换成 new_boss_key；paid 模式要 DC 券 + 扣 $10。

    mode == "extra10"：不改 Boss，只给 +$10（测「钱更值钱」的上界）。
    """
    try:
        d = json.loads(snap_json)
    except Exception:  # noqa: BLE001
        return None
    if d.get("phase") != "blind_select":
        return None
    if mode == "extra10":
        g = d.setdefault("game", {})
        g["dollars"] = float(g.get("dollars", 0.0)) + float(EXTRA_AMOUNT[0])
        return json.dumps(d)
    if new_boss_key is None:
        return None
    if mode == "paid":
        dollars = float(d.get("game", {}).get("dollars", 0.0))
        if dollars < 10.0:
            return None
        d.setdefault("game", {})["dollars"] = dollars - 10.0
        used = list(d.get("sets", {}).get("used_vouchers") or [])
        if "v_directors_cut" not in used:
            used.append("v_directors_cut")
        d.setdefault("sets", {})["used_vouchers"] = used
    d.setdefault("round_resets", {}).setdefault("blind_choices", {})["Boss"] = new_boss_key
    d["round_resets"]["boss_rerolled"] = False
    return json.dumps(d)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--split", default="FINAL-3000")
    ap.add_argument("--seeds", type=int, default=400)
    ap.add_argument("--back", default="b_red")
    ap.add_argument("--stake", type=int, default=8)
    ap.add_argument("--mode", choices=("none", "free", "paid", "extra10"), default="free")
    ap.add_argument("--extra-amount", type=float, default=10.0,
                    help="extra10 模式每个底注加多少钱（做剂量-反应曲线用）")
    ap.add_argument("--report-money", action="store_true", help="统计每局结束时手上的钱")
    ap.add_argument("--batch-envs", type=int, default=64)
    ap.add_argument("--num-threads", type=int, default=8)
    ap.add_argument("--ema", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    EXTRA_AMOUNT[0] = float(args.extra_amount)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = BalatroEntityNet(ModelConfig(**ck["model_config"]))
    state = ck["ema"] if (args.ema and "ema" in ck) else ck["model"]
    load_state_dict_compat(model, {k.removeprefix("_orig_mod."): v for k, v in state.items()})
    model.to(device).eval()

    seeds = list(SPLIT_MAP[args.split])[: args.seeds]
    outcomes: list[int] = [0] * len(seeds)
    rng = np.random.default_rng(1234)
    wins = 0
    n = 0
    rerolls = 0
    games_with_reroll = 0
    end_money: list[float] = []
    killer_seen = 0

    for off in range(0, len(seeds), args.batch_envs):
        chunk = seeds[off : off + args.batch_envs]
        k = len(chunk)
        env = FastBalatroVecEnv(
            num_envs=k, back_keys=[args.back], stakes=[args.stake],
            num_threads=min(args.num_threads, k), auto_reset=False,
        )
        batch = env.reset(seeds=chunk)
        fin = np.zeros(k, dtype=np.bool_)
        done_ante = np.zeros(k, dtype=np.int32)  # 已经处理过「这个底注的 Boss」的 ante 号
        had_reroll = np.zeros(k, dtype=np.bool_)

        while not bool(fin.all()):
            # —— 新底注的 blind_select：检查 Boss 是否「已知致死」，是就换掉 ——
            phase = np.argmax(batch.global_feats[:, :7], axis=1)
            ante = np.rint(batch.global_feats[:, 8] * 8.0).astype(np.int32)
            boss_id = np.rint(batch.global_feats[:, 46] * 30.0).astype(np.int32) - 1
            cand = np.flatnonzero((~fin) & (phase == 0) & (ante != done_ante))
            for e in cand:
                i = int(e)
                done_ante[i] = int(ante[i])
                if args.mode == "none":
                    continue
                if args.mode == "extra10":
                    snap = env.snapshot_env(i)
                    mut = reroll_snapshot(snap, None, mode="extra10")
                    if mut is not None:
                        env.restore_and_encode(i, mut, None)
                    continue
                if int(boss_id[i]) in KILLER_IDS:
                    killer_seen += 1
                    new_key = SAFE_KEYS[int(rng.integers(0, len(SAFE_KEYS)))]
                    snap = env.snapshot_env(i)
                    mut = reroll_snapshot(snap, new_key, mode=args.mode)
                    if mut is not None:
                        env.restore_and_encode(i, mut, None)
                        rerolls += 1
                        had_reroll[i] = True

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
                for e in np.flatnonzero(newly):
                    n += 1
                    if bool(batch.ep_won[e]):
                        wins += 1
                    if bool(had_reroll[e]):
                        games_with_reroll += 1
                    outcomes[off + int(e)] = int(bool(batch.ep_won[e]))
                    if args.report_money:
                        end_money.append(float(np.rint(batch.global_feats[e, 28] * 25.0)))
                fin |= newly

    rate = wins / max(1, n)
    print(
        f"mode={args.mode} n={n}  通关={wins} ({100 * rate:.2f}%)  "
        f"遇到致死 Boss 的底注数={killer_seen}  实际重掷={rerolls}  有重掷的局数={games_with_reroll}"
    )
    if end_money:
        em = np.array(end_money)
        print(f"  结束时的钱: 均值 {em.mean():.1f}  中位 {np.median(em):.1f}  "
              f"≥$15 占 {100 * (em >= 15).mean():.1f}%  ≥$25 占 {100 * (em >= 25).mean():.1f}%")
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({
            "mode": args.mode, "n": n, "wins": wins, "win_rate": rate,
            "killer_seen": killer_seen, "rerolls": rerolls,
            "games_with_reroll": games_with_reroll,
            "outcomes": outcomes,
        }, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
